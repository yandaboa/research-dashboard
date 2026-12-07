"""Collect ongoing/queued jobs across Tillicum, Hyak, Delta and this machine (used by ledger_serve.py /jobs)."""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ledger import atomic_write, ledger_root  # noqa: E402
from openrelay_free import collect_openrelay_free  # noqa: E402

CLUSTERS = {
    "tillicum": {"host": "tillicum", "user": "yandabao", "logs": "/gpfs/projects/stf/yandabao/slurm_logs"},
    "hyak": {"host": "klone-login", "user": "yandabao", "logs": "/gscratch/weirdlab/yanda/slurm_logs"},
    "delta": {"host": "delta", "user": "bao3", "logs": "/work/nvme/bipn/bao3/slurm_logs"},
}
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
SQUEUE_FMT = "%i|%P|%T|%M|%l|%D|%N|%R|%b|%j"
LOCAL_PATTERN = re.compile(r"train\.py|play\.py|collect_.*\.py|probes/")
STALL_S = 900
NO_ITER_S = 20 * 60
DIED_WINDOW = "now-24hours"  # sacct window for the "ended without training" strip
DIED_MIN_ITERS = 2
SACCT_FMT = "JobID,JobName%60,State,Elapsed,ExitCode,End"

# Remote per-job extraction: "jobid<TAB>logpath<TAB>args-line<TAB>iter-line<TAB>success-line<TAB>mtime".
# Only the tail is scanned for iteration/success (logs run to ~300k lines); the args line is near the top.
_REMOTE_LOOP = r"""
for j in {jobs}; do
  f=$(ls -t {logs}/*"$j"*.out 2>/dev/null | head -1)
  [ -z "$f" ] && continue
  a=$(grep -m1 -a "Parsed Script CLI Args" "$f" 2>/dev/null | tr -d '\t')
  i=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Learning iteration" | tail -1 | tr -d '\t')
  s=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Curriculum/pomdps/mean_success_rate" | tail -1 | tr -d '\t')
  [ -z "$s" ] && s=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Metrics/task_command/any_step_success_rate" | tail -1 | tr -d '\t')
  m=$(stat -c %Y "$f" 2>/dev/null)
  w=$(grep -a -o "View run at https://wandb.ai/[^ ]*" "${{f%.out}}.err" "$f" 2>/dev/null | tail -1 | sed 's/.*View run at //')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$j" "$f" "$a" "$i" "$s" "$m" "$w"
done
"""


def _ssh(host: str, script: str, timeout: int = 40) -> str:
    cmd = ["ssh", *SSH_OPTS, host, "export LC_ALL=C; " + script]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 and not proc.stdout.strip():
        err = (proc.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"ssh exit {proc.returncode}")
    return proc.stdout


def _elapsed_s(text: str) -> int | None:
    """SLURM elapsed/limit `D-HH:MM:SS`, `HH:MM:SS`, `MM:SS`; ps etime `[[DD-]HH:]MM:SS`."""
    if not text or text in ("UNLIMITED", "NOT_SET"):
        return None
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + s


def _parse_args_line(line: str) -> tuple[str, str]:
    """`--task X` / `--task=X` and `--run_name` from a `Parsed Script CLI Args:` line."""
    task = run_name = ""
    m = re.search(r"--task[= ]+(\S+)", line)
    if m:
        task = m.group(1)
    m = re.search(r"--run_name[= ]+(\S+)", line)
    if m:
        run_name = m.group(1)
    return task, run_name


_HELD_RE = re.compile(r"held", re.I)  # JobHeldUser / JobHeldAdmin / launch failed requeued held


def _is_held(reason: str) -> bool:
    return bool(_HELD_RE.search(reason or ""))


def _badge(job: dict) -> str:
    state = job["state"]
    if state == "PENDING":
        if _is_held(job.get("reason", "")):
            return "HELD"
        return job.get("reason") or "PENDING"
    if state == "COMPLETING":
        return "COMPLETING"
    if state == "RUNNING":
        age = job.get("log_age_s")
        if job.get("iteration") is not None and age is not None and age > STALL_S:
            return "STALLED"
        el = _elapsed_s(job.get("elapsed") or "")
        if job.get("iteration") is None and el is not None and el > NO_ITER_S:
            return "NO-ITER"
    return "OK"


def _blank_job(cluster: str) -> dict:
    return {
        "cluster": cluster,
        "job_id": "",
        "state": "",
        "partition": "",
        "elapsed": "",
        "time_limit": "",
        "nodes": "",
        "node_list": "",
        "reason": "",
        "gpus": "",
        "name": "",
        "task": "",
        "run_name": "",
        "iteration": None,
        "max_iterations": None,
        "success": None,
        "log_age_s": None,
        "log_path": "",
        "wandb_url": "",
        "badge": "OK",
    }


# Ended jobs: iteration count from the .out plus the last exception line of the .err (the "why").
_REMOTE_DIED_LOOP = r"""
for j in {jobs}; do
  f=$(ls -t {logs}/*"$j"*.out 2>/dev/null | head -1)
  [ -z "$f" ] && continue
  a=$(grep -m1 -a "Parsed Script CLI Args" "$f" 2>/dev/null | tr -d '\t')
  i=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Learning iteration" | tail -1 | tr -d '\t')
  e=$(grep -a -h -E "oom_kill|Out Of Memory|^[A-Za-z_.]*(Error|Exception)[A-Za-z_.]*: " "${{f%.out}}.err" "$f" 2>/dev/null | grep -v -E "omni\.|carb\.|\[Error\]|\[Warning\]|ChildFailedError" | tail -1 | sed 's/^\[[^]]*\] //' | tr -d '\t' | cut -c1-200)
  w=$(grep -a -o "View run at https://wandb.ai/[^ ]*" "${{f%.out}}.err" "$f" 2>/dev/null | tail -1 | sed 's/.*View run at //')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$j" "$f" "$a" "$i" "$e" "$w"
done
"""


def collect_died(name: str) -> list[dict]:
    """Jobs that ended in the last 24 h with < DIED_MIN_ITERS logged iterations (import crashes, boot hangs, OOM)."""
    cfg = CLUSTERS[name]
    out = _ssh(cfg["host"], f'sacct -u {cfg["user"]} -X -n -P -S {DIED_WINDOW} -o {SACCT_FMT} 2>/dev/null')
    ended: dict[str, dict] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 6 or not parts[0]:
            continue
        state = parts[2].split()[0]  # "CANCELLED by 123" -> CANCELLED
        if state in ("RUNNING", "PENDING", "REQUEUED", "COMPLETING", "SUSPENDED", "RESIZING"):
            continue
        if state == "CANCELLED" and _elapsed_s(parts[3]) in (0, None):
            continue  # cancelled while still queued: never ran, nothing to report
        job = _blank_job(name)
        slurm_name = parts[1]
        job.update(
            job_id=parts[0],
            state=state,
            elapsed=parts[3],
            reason=parts[4],
            end=parts[5],
            name=slurm_name if not re.match(r"^(uwlab-dist|dist-training)-\d", slurm_name) else f"job {parts[0]}",
            badge="DIED",
        )
        ended[parts[0]] = job
    if not ended:
        return []
    script = _REMOTE_DIED_LOOP.format(jobs=" ".join(shlex.quote(j) for j in ended), logs=shlex.quote(cfg["logs"]))
    out = _ssh(cfg["host"], script + " 2>/dev/null", timeout=90)
    for line in out.splitlines():
        cols = line.split("\t")
        if len(cols) < 5 or cols[0] not in ended:
            continue
        job = ended[cols[0]]
        job["log_path"] = cols[1]
        job["task"], job["run_name"] = _parse_args_line(cols[2])
        if job["run_name"]:
            job["name"] = job["run_name"]
        m = re.search(r"Learning iteration\s+(\d+)\s*/\s*(\d+)", cols[3])
        if m:
            job["iteration"], job["max_iterations"] = int(m.group(1)), int(m.group(2))
        job["error"] = cols[4].strip()
        if len(cols) > 5:
            job["wandb_url"] = cols[5].strip()
    died = [j for j in ended.values() if (j["iteration"] or 0) < DIED_MIN_ITERS]
    return sorted(died, key=lambda j: j.get("end", ""), reverse=True)


# ---------------------------------------------------------------- cluster capacity / quotas
_CAP_PARTITIONS = {
    "tillicum": re.compile(r"^gpu-h200(-mig)?$"),
    "hyak": re.compile(r"^(gpu-(a40|a100|l40|l40s|h200)|ckpt|ckpt-all)$"),
    "delta": re.compile(r"^(ghx4|ghx4-interactive)$"),
}
# explicit list for `squeue -p` (the regex above is the authority for what we keep)
_CAP_QUEUE_PARTS = {
    "tillicum": "gpu-h200,gpu-h200-mig",
    "hyak": "gpu-a40,gpu-a100,gpu-l40,gpu-l40s,gpu-h200,ckpt,ckpt-all",
    "delta": "ghx4,ghx4-interactive",
}
_CAP_GPU_TYPES = {"hyak": re.compile(r"^(a40|a100|l40|l40s|h200)$")}  # ckpt lists every node type
_GRES_RE = re.compile(r"gpu:(?:([A-Za-z0-9_.]+):)?(\d+)")
_TRES_GPU_RE = re.compile(r"gres/gpu=(\d+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_HEALTHY_STATES = ("alloc", "mix", "idle", "comp")
_GPU_TYPE_ALIAS = {"nvidia_gh200_120gb": "gh200", "h200_1g.18gb": "mig 1g.18gb"}


def _capacity_script(name: str) -> str:
    parts = [
        'echo "== gres"',
        'sinfo -h -N -O "NodeList:30,Partition:30,StateCompact:20,Gres:60,GresUsed:80" 2>/dev/null',
        'echo "== queue"',
        f'squeue -h -p {_CAP_QUEUE_PARTS[name]} -O "UserName:30,StateCompact:10,Partition:40,Reason:40,tres-alloc:120" 2>/dev/null',
        'echo "== fairshare"',
        f'sshare -P -l -A "$(sacctmgr -nP show assoc user={CLUSTERS[name]["user"]} format=account | sort -u | paste -sd,)"'
        " 2>/dev/null",
        'echo "== quota"',
    ]
    if name == "tillicum":
        parts += ["hyakusage -p 2>/dev/null", 'echo "== usage"', "hyakusage -u all 2>/dev/null"]
    elif name == "delta":
        parts.append("accounts 2>/dev/null")
    # hyakalloc runs inside the observatory script (its raw output comes back as `hyakalloc_raw`)
    parts += ['echo "== obs"', _remote_python()]
    return "\n".join(parts)


_REMOTE_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cluster_collect.py")
_PY_MARKER = "UWLAB_OBSERVATORY_PY"


def _remote_python(*args: str) -> str:
    """cluster_collect.py as a quoted heredoc for `python3 -` (one ssh round trip, nothing copied to the cluster)."""
    with open(_REMOTE_PY, encoding="utf-8") as fh:
        script = fh.read()
    assert _PY_MARKER not in script
    argv = "".join(" " + shlex.quote(a) for a in args)
    return f"python3 -{argv} 2>/dev/null <<'{_PY_MARKER}'\n{script}\n{_PY_MARKER}"


def _sections(out: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    cur = "pre"
    for line in out.splitlines():
        m = re.match(r"^== (\w+)$", line.strip())
        if m:
            cur = m.group(1)
            sections[cur] = []
            continue
        sections.setdefault(cur, []).append(line)
    return sections


def _gres_gpus(field: str) -> tuple[str, int] | None:
    m = _GRES_RE.search(field)
    if not m:
        return None
    gtype = m.group(1) or "gpu"
    return _GPU_TYPE_ALIAS.get(gtype, gtype), int(m.group(2))


def _parse_gres(lines: list[str], name: str) -> list[dict]:
    keep = _CAP_PARTITIONS[name]
    types = _CAP_GPU_TYPES.get(name)
    agg: dict[tuple[str, str], dict] = {}
    for line in lines:
        cols = line.split()
        if len(cols) < 5:
            continue
        partition = cols[1].rstrip("*")
        if not keep.match(partition):
            continue
        gres, used_field = _gres_gpus(cols[3]), _gres_gpus(cols[4])
        if gres is None:
            continue
        gtype, total = gres
        if types and not types.match(gtype):
            continue
        used = used_field[1] if used_field else 0
        state = cols[2].rstrip("*-+")
        row = agg.setdefault(
            (partition, gtype),
            {"partition": partition, "type": gtype, "total": 0, "used": 0, "free": 0, "down": 0,
             "stranded": 0, "nodes": 0, "nodes_down": 0},
        )
        row["nodes"] += 1
        if state.startswith(_HEALTHY_STATES):
            row["total"] += total
            row["used"] += used
            if state.startswith("alloc"):  # CPUs/mem exhausted: idle GPUs (MIG slices) are unschedulable
                row["stranded"] += total - used
        else:
            row["down"] += total
            row["nodes_down"] += 1
    for row in agg.values():
        row["free"] = row["total"] - row["used"] - row["stranded"]
    return sorted(agg.values(), key=lambda r: (r["partition"], r["type"]))


def _parse_queue(lines: list[str], name: str) -> list[dict]:
    keep = _CAP_PARTITIONS[name]
    me = CLUSTERS[name]["user"]
    agg: dict[str, dict] = {}
    for line in lines:
        cols = line.split()
        if len(cols) < 3:
            continue
        user, state, partitions = cols[0], cols[1], cols[2]
        partition = next((p.rstrip("*") for p in partitions.split(",") if keep.match(p.rstrip("*"))), None)
        if partition is None:
            continue
        # Reason sits before tres-alloc: it is never empty, so the whitespace split cannot shift columns
        reason = cols[3] if len(cols) > 3 else ""
        tres = cols[4] if len(cols) > 4 else ""
        m = _TRES_GPU_RE.search(tres)
        gpus = int(m.group(1)) if m else 0
        row = agg.setdefault(
            partition,
            {"partition": partition, "running_jobs": 0, "running_gpus": 0, "pending_jobs": 0,
             "pending_gpus": 0, "pending_others_jobs": 0, "pending_others_gpus": 0, "held_jobs": 0,
             "held_gpus": 0},
        )
        if state == "R":
            row["running_jobs"] += 1
            row["running_gpus"] += gpus
        elif state == "PD" and _is_held(reason):
            row["held_jobs"] += 1
            row["held_gpus"] += gpus
        elif state == "PD":
            row["pending_jobs"] += 1
            row["pending_gpus"] += gpus
            if user != me:
                row["pending_others_jobs"] += 1
                row["pending_others_gpus"] += gpus
    return sorted(agg.values(), key=lambda r: r["partition"])


_FS_SKIP = re.compile(r"^(cpu-|compute|noalloc$)")  # CPU-only / placeholder accounts


def _parse_fairshare(lines: list[str], name: str) -> list[dict]:
    """sshare -P -l: an account row (empty User) then our user row; FairShare 0.5 = using exactly our share."""
    me = CLUSTERS[name]["user"]
    acct_fs: dict[str, float | None] = {}
    rows = []
    for line in lines:
        cols = line.split("|")
        if len(cols) < 9 or cols[0] == "Account":
            continue
        account, user = cols[0].strip(), cols[1].strip()
        if _FS_SKIP.match(account):
            continue

        def num(i: int) -> float | None:
            try:
                v = float(cols[i])
            except ValueError:
                return None
            return v if math.isfinite(v) else None  # inf = no usage; json would emit invalid `Infinity`

        if not user:
            acct_fs[account] = num(8)
        elif user == me:
            rows.append({"account": account, "fairshare": num(7), "user_level_fs": num(8),
                         "share_of_account": num(3), "usage_of_account": num(6),
                         "raw_usage": num(4)})
    for r in rows:
        r["account_level_fs"] = acct_fs.get(r["account"])
    return sorted(rows, key=lambda r: (r["fairshare"] is None, r["fairshare"] or 0))


def _parse_hyakalloc(lines: list[str]) -> list[dict]:
    """hyakalloc's box table: account+partition appear only on the TOTAL row of each block."""
    rows: dict[tuple[str, str], dict] = {}
    account = partition = ""
    for line in lines:
        if not re.search(r"[│|]", line):
            continue
        cells = [c.strip() for c in re.split(r"[│|]", _ANSI_RE.sub("", line))]
        cells = [c for c in cells if c != ""] or []
        if len(cells) < 4:
            continue
        kind = cells[-1]
        if kind not in ("TOTAL", "USED", "FREE"):
            continue
        nums = cells[-4:-1]  # CPUS, MEMORY, GPUS
        try:
            gpus = int(nums[2])
        except ValueError:
            continue
        if kind == "TOTAL":
            if len(cells) < 6:
                continue
            account, partition = cells[0], cells[1]
            rows[(account, partition)] = {"account": account, "partition": partition,
                                          "total": gpus, "used": 0, "free": 0}
        elif (account, partition) in rows:
            rows[(account, partition)]["used" if kind == "USED" else "free"] = gpus
    return sorted((r for r in rows.values() if r["total"] > 0), key=lambda r: -r["free"])


def _parse_tillicum_quota(csv_lines: list[str], usage_lines: list[str], user: str) -> dict | None:
    quota = None
    for line in csv_lines:
        cols = _ANSI_RE.sub("", line).strip().split(",")
        if len(cols) < 8 or cols[0] in ("account", ""):
            continue
        try:
            total, used = float(cols[5]), float(cols[6])
        except ValueError:
            continue
        quota = {
            "unit": "USD",
            "used": used,
            "total": total,
            "period": f"{cols[2]} → {cols[3]}",
            "label": f"{cols[0]} {cols[4]} budget",
            "gpu_hours": None,
            "mine": None,
            "mine_label": user,
            "users": [],
        }
        break
    if quota is None:
        return None
    for line in usage_lines:
        clean = _ANSI_RE.sub("", line)
        m = re.search(r"TOTAL Usage:\s*([\d.]+)\s*GPU hours", clean)
        if m:
            quota["gpu_hours"] = float(m.group(1))
        # user-breakdown rows: "│ name │ jobs │ $cost │"; the budget table has 6 cells, skip it
        cells = [c.strip() for c in re.split(r"[│|]", clean) if c.strip()]
        if len(cells) == 3 and cells[1].isdigit() and cells[2].startswith("$"):
            try:
                cost = float(cells[2].lstrip("$").replace(",", ""))
            except ValueError:
                continue
            quota["users"].append({"user": cells[0], "jobs": int(cells[1]), "cost": cost})
            if cells[0] == user:
                quota["mine"] = cost
    quota["users"].sort(key=lambda r: -r["cost"])
    return quota


def _parse_delta_quota(lines: list[str]) -> dict | None:
    for line in lines:
        cols = _ANSI_RE.sub("", line).split()
        if len(cols) < 3 or not cols[1].isdigit() or not cols[2].isdigit():
            continue
        balance, deposited = int(cols[1]), int(cols[2])
        return {
            "unit": "GPU h",
            "used": deposited - balance,
            "total": deposited,
            "period": None,
            "label": f"{cols[0]} allocation",
        }
    return None


def collect_capacity(name: str) -> dict:
    """Per-partition GPU availability, queue pressure and the account quota for one cluster."""
    cfg = CLUSTERS[name]
    result = {"ok": True, "error": None, "gpus": [], "queue": [], "accounts": [], "quota": None, "fairshare": []}
    try:
        out = _ssh(cfg["host"], _capacity_script(name), timeout=90)
        sec = _sections(out)
        obs = _parse_obs(sec.get("obs", []))
        result["_obs"] = obs  # lifted onto clusters[name] by collect()
        result["gpus"] = _parse_gres(sec.get("gres", []), name)
        result["queue"] = _parse_queue(sec.get("queue", []), name)
        result["fairshare"] = _parse_fairshare(sec.get("fairshare", []), name)
        if name == "hyak":
            result["accounts"] = _parse_hyakalloc((obs.get("hyakalloc_raw") or "").splitlines())
        elif name == "tillicum":
            result["quota"] = _parse_tillicum_quota(sec.get("quota", []), sec.get("usage", []), cfg["user"])
        elif name == "delta":
            result["quota"] = _parse_delta_quota(sec.get("quota", []))
    except Exception as exc:  # noqa: BLE001 -- capacity is decoration; never fail the jobs list
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "gpus": [], "queue": [],
                "accounts": [], "quota": None, "_obs": {"error": f"{type(exc).__name__}: {exc}"}}
    return result


# ---------------------------------------------------------------- observatory fields (cluster_collect.py)
OBS_FIELDS = ("user", "host", "usage", "accounts", "allocations", "allocation_error", "checkpoint",
              "checkpoint_pool", "recent", "weirdlab_gpu_activity")


def _parse_obs(lines: list[str]) -> dict:
    """The JSON line cluster_collect.py prints; {"error": ...} when python3 is missing or the script died."""
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError as exc:
                return {"error": f"observatory output unparseable: {exc}"}
            return obj if isinstance(obj, dict) else {"error": "observatory output is not an object"}
    return {"error": "observatory script produced no output (python3 unavailable?)"}


def apply_obs(cluster: dict, obs: dict) -> None:
    """Copy the observatory fields onto a cluster entry; every field exists even when the collector failed."""
    err = obs.get("error")
    unavailable = f"unavailable: {err}" if err else None
    cluster["obs_collected_at"] = obs.get("collected_at")
    cluster["obs_error"] = err
    cluster["obs_warnings"] = obs.get("warnings") or []
    for key in OBS_FIELDS:
        cluster[key] = obs.get(key)
    if cluster["allocations"] is None:
        cluster["allocations"] = []
        cluster["allocation_error"] = cluster["allocation_error"] or unavailable
    for key in ("accounts", "recent", "checkpoint_pool"):
        if cluster[key] is None:
            cluster[key] = []
    if cluster["weirdlab_gpu_activity"] is None:
        cluster["weirdlab_gpu_activity"] = {"jobs": [], "error": unavailable, "accounts": []}
    accts = obs.get("job_accounts") or {}
    for job in cluster.get("jobs") or []:
        row = accts.get(job.get("job_id"))
        if row and len(row) >= 3:
            job["account"], job["cpus"], job["gpu_count"] = row[0], row[1], row[2]


def collect_storage(name: str) -> dict:
    """On-demand storage report (hyakstorage / quota / df), parsed client-side. Raises on ssh/script failure."""
    cfg = CLUSTERS[name]
    extra = [os.path.dirname(cfg["logs"].rstrip("/"))]
    out = _ssh(cfg["host"], _remote_python("--storage", *extra), timeout=120)
    obj = _parse_obs(out.splitlines())
    if obj.get("error"):
        raise RuntimeError(obj["error"])
    return obj


# ---------------------------------------------------------------- channels (docker/cluster/channel.sh workers)
CHANNEL_REG_DIR = "~/.uwlab/channels"
CHANNEL_DONE_KEEP = 10
_ITER_RE = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
_SUCCESS_RE = re.compile(r"success_rate:\s*([-+0-9.eE]+)")

# One block per channel; every line is "<channel>\t<kind>\t...":
#   HB jobid heartbeat | Q file run_id task | C <jobid>.<run> | S run_id status-line log args iter succ mtime wandb
_CHANNEL_LOOP = r"""
c={name}; d={dir}
for h in "$d"/workers/*.alive; do [ -e "$h" ] || continue
  printf '%s\tHB\t%s\t%s\n' "$c" "$(basename "$h" .alive)" "$(head -1 "$h" | tr -d '\t')"; done
for q in $(ls -1tr "$d"/queue/ 2>/dev/null | grep '\.job$'); do q="$d/queue/$q"
  r=$(grep -m1 '^RUN_ID=' "$q" | cut -d= -f2- | tr -d '\t'); t=$(grep -m1 '^TASK=' "$q" | cut -d= -f2- | tr -d '\t')
  printf '%s\tQ\t%s\t%s\t%s\n' "$c" "$(basename "$q" .job)" "$r" "$t"; done
for f in "$d"/claimed/*.job; do [ -e "$f" ] || continue; printf '%s\tC\t%s\n' "$c" "$(basename "$f" .job)"; done
n=0
for s in $(ls -1t "$d"/runs/*/status 2>/dev/null); do
  st=$(head -1 "$s" | tr -d '\t'); rd=$(dirname "$s"); f="$rd/log"
  case "$st" in RUNNING*) ;; *) n=$((n+1)); [ $n -gt {keep} ] && continue;; esac
  a=$(head -n 3000 "$f" 2>/dev/null | grep -m1 -a "Parsed Script CLI Args" | tr -d '\t')
  i=""; x=""; m=""; w=""
  case "$st" in RUNNING*)
    i=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Learning iteration" | tail -1 | tr -d '\t')
    x=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Curriculum/pomdps/mean_success_rate" | tail -1 | tr -d '\t')
    [ -z "$x" ] && x=$(tail -n 20000 "$f" 2>/dev/null | grep -a "Metrics/task_command/any_step_success_rate" | tail -1 | tr -d '\t')
    m=$(stat -c %Y "$f" 2>/dev/null)
    w=$(grep -a -o "View run at https://wandb.ai/[^ ]*" "$f" 2>/dev/null | tail -1 | sed 's/.*View run at //');;
  esac
  printf '%s\tS\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$c" "$(basename "$rd")" "$st" "$f" "$a" "$i" "$x" "$m" "$w"
done
"""


def load_channel_registry(reg_dir: str | None = None) -> list[dict]:
    """Open channels from ~/.uwlab/channels/<name> (plain KEY=VALUE; CLOSED=1 ones are skipped)."""
    reg_dir = os.path.expanduser(reg_dir or CHANNEL_REG_DIR)
    if not os.path.isdir(reg_dir):
        return []
    chans = []
    for fname in sorted(os.listdir(reg_dir)):
        path = os.path.join(reg_dir, fname)
        if not os.path.isfile(path):
            continue
        kv: dict[str, str] = {}
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip().strip("'\"")
        if kv.get("CLOSED") or not kv.get("CHANNEL_DIR") or kv.get("CLUSTER") not in CLUSTERS:
            continue
        chans.append({
            "name": kv.get("NAME") or fname,
            "cluster": kv["CLUSTER"],
            "partition": kv.get("PARTITION", ""),
            "account": kv.get("ACCOUNT", ""),
            "gpus_per_worker": int(kv["GPUS_PER_WORKER"]) if kv.get("GPUS_PER_WORKER", "").isdigit() else None,
            "created": kv.get("CREATED", ""),
            "channel_dir": kv["CHANNEL_DIR"],
            "job_ids": kv.get("JOBIDS", "").split(),
        })
    return chans


def channel_worker_ids(chans: list[dict]) -> dict[tuple[str, str], str]:
    """(cluster, worker job id) -> channel name."""
    return {(c["cluster"], j): c["name"] for c in chans for j in c["job_ids"]}


def _channel_script(name: str, chans: list[dict]) -> str:
    # squeue -u, not -j: `-j` with a purged id errors out for the whole list on some Slurm versions
    parts = ['echo "== squeue"', f"squeue -u {CLUSTERS[name]['user']} -h -o '%i|%T|%M|%l|%N|%R' 2>/dev/null",
             'echo "== chan"']
    for c in chans:
        parts.append(_CHANNEL_LOOP.format(name=shlex.quote(c["name"]), dir=shlex.quote(c["channel_dir"]),
                                          keep=CHANNEL_DONE_KEEP))
    return "\n".join(parts)


def _parse_channels(out: str, chans: list[dict], now: float | None = None) -> list[dict]:
    now = time.time() if now is None else now
    sec = _sections(out)
    sq: dict[str, list[str]] = {}
    for line in sec.get("squeue", []):
        p = line.strip().split("|")
        if len(p) >= 6 and p[0]:
            sq[p[0]] = p
    by_name = {c["name"]: {"hb": {}, "queued": [], "claimed": {}, "runs": []} for c in chans}
    for line in sec.get("chan", []):
        cols = line.split("\t")
        if len(cols) < 3 or cols[0] not in by_name:
            continue
        acc, kind = by_name[cols[0]], cols[1]
        if kind == "HB":
            acc["hb"][cols[2]] = cols[3] if len(cols) > 3 else ""
        elif kind == "Q" and len(cols) >= 5:
            acc["queued"].append({"run_id": cols[3] or cols[2], "task": cols[4]})
        elif kind == "C":
            jid, _, run = cols[2].partition(".")
            acc["claimed"][jid] = run
        elif kind == "S" and len(cols) >= 10:
            run_id, st = cols[2], cols[3]
            run = {"run_id": run_id, "status": "RUNNING" if st.startswith("RUNNING") else "DONE", "rc": None,
                   "worker": "", "started": "", "finished": "", "task": "", "run_name": "", "iteration": None,
                   "max_iterations": None, "success": None, "log_age_s": None, "wandb_url": cols[9].strip(),
                   "log_path": cols[4]}
            m = re.search(r"\brc=(-?\d+)", st)
            if m:
                run["rc"] = int(m.group(1))
            m = re.search(r"\bworker=(\S+)", st)
            if m:
                run["worker"] = m.group(1)
            m = re.search(r"\bstarted=(.+)$", st)
            if m:
                run["started"] = m.group(1).strip()
            m = re.search(r"\bfinished=(.+)$", st)
            if m:
                run["finished"] = m.group(1).strip()
            run["task"], run["run_name"] = _parse_args_line(cols[5])
            m = _ITER_RE.search(cols[6])
            if m:
                run["iteration"], run["max_iterations"] = int(m.group(1)), int(m.group(2))
            m = _SUCCESS_RE.search(cols[7])
            if m:
                try:
                    run["success"] = float(m.group(1))
                except ValueError:
                    pass
            if cols[8].strip().isdigit():
                run["log_age_s"] = int(now - int(cols[8]))
            acc["runs"].append(run)

    result = []
    for c in chans:
        acc = by_name[c["name"]]
        running = {r["worker"]: r["run_id"] for r in acc["runs"] if r["status"] == "RUNNING"}
        workers = []
        for jid in c["job_ids"]:
            p = sq.get(jid)
            hb = acc["hb"].get(jid)
            hb_age = hb_state = None
            if hb:
                m = re.match(r"(\d+)", hb)
                hb_age = int(now - int(m.group(1))) if m else None
                m = re.search(r"\bstate=(\S+)", hb)
                hb_state = m.group(1) if m else None
            workers.append({
                "job_id": jid,
                "state": p[1] if p else "GONE",
                "elapsed": p[2] if p else "",
                "time_limit": p[3] if p else "",
                "node": p[4] if p else "",
                "reason": p[5].strip("()") if p and p[1] != "RUNNING" and p[5] not in ("None", "") else "",
                "hb_age_s": hb_age,
                "hb_state": hb_state,
                "current_run": running.get(jid) or acc["claimed"].get(jid) or None,
            })
        live = {w["job_id"] for w in workers if w["state"] == "RUNNING"}
        for r in acc["runs"]:  # status file says RUNNING but its worker is gone: the run died with the worker
            if r["status"] == "RUNNING" and r["worker"] not in live:
                r["status"] = "LOST"
        # RUNNING runs first, then DONE by recency (the remote ls -t order)
        runs = sorted(acc["runs"], key=lambda r: r["status"] != "RUNNING")
        result.append({
            "name": c["name"], "cluster": c["cluster"], "partition": c["partition"], "account": c["account"],
            "gpus_per_worker": c["gpus_per_worker"], "created": c["created"], "channel_dir": c["channel_dir"],
            "workers": workers, "queued": acc["queued"], "runs": runs,
            "alive": any(w["state"] in ("RUNNING", "PENDING") for w in workers),
        })
    return result


def collect_channels(chans: list[dict] | None = None) -> dict[str, dict]:
    """Per cluster with open channels: {"ok", "error", "channels": [...]} (one ssh call per cluster)."""
    chans = load_channel_registry() if chans is None else chans
    out: dict[str, dict] = {}
    for name in CLUSTERS:
        mine = [c for c in chans if c["cluster"] == name]
        if not mine:
            continue
        try:
            text = _ssh(CLUSTERS[name]["host"], _channel_script(name, mine), timeout=90)
            out[name] = {"ok": True, "error": None, "channels": _parse_channels(text, mine)}
        except Exception as exc:  # noqa: BLE001 -- channels are decoration; never fail the jobs list
            out[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "channels": []}
    return out


def collect_slurm(name: str, channel_ids: dict[tuple[str, str], str] | None = None) -> dict:
    cfg = CLUSTERS[name]
    result = {"ok": True, "error": None, "jobs": []}
    try:
        out = _ssh(cfg["host"], f'squeue -u {cfg["user"]} -h -o "{SQUEUE_FMT}" 2>/dev/null')
    except (subprocess.TimeoutExpired, RuntimeError, OSError) as exc:
        return {"ok": False, "error": str(exc) or type(exc).__name__, "jobs": []}

    jobs: dict[str, dict] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 9 or not parts[0]:
            continue
        job = _blank_job(name)
        job.update(
            job_id=parts[0],
            partition=parts[1],
            state=parts[2],
            elapsed=parts[3],
            time_limit=parts[4],
            nodes=parts[5],
            node_list=parts[6],
            reason="" if parts[2] == "RUNNING" or parts[7] in ("None", "") else parts[7].strip("()"),
            gpus=parts[8].replace("gres/gpu:", "").replace("gres/gpu", ""),
        )
        # SLURM job name (the submit scripts set it to --run_name; older jobs carry a timestamp name)
        slurm_name = parts[9] if len(parts) > 9 else ""
        job["name"] = slurm_name if slurm_name and not re.match(r"^(uwlab-dist|dist-training)-\d", slurm_name) else f"job {parts[0]}"
        jobs[parts[0]] = job

    if jobs:
        script = _REMOTE_LOOP.format(jobs=" ".join(shlex.quote(j) for j in jobs), logs=shlex.quote(cfg["logs"]))
        try:
            out = _ssh(cfg["host"], script + " 2>/dev/null", timeout=90)
        except (subprocess.TimeoutExpired, RuntimeError, OSError) as exc:
            result["error"] = f"log scan failed: {exc}"
            out = ""
        now = time.time()
        for line in out.splitlines():
            cols = line.split("\t")
            if len(cols) < 6 or cols[0] not in jobs:
                continue
            job = jobs[cols[0]]
            job["log_path"] = cols[1]
            job["task"], job["run_name"] = _parse_args_line(cols[2])
            if job["run_name"]:
                job["name"] = job["run_name"]
            elif job["task"]:
                job["name"] = job["task"]
            m = re.search(r"Learning iteration\s+(\d+)\s*/\s*(\d+)", cols[3])
            if m:
                job["iteration"], job["max_iterations"] = int(m.group(1)), int(m.group(2))
            m = re.search(r"success_rate:\s*([-+0-9.eE]+)", cols[4])
            if m:
                try:
                    job["success"] = float(m.group(1))
                except ValueError:
                    pass
            if cols[5].strip().isdigit():
                job["log_age_s"] = int(now - int(cols[5]))
            if len(cols) > 6:
                job["wandb_url"] = cols[6].strip()

    if channel_ids is None:
        channel_ids = channel_worker_ids(load_channel_registry())
    for job in jobs.values():
        job["held"] = job["state"] == "PENDING" and _is_held(job["reason"])
        job["badge"] = _badge(job)
        chan = channel_ids.get((name, job["job_id"]))
        if chan:  # channel holder: no train.py in its .out, so STALLED/NO-ITER would be noise
            job["channel"] = chan
            if job["state"] != "PENDING":
                job["badge"] = "CHANNEL"
    result["jobs"] = sorted(jobs.values(), key=lambda j: (j["state"] != "RUNNING", j.get("held", False), j["job_id"]))
    try:
        result["died"] = collect_died(name)
    except (subprocess.TimeoutExpired, RuntimeError, OSError) as exc:
        result["died"] = []
        result["error"] = (result["error"] + "; " if result["error"] else "") + f"sacct scan failed: {exc}"
    return result


def collect_local() -> dict:
    result = {"ok": True, "error": None, "jobs": [], "gpus": [], "user": getpass.getuser(), "host": socket.gethostname()}
    try:
        out = subprocess.run(["ps", "-eo", "pid,etime,pcpu,args"], capture_output=True, text=True, timeout=10).stdout
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"ok": False, "error": str(exc), "jobs": [], "gpus": []}
    for line in out.splitlines()[1:]:
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, etime, pcpu, args = parts
        if not LOCAL_PATTERN.search(args) or re.search(r"\bgrep\b|viser", args):
            continue
        if not re.search(r"\bpython[0-9.]*\b", args) or re.match(r"(nohup |timeout \S+ )?(ba)?sh -c", args):
            continue  # shell wrappers around the python process would double-count the run
        job = _blank_job("local")
        task, run_name = _parse_args_line(args)
        script = next((tok for tok in args.split() if tok.endswith(".py")), "")
        job.update(
            job_id=pid,
            state="RUNNING",
            elapsed=etime,
            task=task,
            run_name=run_name,
            name=run_name or task or os.path.basename(script) or f"pid {pid}",
            partition=f"cpu {pcpu}%",
        )
        job["badge"] = "OK"
        result["jobs"].append(job)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        for line in out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) == 4:
                result["gpus"].append({"index": cols[0], "mem_used": cols[1], "mem_total": cols[2], "util": cols[3]})
    except (subprocess.TimeoutExpired, OSError) as exc:
        result["error"] = f"nvidia-smi: {exc}"
    return result


# ---------------------------------------------------------------- plain-ssh hosts (no Slurm: GPUs, processes, docker)
HOSTS = {
    "h100": {"host": "h100-shared", "label": "H100 shared (AWS)",
             "disks": ["/", "/opt/dlami/nvme"], "ephemeral": ["/opt/dlami/nvme"]},
}
_GPU_QUERY = "index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"

# Raw command output in `== section` blocks, parsed locally (_parse_host). One line per candidate pid in `procs`:
# "pid<TAB>container-id<TAB>stdout-target<TAB>is-regular-file<TAB>iter-line<TAB>success-line<TAB>mtime<TAB>wandb".
_HOST_SCRIPT = r"""
echo "== meta"; id -un; hostname; nproc; date +%s; cat /proc/loadavg; cat /proc/uptime
echo "== mem"; grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
echo "== gpus"; nvidia-smi --query-gpu={gpu_query} --format=csv,noheader,nounits 2>&1
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
echo "== apps"; printf '%s\n' "$apps"
echo "== ps"; ps -ww -eo pid=,user:32=,etime=,pcpu=,args= 2>/dev/null
echo "== docker"; timeout 10 docker ps --no-trunc --format '{{{{.ID}}}}|{{{{.Names}}}}|{{{{.Image}}}}|{{{{.Status}}}}' 2>&1
echo "== who"; who 2>/dev/null
echo "== df"; df -P -B1 {disks} 2>/dev/null
echo "== procs"
cand=$( (printf '%s\n' "$apps" | awk -F', *' 'NF>=2 {{print $2}}'; pgrep -f {pattern} 2>/dev/null) | grep -E '^[0-9]+$' | sort -un)
for p in $cand; do
  [ -d /proc/$p ] || continue
  c=$(grep -o -E '[0-9a-f]{{64}}' /proc/$p/cgroup 2>/dev/null | head -1)
  o=$(readlink /proc/$p/fd/1 2>/dev/null)
  r=0; i=""; s=""; m=""; w=""
  if [ -n "$o" ] && [ -f "$o" ] && [ -r "$o" ]; then
    r=1
    t=$(tail -n 20000 "$o" 2>/dev/null)
    i=$(printf '%s\n' "$t" | grep -a "Learning iteration" | tail -1 | tr -d '\t')
    s=$(printf '%s\n' "$t" | grep -a "Curriculum/pomdps/mean_success_rate" | tail -1 | tr -d '\t')
    [ -z "$s" ] && s=$(printf '%s\n' "$t" | grep -a "Metrics/task_command/any_step_success_rate" | tail -1 | tr -d '\t')
    w=$(printf '%s\n' "$t" | grep -a -o "View run at https://wandb.ai/[^ ]*" | tail -1 | sed 's/.*View run at //')
    m=$(stat -c %Y "$o" 2>/dev/null)
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$p" "$c" "$o" "$r" "$i" "$s" "$m" "$w"
done
"""


def _host_script(name: str) -> str:
    cfg = HOSTS[name]
    return _HOST_SCRIPT.format(gpu_query=_GPU_QUERY, disks=" ".join(shlex.quote(d) for d in cfg.get("disks", ["/"])),
                               pattern=shlex.quote(LOCAL_PATTERN.pattern))


def _num(text: str) -> float | None:
    try:
        v = float(str(text).strip())
    except ValueError:
        return None  # [N/A], [Not Supported]
    return v if math.isfinite(v) else None


def _int(text: str) -> int | None:
    v = _num(text)
    return None if v is None else int(round(v))


def _parse_host(out: str, name: str) -> dict:
    """Parse _HOST_SCRIPT output into the host payload (gpus, jobs, containers, system)."""
    cfg = HOSTS.get(name, {})
    sec = _sections(out)
    result = {"ok": True, "error": None, "kind": "host", "label": cfg.get("label", name), "host": cfg.get("host", name),
              "hostname": "", "user": "", "jobs": [], "gpus": [], "containers": [], "containers_error": None,
              "system": {}}
    errors = []

    meta = [ln.strip() for ln in sec.get("meta", [])]
    remote_now = None
    if len(meta) >= 4:
        result["user"], result["hostname"] = meta[0], meta[1]
        remote_now = _int(meta[3])
    system = {"cpus": _int(meta[2]) if len(meta) > 2 else None, "load": None, "uptime_s": None,
              "ram_used_mib": None, "ram_total_mib": None, "users": [], "disks": []}
    if len(meta) > 4:
        system["load"] = [_num(x) for x in meta[4].split()[:3]]
    if len(meta) > 5 and meta[5].split():
        system["uptime_s"] = _int(meta[5].split()[0])
    mem = {}
    for ln in sec.get("mem", []):
        m = re.match(r"(\w+):\s+(\d+)\s*kB", ln.strip())
        if m:
            mem[m.group(1)] = int(m.group(2))
    if "MemTotal" in mem:
        system["ram_total_mib"] = mem["MemTotal"] // 1024
        if "MemAvailable" in mem:
            system["ram_used_mib"] = (mem["MemTotal"] - mem["MemAvailable"]) // 1024
    for ln in sec.get("who", []):
        parts = ln.split()
        if len(parts) >= 2:
            m = re.search(r"\(([^)]*)\)\s*$", ln)
            since = " ".join(p for p in parts[2:] if not p.startswith("("))
            system["users"].append({"user": parts[0], "tty": parts[1], "since": since, "from": m.group(1) if m else ""})
    ephemeral = set(cfg.get("ephemeral", []))
    for ln in sec.get("df", []):
        parts = ln.split()
        if len(parts) < 6 or not parts[1].isdigit():
            continue  # header
        size, used, avail = int(parts[1]), int(parts[2]), int(parts[3])
        mount = parts[5]
        system["disks"].append({"mount": mount, "device": parts[0], "size": size, "used": used, "avail": avail,
                                "pct": _num(parts[4].rstrip("%")), "ephemeral": mount in ephemeral})  # df's own used/(used+avail)
    result["system"] = system

    # gpus + compute apps (joined on uuid)
    gpus, by_uuid = [], {}
    gpu_lines = [ln for ln in sec.get("gpus", []) if ln.strip()]
    for ln in gpu_lines:
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) < 9 or not cols[0].isdigit():
            errors.append("nvidia-smi: " + ln.strip()[:200])
            continue
        g = {"index": int(cols[0]), "uuid": cols[1], "name": cols[2], "util": _int(cols[3]),
             "mem_used_mib": _int(cols[4]), "mem_total_mib": _int(cols[5]), "temp_c": _int(cols[6]),
             "power_w": _num(cols[7]), "power_limit_w": _num(cols[8]), "pids": [], "busy": False}
        gpus.append(g)
        by_uuid[g["uuid"]] = g
    gpu_of_pid: dict[int, list[tuple[int, int]]] = {}
    for ln in sec.get("apps", []):
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) < 3 or not cols[1].isdigit() or cols[0] not in by_uuid:
            continue
        g, pid = by_uuid[cols[0]], int(cols[1])
        if pid not in g["pids"]:
            g["pids"].append(pid)
        gpu_of_pid.setdefault(pid, []).append((g["index"], _int(cols[2]) or 0))
    for g in gpus:
        g["busy"] = bool(g["pids"]) or (g["util"] or 0) > 5
    result["gpus"] = gpus

    # docker
    containers, cid_name = [], {}
    for ln in sec.get("docker", []):
        if not ln.strip():
            continue
        parts = ln.strip().split("|")
        if len(parts) >= 4 and re.match(r"^[0-9a-f]{12,64}$", parts[0]):
            containers.append({"id": parts[0][:12], "name": parts[1], "image": parts[2], "status": parts[3]})
            cid_name[parts[0]] = parts[1]
        else:
            result["containers_error"] = ln.strip()[:300]
    result["containers"] = containers

    # per-pid extras
    extra: dict[int, list[str]] = {}
    for ln in sec.get("procs", []):
        cols = ln.split("\t")
        if len(cols) >= 4 and cols[0].strip().isdigit():
            extra[int(cols[0])] = cols + [""] * (8 - len(cols))

    jobs = []
    for ln in sec.get("ps", []):
        parts = ln.split(None, 4)
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        pid, user, etime, pcpu, args = int(parts[0]), parts[1], parts[2], parts[3], parts[4]
        on_gpu = pid in gpu_of_pid
        if not on_gpu:
            if not LOCAL_PATTERN.search(args) or re.search(r"\bgrep\b|\bpgrep\b|viser", args):
                continue
            if not re.search(r"\bpython[0-9.]*\b", args) or re.match(r"(nohup |timeout \S+ )?(ba)?sh -c", args):
                continue  # shell wrappers around the python process would double-count the run
        job = _blank_job(name)
        task, run_name = _parse_args_line(args)
        toks = args.split()
        script = next((tok for tok in toks if tok.endswith(".py")), "")
        exe = os.path.basename(toks[0]) if toks else ""
        gl = gpu_of_pid.get(pid, [])
        job.update(job_id=str(pid), state="RUNNING", elapsed=etime, task=task, run_name=run_name,
                   name=run_name or task or os.path.basename(script) or exe or f"pid {pid}",
                   gpus=",".join(str(i) for i, _ in gl), node_list=result["hostname"])
        job.update(user=user, gpu_indices=[i for i, _ in gl], gpu_mem_mib=sum(m for _, m in gl) if gl else None,
                   cpu_pct=_num(pcpu), cmd=args if len(args) <= 300 else args[:297] + "...", container="")
        ex = extra.get(pid)
        if ex:
            cid = ex[1].strip()
            if cid:
                job["container"] = cid_name.get(cid) or cid[:12]
            if ex[3].strip() == "1":
                job["log_path"] = ex[2].strip()
                m = _ITER_RE.search(ex[4])
                if m:
                    job["iteration"], job["max_iterations"] = int(m.group(1)), int(m.group(2))
                m = _SUCCESS_RE.search(ex[5])
                if m:
                    job["success"] = _num(m.group(1))
                mt = _int(ex[6]) if ex[6].strip() else None
                if mt is not None:
                    job["log_age_s"] = max(0, int((remote_now or time.time()) - mt))
                job["wandb_url"] = ex[7].strip()
        # STALLED / NO-ITER only mean something for our runs that log to a file; other GPU tenants stay OK
        job["badge"] = _badge(job) if job["log_path"] and LOCAL_PATTERN.search(args) else "OK"
        jobs.append(job)
    jobs.sort(key=lambda j: (not j["gpu_indices"], int(j["job_id"])))
    result["jobs"] = jobs
    if not gpu_lines:
        errors.append("nvidia-smi produced no output")
    if errors:
        result["error"] = "; ".join(errors)
    return result


def collect_host(name: str) -> dict:
    """One ssh round trip to a plain (non-Slurm) machine; never raises."""
    cfg = HOSTS[name]
    try:
        return _parse_host(_ssh(cfg["host"], _host_script(name), timeout=40), name)
    except Exception as exc:  # noqa: BLE001 -- ssh failure, timeout or a parser bug: the tab shows OFFLINE
        return {"ok": False, "error": str(exc) or type(exc).__name__, "kind": "host", "label": cfg.get("label", name),
                "host": cfg["host"], "user": "", "jobs": [], "gpus": [], "containers": [], "system": {}}


def collect() -> dict:
    names = list(CLUSTERS)
    try:
        chans = load_channel_registry()
    except OSError:
        chans = []
    chan_ids = channel_worker_ids(chans)
    with ThreadPoolExecutor(max_workers=2 * len(names) + 2 + len(HOSTS)) as pool:
        futures = {n: pool.submit(collect_slurm, n, chan_ids) for n in names}
        chan_fut = pool.submit(collect_channels, chans)
        for n in HOSTS:
            futures[n] = pool.submit(collect_host, n)
        futures["local"] = pool.submit(collect_local)
        openrelay_fut = pool.submit(collect_openrelay_free)
        caps = {n: pool.submit(collect_capacity, n) for n in names}
        clusters = {}
        for n, fut in futures.items():
            try:
                clusters[n] = fut.result()
            except Exception as exc:  # noqa: BLE001 -- a collector bug must not take the dashboard down
                clusters[n] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "jobs": []}
        for n, fut in caps.items():
            try:
                clusters[n]["capacity"] = fut.result()
            except Exception as exc:  # noqa: BLE001
                clusters[n]["capacity"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            obs = clusters[n]["capacity"].pop("_obs", None) or {"error": clusters[n]["capacity"].get("error")}
            apply_obs(clusters[n], obs)
        try:
            chan_res = chan_fut.result()
        except Exception as exc:  # noqa: BLE001
            chan_res = {n: {"ok": False, "error": f"{type(exc).__name__}: {exc}", "channels": []}
                        for n in {c["cluster"] for c in chans}}
        for n, res in chan_res.items():
            if n not in clusters:
                continue
            clusters[n]["channels"] = res["channels"]
            if not res["ok"]:
                clusters[n]["channels_error"] = res["error"]
        try:
            openrelay = openrelay_fut.result()
        except Exception as exc:  # noqa: BLE001 -- collect_openrelay_free never raises; belt and braces
            openrelay = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "rows": [], "summary": {}}
    return {"generated": datetime.now().isoformat(timespec="seconds"), "clusters": clusters, "openrelay": openrelay}


def snapshot_path(root: str | None = None) -> str:
    return os.path.join(root or ledger_root(), "jobs_live.json")


def write_snapshot(snap: dict, root: str | None = None) -> str:
    path = snapshot_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, json.dumps(snap, indent=1) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Poll live jobs across clusters.")
    parser.add_argument("--loop", type=int, default=0, metavar="N", help="write data/jobs_live.json every N seconds")
    args = parser.parse_args()
    if args.loop <= 0:
        print(json.dumps(collect(), indent=1))
        return
    while True:
        t0 = time.time()
        path = write_snapshot(collect())
        print(f"{datetime.now().isoformat(timespec='seconds')} wrote {path}", flush=True)
        time.sleep(max(1.0, args.loop - (time.time() - t0)))


if __name__ == "__main__":
    main()
