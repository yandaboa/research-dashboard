#!/usr/bin/env python3
"""OpenRelay GPUs the infra org can use right now, split by what they cost us at the margin.

Read-only: shells out to the `orl` CLI (its stored credentials act as the infra org) and never creates,
reserves or releases anything.

Sources
  orl provider node list         nodes the infra org owns or leases (hostname, status, reservations)
  orl reservations list          reservations that name the infra org, including on other providers' nodes
  orl reservations unit list ID  per-GPU state (free / claimed) for every node above, sent with the admin key

Buckets, per the cost model the user gave on 2026-12-06 (memory: compute-cost-model)
  fixed      our node (provider node list) with a fixed-cost GPU model (FIXED_MODELS): use these first
  infra      held for infra on another owner's node; cost class not derivable from the API, shown separately
  paid       our node with any other model (cloud on-demand)
  excluded   free units we must not use: nodes reserved only to other orgs, customer contracts, not online
No hostnames or node ids are hard-coded: nodes are discovered and classified by rule on every poll.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

INFRA_ORG = "c632a58f-1396-4e42-841a-d9c1ab96c9d9"

# Org ids seen on reservations; names come from the reservation notes (orl cannot read other orgs).
ORG_LABELS = {
    "bd987cc0-1054-4501-b607-d15402e83236": "Reactor",
    "c09f00de-e03e-47ae-8537-8c7138ea6070": "san",
    "6b31c954-9508-4fd1-83bb-10a19103c10c": "Computable",
    "2344c68e-c1ea-4e39-ba1f-63e07cc2efc1": "YN App",
    "734d9920-a68d-4278-ad91-e1a7c22b7aa8": "SID",
}
# Orgs whose reservations mean "a customer's capacity", even when infra is listed alongside them.
# san is left out: its B300 is "dedicated for OpenRelay infra and org san", a shared hold.
CUSTOMER_ORGS = set(ORG_LABELS) - {"c09f00de-e03e-47ae-8537-8c7138ea6070"}

# Cost class comes from GPU model + ownership, never from hostnames or node ids: the node set keeps changing.
# GPU models we pay for as fixed cost when the node is in OUR provider node list (owned 6000s, leased MI355X,
# fixed B300s, monthly H100s; cost model memo 2026-12-06). Owned nodes with other models are cloud on-demand.
FIXED_MODELS = re.compile(r"^(RTX PRO 6000|MI355X|B300|H100( SXM)?)$")

CACHE_S = 120           # orl is queried at most this often, however often the jobs poller asks
ORL_TIMEOUT_S = 60
_lock = threading.Lock()
_cache: dict = {"at": 0.0, "value": None}


def _orl_bin() -> str:
    return shutil.which("orl") or os.path.expanduser("~/.local/bin/orl")


# Node reservation / unit reads use a personal admin key ("Fleet: Read", minted on toolbox.openrelay.inc), because the
# infra org's ops-org access to them is removed by PR #6361 (deploys >= 2026-12-19 03:24 UTC). The admin key opens only
# the admin API, node reservations and /v1/whoami, so every other call stays on the normal `orl auth login` session.
# The key is read from this file at call time; it is never stored in the repo.
ADMIN_KEY_FILE = os.path.expanduser(os.environ.get("ORL_ADMIN_KEY_FILE", "~/.config/orl/admin_key"))


def _admin_key() -> str | None:
    try:
        with open(ADMIN_KEY_FILE) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def _orl(*args: str, admin: bool = False):
    cmd = [_orl_bin(), *args, "--json", "--no-input", "--quiet"]
    if admin:
        key = _admin_key()
        if not key:
            raise RuntimeError(f"no admin key at {ADMIN_KEY_FILE} (needed for node reservation reads)")
        cmd += ["--api-key", key]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=ORL_TIMEOUT_S)
    if out.returncode != 0:
        msg = (out.stderr or out.stdout).strip().splitlines()
        raise RuntimeError(f"orl {' '.join(args)}: {msg[0] if msg else 'exit ' + str(out.returncode)}")
    return json.loads(out.stdout)


def _short(org: str) -> str:
    return ORG_LABELS.get(org, org[:8])


def _cost(node: dict, model: str) -> tuple[str, str]:
    if not node["owned"]:
        return "infra", "held for infra on another owner's node"
    if FIXED_MODELS.match(model):
        return "fixed", "ours, fixed cost"
    return "paid", "ours, cloud on-demand"


def _classify(node: dict, model: str) -> tuple[str, str]:
    """(bucket, reason) for the node's free units."""
    if node["status"] not in ("online", "unknown"):
        return "excluded", node["status"]
    active = node["reservations"]
    others = sorted({o for r in active for o in r["allowedOrgIds"] if o != INFRA_ORG})
    customers = [o for o in others if o in CUSTOMER_ORGS]
    if customers:
        infra_listed = any(INFRA_ORG in r["allowedOrgIds"] for r in active)
        who = ", ".join(_short(o) for o in customers)
        return "excluded", (f"customer contract ({who})" if infra_listed else f"sold to {who}")
    if node["owned"] and any(INFRA_ORG not in r["allowedOrgIds"] for r in active):
        # our node, but reserved to someone else only (whoever it is): not ours to use
        return "excluded", "reserved to " + ", ".join(_short(o) for o in others)
    cls, label = _cost(node, model)
    if others:  # held for infra together with an org we cannot name: usable, flagged
        label += " · shared with " + ", ".join(_short(o) for o in others)
    return cls, label


def _workload_names() -> dict[str, str]:
    """vm/pod id -> name for the infra org's live workloads (GPU claims read "vm:<id>"); best effort."""
    names: dict[str, str] = {}
    for kind in ("pods", "vms"):
        try:
            page = _orl(kind, "list")
        except Exception:  # noqa: BLE001 -- names are a nicety; claims then show as an id
            continue
        for w in (page.get("items") if isinstance(page, dict) else page) or []:
            if w.get("status") != "terminated" and w.get("id"):
                names[w["id"]] = w.get("name") or w["id"][:8]
    return names


def _claim_label(claim: str, names: dict[str, str]) -> str:
    kind, _, wid = (claim or "").partition(":")
    if wid in names:
        return names[wid]
    return f"other org ({kind or 'claim'})" if wid else (claim or "unknown")


def _collect() -> dict:
    owned = _orl("provider", "node", "list")
    reservations = _orl("reservations", "list")
    names = _workload_names()
    nodes: dict[str, dict] = {}
    for n in owned:
        res = [r for r in ((n.get("reservation") or {}).get("reservations") or []) if r.get("status") == "active"]
        nodes[n["id"]] = {"id": n["id"], "hostname": n.get("hostname") or "", "status": n.get("status") or "unknown",
                          "city": n.get("locationCity") or "", "owned": True, "reservations": res}
    for r in reservations:
        if r.get("status") != "active":
            continue
        node = nodes.setdefault(r["nodeId"], {"id": r["nodeId"], "hostname": "", "status": "unknown", "city": "",
                                              "owned": False, "reservations": []})
        if all(x.get("id") != r.get("id") for x in node["reservations"]):
            node["reservations"].append(r)

    def units(nid: str):
        try:
            return nid, _orl("reservations", "unit", "list", nid, admin=True), None
        except Exception as exc:  # noqa: BLE001 -- one node's failure must not blank the panel
            return nid, [], str(exc)

    with ThreadPoolExecutor(max_workers=12) as pool:
        unit_map = {nid: (u, err) for nid, u, err in pool.map(units, list(nodes))}

    rows, errors = [], []
    for nid, node in nodes.items():
        us, err = unit_map[nid]
        if err:
            errors.append(err)
        gpus = [u for u in us if u.get("gpuModelName")]
        if not gpus:
            continue  # CPU hosts, sandbox host
        free = sum(1 for u in gpus if u.get("state") == "free")
        states: dict[str, int] = {}
        claims: dict[str, int] = {}
        for u in gpus:
            states[u.get("state") or "?"] = states.get(u.get("state") or "?", 0) + 1
            if u.get("state") == "claimed":
                label = _claim_label(u.get("claimedBy") or "", names)
                claims[label] = claims.get(label, 0) + 1
        models = sorted({u["gpuModelName"] for u in gpus})
        model = models[0] if len(models) == 1 else "/".join(models)
        bucket, reason = _classify(node, model)
        note = next((r.get("reason") for r in node["reservations"] if r.get("reason")), "") or ""
        if not node["owned"]:
            note = note if not note.startswith("http") else "reservation: " + note
        rows.append({
            "node": node["hostname"] or f"node {nid[:8]}",
            "node_id": nid,
            "model": model,
            "free": free,
            "used": states.get("claimed", 0),
            "total": len(gpus),
            "states": states,
            "claims": [{"name": k, "gpus": v} for k, v in sorted(claims.items(), key=lambda kv: (kv[0].startswith("other org"), -kv[1]))],
            "status": node["status"],
            "owned": node["owned"],
            "bucket": bucket,
            "reason": reason,
            "note": note[:160],
            "city": node["city"],
        })
    order = {"fixed": 0, "infra": 1, "paid": 2, "excluded": 3}
    rows.sort(key=lambda r: (order[r["bucket"]], r["model"], -r["free"], r["node"]))

    summary: dict[str, dict[str, dict]] = {b: {} for b in order}
    for r in rows:
        s = summary[r["bucket"]].setdefault(r["model"], {"free": 0, "used": 0, "total": 0, "nodes": 0, "nodes_with_free": 0,
                                                          "max_one_node": 0})
        s["free"] += r["free"]
        s["used"] += r["used"]
        s["nodes"] += 1
        s["total"] += r["total"]
        if r["free"]:
            s["nodes_with_free"] += 1
            s["max_one_node"] = max(s["max_one_node"], r["free"])
    return {"ok": True, "generated": datetime.now().isoformat(timespec="seconds"), "rows": rows, "summary": summary,
            "free_fixed": sum(r["free"] for r in rows if r["bucket"] == "fixed"),
            "totals": {"nodes": len(rows), "gpus": sum(r["total"] for r in rows), "free": sum(r["free"] for r in rows),
                       "used": sum(r["used"] for r in rows)},
            "error": "; ".join(errors[:3]) if errors else None}


def collect_openrelay_free(max_age_s: float = CACHE_S) -> dict:
    """Cached snapshot of usable OpenRelay GPUs; never raises (errors come back as ok=False)."""
    with _lock:
        if _cache["value"] is not None and time.time() - _cache["at"] < max_age_s:
            return _cache["value"]
    try:
        value = _collect()
    except Exception as exc:  # noqa: BLE001 -- orl missing, logged out, API down: the panel shows the error
        value = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "rows": [], "summary": {}, "free_fixed": 0,
                 "generated": datetime.now().isoformat(timespec="seconds")}
        with _lock:
            prev = _cache["value"]
        if prev and prev.get("ok"):  # keep the last good table, flagged stale
            value = dict(prev, stale_error=value["error"])
    with _lock:
        _cache.update(at=time.time(), value=value)
    return value


if __name__ == "__main__":
    snap = collect_openrelay_free()
    if not snap["ok"]:
        raise SystemExit(snap["error"])
    for r in snap["rows"]:
        who = ", ".join(f'{c["name"]} x{c["gpus"]}' for c in r["claims"])
        print(f'{r["bucket"]:<9} {r["model"]:<13} {r["free"]}/{r["total"]:<3} {r["node"]:<24} {r["status"]:<9} {r["reason"]:<30} {who}')
    print(f'\nfree fixed-cost GPUs: {snap["free_fixed"]}')
