"""Combine ledger experiments with jobs observed by the live dashboard."""

from __future__ import annotations

import json
import os
from datetime import datetime

from ledger import atomic_write


def history_path(root: str) -> str:
    return os.path.join(root, "job_history.json")


def _read_json(path: str, fallback):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return fallback


def job_key(cluster: str, job_id: str) -> str:
    return f"{cluster}:{job_id}"


def observed_jobs(snapshot: dict) -> dict[str, dict]:
    observed = {}
    stamp = snapshot.get("generated") or datetime.now().isoformat(timespec="seconds")
    for cluster, block in (snapshot.get("clusters") or {}).items():
        if not isinstance(block, dict):
            continue
        for job in (block.get("jobs") or []) + (block.get("died") or []):
            if not isinstance(job, dict) or not job.get("job_id"):
                continue
            item = dict(job)
            item["cluster"] = cluster
            item["job_id"] = str(job["job_id"])
            item["last_seen"] = stamp
            item["live"] = job in (block.get("jobs") or [])
            observed[job_key(cluster, item["job_id"])] = item
    return observed


def archive_snapshot(snapshot: dict, root: str) -> None:
    """Keep jobs after they leave the live queue; each poll updates their last known state."""
    path = history_path(root)
    history = _read_json(path, {})
    if not isinstance(history, dict):
        history = {}
    current = observed_jobs(snapshot)
    for item in history.values():
        if isinstance(item, dict):
            item["live"] = False
    for key, job in current.items():
        first_seen = history.get(key, {}).get("first_seen") or job["last_seen"]
        history[key] = {**history.get(key, {}), **job, "first_seen": first_seen}
    os.makedirs(root, exist_ok=True)
    atomic_write(path, json.dumps(history, indent=1, ensure_ascii=False) + "\n")


def load_catalog(root: str, snapshot: dict | None = None) -> list[dict]:
    history = _read_json(history_path(root), {})
    if not isinstance(history, dict):
        history = {}
    if snapshot:
        for key, job in observed_jobs(snapshot).items():
            history[key] = {**history.get(key, {}), **job, "first_seen": history.get(key, {}).get("first_seen") or job["last_seen"]}

    records = []
    matched_jobs = set()
    exp_dir = os.path.join(root, "experiments")
    if os.path.isdir(exp_dir):
        for name in sorted(os.listdir(exp_dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(exp_dir, name)) as f:
                    exp = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(exp, dict) or not isinstance(exp.get("id"), str):
                continue
            cluster = exp.get("cluster") or ""
            jobs = []
            for job_id in exp.get("job_ids") or []:
                key = job_key(cluster, str(job_id))
                if key in history:
                    jobs.append(history[key])
                    matched_jobs.add(key)
            latest = max(jobs, key=lambda j: (bool(j.get("live")), j.get("last_seen") or ""), default={})
            wandb = exp.get("wandb") or []
            records.append({
                "id": "ledger:" + exp["id"], "source": "ledger", "title": exp.get("title") or exp["id"],
                "summary": exp.get("summary") or "", "status": exp.get("status") or "unknown",
                "cluster": cluster, "job_ids": exp.get("job_ids") or [], "job_id": latest.get("job_id") or "",
                "task": latest.get("task") or "", "live": bool(latest.get("live")),
                "live_state": latest.get("state") if latest.get("live") else "",
                "iteration": latest.get("iteration"), "max_iterations": latest.get("max_iterations"),
                "success": latest.get("success"), "badge": latest.get("badge") or "",
                "wandb_url": latest.get("wandb_url") or (wandb[0] if wandb else ""),
                "question_id": exp.get("question_id") or "", "tags": exp.get("tags") or [],
                "created": exp.get("created") or "", "updated": exp.get("updated") or "",
            })
    for key, job in history.items():
        if key in matched_jobs or not isinstance(job, dict):
            continue
        records.append({
            "id": "job:" + key, "source": "job", "title": job.get("name") or f"job {job.get('job_id', '')}",
            "summary": job.get("task") or job.get("error") or "", "status": (job.get("state") or "unknown").lower(),
            "cluster": job.get("cluster") or "", "job_ids": [job.get("job_id")], "job_id": job.get("job_id") or "",
            "task": job.get("task") or "", "live": bool(job.get("live")),
            "live_state": job.get("state") if job.get("live") else "",
            "iteration": job.get("iteration"), "max_iterations": job.get("max_iterations"),
            "success": job.get("success"), "badge": job.get("badge") or "",
            "wandb_url": job.get("wandb_url") or "", "question_id": "", "tags": [],
            "created": job.get("first_seen") or "", "updated": job.get("last_seen") or "",
        })
    records.sort(key=lambda row: (row["updated"], row["title"]), reverse=True)
    return records
