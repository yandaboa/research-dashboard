"""Local web viewer for the experiment/diff ledger written by scripts/tools/ledger.py."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_catalog import archive_snapshot, load_catalog  # noqa: E402
from jobs_poll import CLUSTERS, collect as collect_jobs, collect_storage, write_snapshot  # noqa: E402
from ledger import atomic_write, ledger_root, metrics_dir, now_ts, statuses_for, subdirs  # noqa: E402

VIEWER_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger_viewer.html")
JOBS_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs_viewer.html")
IDEAS_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ideas_viewer.html")
EXPERIMENTS_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments_viewer.html")
EDITABLE_FIELDS = ("status", "notes", "results", "conclusion", "summary", "title", "takeaways", "text", "why")
LIST_FIELDS = ("takeaways",)  # edited as one-per-line text in the GUI, posted as a list


def load_dir(path: str) -> list[dict]:
    entries = []
    if not os.path.isdir(path):
        return entries
    for name in sorted(os.listdir(path)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(path, name)) as f:
                entries.append(json.load(f))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skipping {name}: {exc}", flush=True)
    return entries


def find_entry(root: str, entry_id: str) -> tuple[str, dict] | tuple[None, None]:
    for d in subdirs(root)[:4]:
        path = os.path.join(d, f"{entry_id}.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return path, json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"failed to read {path}: {exc}", flush=True)
                return None, None
    return None, None


STORAGE_KEYS = ("storage", "storage_loading", "storage_error", "storage_collected_at")


class JobsPoller:
    """Refreshes the live-jobs snapshot in a daemon thread so /api/jobs never waits on ssh.

    Storage reports (hyakstorage/quota/df) are slower-moving: refreshed every STORAGE_AUTO_S or on demand
    (POST /api/storage), one run at a time per cluster, kept across polls and overlaid onto clusters[n].
    """

    STORAGE_AUTO_S = 30 * 60
    STORAGE_MIN_GAP_S = 60

    def __init__(self, root: str, interval: int) -> None:
        self.root, self.interval = root, interval
        self.snapshot: dict = {"generated": None, "clusters": {}, "pending": True}
        try:
            with open(os.path.join(root, "jobs_live.json")) as f:
                self.snapshot = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
        self._lock = threading.Lock()
        self.storage: dict[str, dict] = {n: {"storage": None, "storage_loading": False, "storage_error": None,
                                             "storage_collected_at": None} for n in CLUSTERS}
        self._storage_started: dict[str, float] = {}
        for n, c in (self.snapshot.get("clusters") or {}).items():  # keep the last report across restarts
            if n in self.storage and isinstance(c, dict) and c.get("storage"):
                self.storage[n].update({k: c.get(k) for k in STORAGE_KEYS})
                self.storage[n]["storage_loading"] = False
                try:
                    self._storage_started[n] = datetime.fromisoformat(c.get("storage_collected_at")).timestamp()
                except (TypeError, ValueError):
                    pass

    def start(self) -> None:
        threading.Thread(target=self._run, name="jobs-poller", daemon=True).start()

    def get(self) -> dict:
        with self._lock:
            return self._overlay(self.snapshot)

    def _overlay(self, snap: dict) -> dict:
        """Shallow copy of snap with the storage fields on every Slurm cluster entry (caller holds the lock)."""
        clusters = snap.get("clusters")
        if not isinstance(clusters, dict):
            return snap
        out = dict(snap)
        out["clusters"] = {n: (dict(c, **self.storage[n]) if n in self.storage and isinstance(c, dict) else c)
                           for n, c in clusters.items()}
        return out

    def request_storage(self, name: str) -> tuple[bool, str]:
        """Start a background storage check; (started, reason)."""
        if name not in self.storage:
            return False, f"unknown cluster {name!r}"
        with self._lock:
            st = self.storage[name]
            if st["storage_loading"]:
                return False, "a storage check is already running"
            since = time.time() - self._storage_started.get(name, 0.0)
            if since < self.STORAGE_MIN_GAP_S:
                return False, f"last check started {int(since)} s ago (min {self.STORAGE_MIN_GAP_S} s apart)"
            st["storage_loading"] = True
            self._storage_started[name] = time.time()
        threading.Thread(target=self._storage_run, args=(name,), name=f"storage-{name}", daemon=True).start()
        return True, "started"

    def _storage_run(self, name: str) -> None:
        try:
            result, error = collect_storage(name), None
        except Exception as exc:  # noqa: BLE001 -- reported in the payload, never fatal
            result, error = None, f"{type(exc).__name__}: {exc}"
        with self._lock:
            st = self.storage[name]
            if result is not None:
                st["storage"], st["storage_collected_at"] = result, result.get("collected_at") or now_ts()
            st["storage_error"], st["storage_loading"] = error, False
            snap = self._overlay(self.snapshot)
        if snap.get("generated"):
            try:
                write_snapshot(snap, self.root)
            except OSError as exc:
                print(f"jobs snapshot write failed: {exc}", flush=True)

    def _storage_due(self) -> None:
        for name in self.storage:
            if time.time() - self._storage_started.get(name, 0.0) >= self.STORAGE_AUTO_S:
                self.request_storage(name)

    def _run(self) -> None:
        while True:
            t0 = time.time()
            self._storage_due()
            try:
                snap = collect_jobs()
                with self._lock:
                    merged = self._overlay(snap)
                write_snapshot(merged, self.root)
                try:
                    archive_snapshot(snap, self.root)
                except (OSError, ValueError) as exc:
                    print(f"job history update failed: {exc}", flush=True)
            except Exception as exc:  # noqa: BLE001 -- keep polling no matter what
                print(f"jobs poll failed: {exc}", flush=True)
                snap = {"generated": now_ts(), "clusters": {}, "error": str(exc)}
            with self._lock:
                self.snapshot = snap
            time.sleep(max(1.0, self.interval - (time.time() - t0)))


class Handler(BaseHTTPRequestHandler):
    root = ledger_root()
    jobs: JobsPoller | None = None
    ideas_lock = threading.Lock()

    def _ideas_path(self) -> str:
        return os.path.join(self.root, "ideas.json")

    def _experiment_links_path(self) -> str:
        return os.path.join(self.root, "experiment_links.json")

    def _read_experiment_links(self) -> dict:
        try:
            with open(self._experiment_links_path()) as f:
                links = json.load(f)
        except FileNotFoundError:
            return {}
        if not isinstance(links, dict):
            raise ValueError("experiment links must be an object")
        return links

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, content_type: str, no_store: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json; charset=utf-8", no_store=True)

    def _send_html(self, html_path: str) -> None:
        try:
            with open(html_path, "rb") as f:
                body = f.read()
        except OSError as exc:
            self._send_json(500, {"error": f"cannot read {os.path.basename(html_path)}: {exc}"})
            return
        self._send(200, body, "text/html; charset=utf-8", no_store=True)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(VIEWER_HTML)
            return

        if path == "/jobs":
            self._send_html(JOBS_HTML)
            return

        if path == "/ideas":
            self._send_html(IDEAS_HTML)
            return

        if path == "/experiments":
            self._send_html(EXPERIMENTS_HTML)
            return

        if path == "/api/experiments":
            snapshot = self.jobs.get() if self.jobs else None
            self._send_json(200, {"experiments": load_catalog(self.root, snapshot), "generated": now_ts()})
            return

        if path == "/api/experiment-links":
            try:
                with self.ideas_lock:
                    links = self._read_experiment_links()
                    try:
                        with open(self._ideas_path()) as f:
                            ideas = json.load(f)
                        idea_ids = {node.get("id") for node in ideas.get("nodes", []) if isinstance(node, dict)}
                    except FileNotFoundError:
                        idea_ids = set()
                    links = {exp_id: idea_id for exp_id, idea_id in links.items() if idea_id in idea_ids}
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(500, {"error": f"cannot load experiment links: {exc}"})
                return
            self._send_json(200, {"links": links})
            return

        if path == "/api/ideas":
            try:
                with self.ideas_lock:
                    with open(self._ideas_path()) as f:
                        payload = json.load(f)
            except FileNotFoundError:
                payload = {"nodes": [], "edges": []}
            except (OSError, json.JSONDecodeError) as exc:
                self._send_json(500, {"error": f"cannot load ideas: {exc}"})
                return
            self._send_json(200, payload)
            return

        if path == "/api/jobs":
            if self.jobs is None:
                self._send_json(503, {"error": "jobs polling disabled (--no-jobs)", "clusters": {}})
                return
            self._send_json(200, self.jobs.get())
            return

        if path == "/api/data":
            questions_dir, diffs_dir, exp_dir, truths_dir, _ = subdirs(self.root)
            payload = {
                "questions": load_dir(questions_dir),
                "diffs": load_dir(diffs_dir),
                "experiments": load_dir(exp_dir),
                "truths": load_dir(truths_dir),
                "generated": now_ts(),
            }
            self._send_json(200, payload)
            return

        if path.startswith("/api/metrics/"):
            entry_id = unquote(path[len("/api/metrics/") :])
            cache_path = os.path.join(metrics_dir(self.root), f"{os.path.basename(entry_id)}.json")
            if not entry_id or not os.path.exists(cache_path):
                self._send_json(404, {"error": "no metrics for this entry"})
                return
            with open(cache_path, "rb") as f:
                self._send(200, f.read(), "application/json; charset=utf-8", no_store=True)
            return

        if path.startswith("/api/patch/"):
            entry_id = unquote(path[len("/api/patch/") :])
            _, entry = find_entry(self.root, entry_id)
            if entry is None:
                self._send_json(404, {"error": "unknown id"})
                return
            rel = entry.get("patch")
            patch_path = os.path.join(self.root, rel) if rel else None
            if not patch_path or not os.path.exists(patch_path):
                self._send_json(404, {"error": "no patch for this entry"})
                return
            with open(patch_path, "rb") as f:
                self._send(200, f.read(), "text/plain; charset=utf-8", no_store=True)
            return

        self._send_json(404, {"error": "not found"})

    def _same_origin(self) -> bool:
        """Cluster Observatory's POST guard: a custom header (forces a CORS preflight we never answer) plus,
        when the browser sends Origin, an origin that is this host (direct, or via the Tailscale funnel)."""
        if self.headers.get("X-Dashboard") != "1":
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        host = (urlparse(origin).netloc or "").lower()
        hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        allowed = {(self.headers.get(h) or "").lower() for h in ("Host", "X-Forwarded-Host")} - {""}
        allowed |= {o.strip().lower() for o in os.environ.get("LEDGER_EXTRA_ORIGINS", "").split(",") if o.strip()}
        return host in allowed or hostname in ("127.0.0.1", "localhost") or hostname.endswith(".ts.net")

    def _storage_request(self) -> None:
        if not self._same_origin():
            self._send_json(403, {"error": "same-origin requests only"})
            return
        if self.jobs is None:
            self._send_json(503, {"error": "jobs polling disabled (--no-jobs)"})
            return
        name = (parse_qs(urlparse(self.path).query).get("cluster") or [""])[0]
        if name not in CLUSTERS:
            self._send_json(400, {"error": f"cluster must be one of {sorted(CLUSTERS)}"})
            return
        started, reason = self.jobs.request_storage(name)
        self._send_json(202, {"ok": True, "started": started, "reason": reason})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/storage":
            self._storage_request()
            return
        if path == "/api/ideas":
            self._save_ideas()
            return
        if path == "/api/experiment-links":
            self._save_experiment_link()
            return
        if path != "/api/update":
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"bad json: {exc}"})
            return

        entry_id = body.get("id")
        fields = body.get("fields")
        if not isinstance(entry_id, str) or not isinstance(fields, dict) or not fields:
            self._send_json(400, {"error": "expected {id, fields}"})
            return

        entry_path, entry = find_entry(self.root, entry_id)
        if entry is None:
            self._send_json(404, {"error": "unknown id"})
            return

        kind = entry.get("kind", "diff")
        allowed_status = statuses_for(kind)
        for key, value in fields.items():
            if key not in EDITABLE_FIELDS:
                self._send_json(400, {"error": f"field not editable: {key}"})
                return
            if key in LIST_FIELDS:
                if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                    self._send_json(400, {"error": f"field {key} must be a list of strings"})
                    return
                continue
            if not isinstance(value, str):
                self._send_json(400, {"error": f"field {key} must be a string"})
                return
            if key == "status" and value not in allowed_status:
                self._send_json(400, {"error": f"status for a {kind} must be one of {list(allowed_status)}"})
                return

        entry.update(fields)
        entry["updated"] = now_ts()
        atomic_write(entry_path, json.dumps(entry, indent=2) + "\n")
        self._send_json(200, entry)

    def _save_ideas(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= 2_000_000:
            self._send_json(413, {"error": "ideas payload must be under 2 MB"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": f"bad json: {exc}"})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list) or not isinstance(payload.get("edges"), list):
            self._send_json(400, {"error": "expected nodes and edges arrays"})
            return
        nodes, edges = payload["nodes"], payload["edges"]
        if len(nodes) > 1000 or len(edges) > 3000:
            self._send_json(400, {"error": "too many nodes or links"})
            return
        ids = set()
        for node in nodes:
            if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not 0 < len(node["id"]) <= 100:
                self._send_json(400, {"error": "invalid node id"})
                return
            if node["id"] in ids or not all(isinstance(node.get(k), str) and len(node[k]) <= limit for k, limit in (("title", 200), ("detail", 20000), ("color", 20))):
                self._send_json(400, {"error": "invalid node text or duplicate id"})
                return
            if not all(type(node.get(k)) in (int, float) and math.isfinite(node[k]) and abs(node[k]) <= 1_000_000 for k in ("x", "y")) or not isinstance(node.get("expanded"), bool):
                self._send_json(400, {"error": "invalid node position or state"})
                return
            for key, minimum in (("width", 250), ("expandedHeight", 190), ("collapsedHeight", 100)):
                if key in node and (type(node[key]) not in (int, float) or not math.isfinite(node[key]) or not minimum <= node[key] <= 1200):
                    self._send_json(400, {"error": f"invalid node {key}"})
                    return
            ids.add(node["id"])
        for edge in edges:
            if not isinstance(edge, dict) or not isinstance(edge.get("from"), str) or not isinstance(edge.get("to"), str) or edge["from"] not in ids or edge["to"] not in ids or edge["from"] == edge["to"]:
                self._send_json(400, {"error": "invalid link"})
                return
        try:
            with self.ideas_lock:
                atomic_write(self._ideas_path(), json.dumps({"nodes": nodes, "edges": edges}, indent=2, ensure_ascii=False) + "\n")
        except OSError as exc:
            self._send_json(500, {"error": f"cannot save ideas: {exc}"})
            return
        self._send_json(200, {"saved": True})

    def _save_experiment_link(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= 2048:
            self._send_json(413, {"error": "link payload too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": f"bad json: {exc}"})
            return
        exp_id = payload.get("experiment_id") if isinstance(payload, dict) else None
        idea_id = payload.get("idea_id") if isinstance(payload, dict) else None
        if not isinstance(exp_id, str) or len(exp_id) > 250 or (idea_id is not None and (not isinstance(idea_id, str) or len(idea_id) > 100)):
            self._send_json(400, {"error": "expected experiment_id and idea_id (or null)"})
            return
        snapshot = self.jobs.get() if self.jobs else None
        if exp_id not in {row["id"] for row in load_catalog(self.root, snapshot)}:
            self._send_json(404, {"error": "unknown experiment"})
            return
        try:
            with self.ideas_lock:
                with open(self._ideas_path()) as f:
                    ideas = json.load(f)
                if idea_id is not None and idea_id not in {node.get("id") for node in ideas.get("nodes", []) if isinstance(node, dict)}:
                    self._send_json(404, {"error": "unknown idea"})
                    return
                idea_ids = {node.get("id") for node in ideas.get("nodes", []) if isinstance(node, dict)}
                links = {exp: idea for exp, idea in self._read_experiment_links().items() if idea in idea_ids}
                if idea_id is None:
                    links.pop(exp_id, None)
                else:
                    links[exp_id] = idea_id
                atomic_write(self._experiment_links_path(), json.dumps(links, indent=2, ensure_ascii=False) + "\n")
        except FileNotFoundError:
            self._send_json(404, {"error": "no ideas yet"})
            return
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(500, {"error": f"cannot save experiment link: {exc}"})
            return
        self._send_json(200, {"links": links})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the ledger viewer.")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--root", default=None)
    parser.add_argument("--jobs-interval", type=int, default=60, help="seconds between cluster job polls")
    parser.add_argument("--no-jobs", action="store_true", help="do not poll clusters for /jobs")
    args = parser.parse_args()

    root = args.root or ledger_root()
    assert os.path.isdir(root), f"ledger root does not exist: {root} (run ledger.py add-diff first)"
    Handler.root = root
    if not args.no_jobs:
        Handler.jobs = JobsPoller(root, args.jobs_interval)
        Handler.jobs.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ledger root: {root}")
    print(f"serving on http://{args.host}:{args.port}  ({datetime.now().isoformat(timespec='seconds')})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
