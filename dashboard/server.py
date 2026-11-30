"""Local dashboard for recorded runs and live Agent Lenz evaluations."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import telemetry

ASSETS = Path(__file__).parent
SAVED = [run for path in sorted((ROOT / ".agent-lenz").glob("*-results.json"))
         for run in json.loads(path.read_text(encoding="utf-8"))["runs"]]
worker_lock = Lock()


def list_runs():
    local = telemetry.runs()
    local_ids = {r["id"] for r in local}
    return local + [{k: v for k, v in run.items() if k not in ("traces", "counts")}
                    for run in SAVED if run["id"] not in local_ids]


def load_run(run_id):
    for run in SAVED:
        if run["id"] == run_id:
            return run
    if not telemetry.runs():
        return None
    return telemetry.details(run_id)


def work(source, guarded, run_id):
    try:
        if source == "DeepEval":
            from evaluations.eval_all import main
            main(guarded, run_id)
        else:
            from evaluations.refund_benchmark import run_suite
            run_suite(source, guarded, run_id)
    except Exception as exc:
        telemetry.end_run(run_id, str(exc) or type(exc).__name__)
    finally:
        worker_lock.release()


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, code, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/runs":
            self.reply(200, list_runs())
        elif path == "/api/benchmarks":
            rows = [row for path in sorted((ROOT / "benchmarks").glob("*-summary.json"))
                    for row in json.loads(path.read_text(encoding="utf-8"))]
            self.reply(200, {"rows": rows, "recording": (ROOT / ".agent-lenz/recorded_calls.json").is_file()})
        elif path.startswith("/api/runs/"):
            run = load_run(path.removeprefix("/api/runs/"))
            self.reply(200 if run else 404, run or {"error": "Unknown run"})
        elif path in ("/", "/dashboard.css", "/dashboard.js"):
            name = "index.html" if path == "/" else path[1:]
            mime = {"html": "text/html", "css": "text/css", "js": "text/javascript"}[name.split(".")[-1]]
            self.reply(200, (ASSETS / name).read_bytes(), mime)
        else:
            self.reply(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/api/runs":
            return self.reply(404, {"error": "Unknown route"})
        allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if (self.headers.get("Host") not in allowed_hosts or
                self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}") or
                self.headers.get_content_type() != "application/json"):
            return self.reply(403, {"error": "Launch runs from the local dashboard."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024:
                raise ValueError()
            options = json.loads(self.rfile.read(size))
            source, guarded = options["source"], options["guarded"]
            if source not in ("Fixture demo", "Recorded replay", "Live model", "Live Gemini", "Live Ollama", "DeepEval") or type(guarded) is not bool:
                raise ValueError()
        except (ValueError, TypeError, KeyError):
            return self.reply(400, {"error": "Select a valid source and guardrail mode."})
        if not worker_lock.acquire(blocking=False):
            return self.reply(409, {"error": "An evaluation is already running."})
        try:
            if source in ("Live model", "Live Gemini", "Live Ollama"):
                from models import provider
                source = "Live Gemini" if provider == "gemini" else "Live Ollama"
            run_id = telemetry.start_run(source, guarded, 7)
            Thread(target=work, args=(source, guarded, run_id)).start()
        except BaseException:
            worker_lock.release()
            raise
        self.reply(202, {"id": run_id})

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        print(f"Agent Lenz dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
