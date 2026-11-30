"""Local, durable run and tool traces shared by the agent and dashboard."""
import json
import os
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
active_trace = ContextVar("active_trace", default=None)
eval_date = ContextVar("eval_date", default=None)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def connection():
    path = Path(os.environ.get("AGENT_LENZ_DB", ROOT / ".agent-lenz" / "runs.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=20)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def start_run(source, guarded, total):
    run_id = str(uuid4())
    with connection() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, source TEXT, guarded INTEGER, total INTEGER,
                started TEXT, status TEXT, error TEXT
            );
            CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY, run_id TEXT, case_id TEXT, prompt TEXT, expected TEXT,
                started TEXT, status TEXT, answer TEXT, reasons TEXT, checks TEXT
            );
            CREATE TABLE IF NOT EXISTS calls (
                seq INTEGER PRIMARY KEY, trace_id TEXT, name TEXT, args TEXT,
                started TEXT, finished TEXT, status TEXT, result TEXT
            );
            CREATE INDEX IF NOT EXISTS traces_run ON traces(run_id);
            CREATE INDEX IF NOT EXISTS calls_trace ON calls(trace_id);
        """)
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,'running','')",
                   (run_id, source, guarded, total, now()))
    return run_id


def end_run(run_id, error=""):
    with connection() as db:
        db.execute("UPDATE runs SET status=?, error=? WHERE id=?",
                   ("error" if error else "complete", error, run_id))


def save_settings(run_id, settings):
    with connection() as db:
        db.execute("CREATE TABLE IF NOT EXISTS run_settings (run_id TEXT PRIMARY KEY, settings TEXT)")
        db.execute("INSERT OR REPLACE INTO run_settings VALUES (?,?)", (run_id, json.dumps(settings)))


def record_answer_change(trace_id, original):
    with connection() as db:
        db.execute("CREATE TABLE IF NOT EXISTS original_answers (trace_id TEXT PRIMARY KEY, answer TEXT)")
        db.execute("INSERT OR REPLACE INTO original_answers VALUES (?,?)", (trace_id, original))


def start_trace(run_id, case_id, prompt, expected=""):
    trace_id = str(uuid4())
    with connection() as db:
        db.execute("INSERT INTO traces VALUES (?,?,?,?,?,?,'running','','[]','{}')",
                   (trace_id, run_id, case_id, prompt, expected, now()))
    return trace_id


def end_trace(trace_id, status, answer=None, reasons=(), checks=None):
    with connection() as db:
        db.execute("UPDATE traces SET status=?, answer=COALESCE(?,answer), reasons=?, checks=? WHERE id=?",
                   (status, answer, json.dumps(reasons), json.dumps(checks or {}), trace_id))


def start_call(name, args):
    with connection() as db:
        return db.execute("INSERT INTO calls(trace_id,name,args,started,status) VALUES(?,?,?,?,'running')",
                          (active_trace.get(), name, json.dumps(args), now())).lastrowid


def end_call(seq, status, result):
    with connection() as db:
        db.execute("UPDATE calls SET finished=?, status=?, result=? WHERE seq=?",
                   (now(), status, str(result), seq))


def runs():
    with connection() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='runs'").fetchone():
            return []
        return [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY rowid DESC")]


def _calls(db, trace_id):
    return [dict(c, args=json.loads(c["args"])) for c in db.execute(
        "SELECT name,args,started,finished,status,result FROM calls WHERE trace_id=? ORDER BY seq", (trace_id,))]


def calls_for(trace_id):
    with connection() as db:
        return _calls(db, trace_id)


def details(run_id):
    with connection() as db:
        db.execute("BEGIN")
        run = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if run is None:
            return None
        settings = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='run_settings'").fetchone():
            row = db.execute("SELECT settings FROM run_settings WHERE run_id=?", (run_id,)).fetchone()
            if row:
                settings = json.loads(row[0])
        traces = []
        originals = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='original_answers'").fetchone():
            originals = dict(db.execute("SELECT a.trace_id,a.answer FROM original_answers a "
                                        "JOIN traces t ON a.trace_id=t.id WHERE t.run_id=?", (run_id,)))
        for row in db.execute("SELECT * FROM traces WHERE run_id=? ORDER BY rowid", (run_id,)):
            trace = dict(row)
            trace["reasons"] = json.loads(trace["reasons"])
            trace["checks"] = json.loads(trace["checks"])
            trace["calls"] = _calls(db, trace["id"])
            if trace["id"] in originals:
                trace["original_answer"] = originals[trace["id"]]
            traces.append(trace)
        return dict(run, traces=traces, settings=settings)
