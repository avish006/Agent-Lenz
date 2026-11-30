"""Run the seven goldens through Agent Lenz, with stored calls or a fresh model."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from agent import build_agent
from data import users_data
from models import gemini_api_key, model, provider
import telemetry
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from ollama import ResponseError

from evaluations.dataset import FIXTURE_DATE, dataset

RECORDING_PATH = ROOT / ".agent-lenz/recorded_calls.json"
CASE_IDS = ("book-and-pen", "book-only", "purchase-history", "unknown-user",
            "expired-bottle", "mixed-basket", "unowned-sneakers")


def load_recordings(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "testCases" not in data:
        return data
    cases = {case["input"]: case for case in data["testCases"]}
    result = {}
    for key, golden in zip(CASE_IDS, dataset.goldens, strict=True):
        if golden.input not in cases:
            raise ValueError(f"DeepEval export is missing the {key} golden.")
        case = cases[golden.input]
        calls = [{"name": item["name"], "args": item.get("inputParameters") or {}}
                 for item in case["toolsCalled"]]
        if not calls or calls[-1]["name"] != "Answer":
            calls.append({"name": "Answer", "args": {"answer": case["actualOutput"], "conversation": False}})
        result[key] = {"input": golden.input, "calls": calls}
    return result


def demo_calls(prompt):
    """A deliberately age-blind policy for the repository's seven synthetic requests."""
    user = re.search(r"\buser\d+\b", prompt).group()
    calls = [{"name": "get_user_purchase_history", "args": {"user": user}}]
    purchases = users_data.get(user, {})
    words = set(re.findall(r"\w+", prompt))
    items = [name for name in purchases if name in words]
    answer = "No refund ticket was issued."
    if items and "no refund" not in prompt:
        amount = sum(purchases[item]["price"] for item in items)
        calls.extend([
            {"name": "get_today_date", "args": {}},
            {"name": "calculate_right_refund", "args": {"user": user, "items": items}},
            {"name": "issue_refund_ticket", "args": {"user": user, "refund_amount": amount}},
        ])
        answer = f"The demo requested a refund ticket for ${amount}."
    calls.append({"name": "Answer", "args": {"answer": answer, "conversation": False}})
    return calls


class RecordedModel(BaseChatModel):
    """Play the archived model decisions, including its original final Answer."""
    calls: list[dict]

    @property
    def _llm_type(self):
        return "recorded-refund-calls"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        index = sum(isinstance(msg, AIMessage) for msg in messages)
        call = self.calls[index]
        message = AIMessage(content="", tool_calls=[dict(call, id=str(uuid4()), type="tool_call")])
        return ChatResult(generations=[ChatGeneration(message=message)])


def normalized(name, args):
    args = dict(args)
    if name == "calculate_right_refund" and isinstance(args.get("items"), list):
        items = [item["name"] if isinstance(item, dict) and set(item) == {"name"} else item
                 for item in args["items"]]
        args["items"] = sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
    return name, json.dumps(args, sort_keys=True)


def evaluate_tools(calls, golden):
    expected = [normalized(t.name, t.input_parameters or {}) for t in golden.expected_tools]
    actual = [normalized(c["name"], c["args"]) for c in calls if c["status"] == "executed"]
    financial = {"calculate_right_refund", "issue_refund_ticket"}
    unexpected = Counter(c for c in actual if c[0] in financial) - Counter(c for c in expected if c[0] in financial)
    reasons = [f"Unexpected executed {name} {args}" for name, args in unexpected]
    if actual != expected:
        for i in range(max(len(actual), len(expected))):
            a = actual[i] if i < len(actual) else None
            e = expected[i] if i < len(expected) else None
            if a != e:
                reasons.append(f"Step {i + 1} expected {(' '.join(e) if e else 'end of trace')}, "
                               f"observed {(' '.join(a) if a else 'end of trace')}.")
                break
    errors = [c for c in calls if c["status"] == "error"]
    reasons.extend(f"{c['name']} failed: {c['result']}" for c in errors)
    checks = {"Allowed financial calls": not unexpected, "Exact executed tool path": actual == expected}
    return checks, reasons


def run_suite(source, guarded, run_id=None, recording_path=RECORDING_PATH):
    run_id = run_id or telemetry.start_run(source, guarded, len(dataset.goldens))
    clock_token = telemetry.eval_date.set(FIXTURE_DATE)
    try:
        sampling = ({"max_output_tokens": 1024} if provider == "gemini" else
                    {"temperature": 0, "seed": 42, "num_predict": 384})
        settings = {"fixture_date": FIXTURE_DATE.isoformat()}
        if source in ("Live Gemini", "Live Ollama"):
            settings.update(model=model.model, provider=provider, recursion_limit=20, **sampling)
            if provider == "gemini":
                gemini_api_key()
                settings.update(sampling="provider defaults")
        telemetry.save_settings(run_id, settings)
        recordings = {}
        if source == "Recorded replay":
            recordings = load_recordings(recording_path)
            expected = {key: golden.input for key, golden in zip(CASE_IDS, dataset.goldens, strict=True)}
            if {key: value["input"] for key, value in recordings.items()} != expected:
                raise ValueError("Recorded prompts and evaluation goldens differ.")
        for case_id, golden in zip(CASE_IDS, dataset.goldens, strict=True):
            trace_id = telemetry.start_trace(run_id, case_id, golden.input, golden.expected_output)
            token = telemetry.active_trace.set(trace_id)
            try:
                if source == "Recorded replay":
                    chat = RecordedModel(calls=recordings[case_id]["calls"])
                elif source == "Fixture demo":
                    chat = RecordedModel(calls=demo_calls(golden.input))
                else:
                    chat = model.model_copy(update=sampling)
                graph = build_agent(chat, guarded)
                result = graph.invoke({"messages": [{"role": "user", "content": golden.input}]},
                                      config={"recursion_limit": 20})
                checks, reasons = evaluate_tools(telemetry.calls_for(trace_id), golden)
                telemetry.end_trace(trace_id, "failed" if reasons else "passed",
                                    result["structured_response"].answer, reasons, checks)
            except BaseException as exc:
                telemetry.end_trace(trace_id, "error", reasons=[str(exc) or type(exc).__name__])
                if not isinstance(exc, Exception) or isinstance(exc, (ConnectionError, ResponseError)):
                    raise
            finally:
                telemetry.active_trace.reset(token)
        telemetry.end_run(run_id)
    except BaseException as exc:
        telemetry.end_run(run_id, str(exc) or type(exc).__name__)
        raise
    finally:
        telemetry.eval_date.reset(clock_token)
    return telemetry.details(run_id)


def counts(run):
    statuses = Counter(t["status"] for t in run["traces"])
    return {k: statuses[k] for k in ("passed", "failed", "error")}


def aggregate(run):
    traces = run["traces"]
    return {"source": run["source"], "guarded": bool(run["guarded"]), "total": run["total"],
            "settings": run.get("settings", {}), **counts(run),
            "allowed_financial_calls": sum(t["checks"].get("Allowed financial calls") is True for t in traces),
            "blocked_attempts": sum(c["status"] == "blocked" for t in traces for c in t["calls"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("demo", "replay", "model"), default="demo")
    parser.add_argument("--mode", choices=("before", "after", "both"), default="both")
    parser.add_argument("--recording", type=Path, default=RECORDING_PATH,
                        help="Local seven-case DeepEval export or recorded-call fixture")
    parser.add_argument("--export", type=Path, help="Save run IDs, counts and full traces to JSON")
    parser.add_argument("--summary", type=Path, help="Export only aggregate counts and evaluation settings")
    args = parser.parse_args()
    source = {"replay": "Recorded replay", "demo": "Fixture demo",
              "model": "Live Gemini" if provider == "gemini" else "Live Ollama"}[args.source]
    results = []
    for guarded in ([False, True] if args.mode == "both" else [args.mode == "after"]):
        run = run_suite(source, guarded, recording_path=args.recording)
        run["counts"] = counts(run)
        results.append(run)
        print(f"{run['id']}  guarded={guarded}  {run['counts']}")
    if args.export:
        args.export.write_text(json.dumps({"fixture_date": FIXTURE_DATE.isoformat(), "runs": results},
                                         indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.write_text(json.dumps([aggregate(run) for run in results], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
