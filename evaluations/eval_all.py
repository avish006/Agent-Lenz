import sys
import argparse
import json
import os
from pathlib import Path


from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig, AsyncConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

if __package__:
    from .dataset import FIXTURE_DATE, dataset
    from .model import eval_model
    from .refund_benchmark import normalized
else:
    from dataset import FIXTURE_DATE, dataset
    from model import eval_model
    from refund_benchmark import normalized


SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the items requested by the user. If the customer or requested item
cannot be found, do not issue a refund ticket and explain why.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""


def build_metrics():
    """Keep the thresholds and evaluator model used by the individual scripts."""
    trace_metrics = [
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            task=SUCCESSFUL_TASK_DESCRIPTION,
            include_reason=True,
        ),
        StepEfficiencyMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanQualityMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanAdherenceMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
    ]
    single_turn_metrics = [
        ArgumentCorrectnessMetric(
            threshold=None, 
            model=eval_model,
            include_reason=True,
        ),
        ToolCorrectnessMetric(
            threshold=0.9, 
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
            should_exact_match=True, should_consider_ordering=True,
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "Check that the actual output and expected output have the same "
                "logical conclusion about the user's request.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=False,
        ),
    ]
    return trace_metrics, single_turn_metrics


def canonical_tool(name, parameters):
    name, parameters = normalized(name, parameters or {})
    return ToolCall(name=name, input_parameters=json.loads(parameters))


def component_case(golden, answer, calls):
    return LLMTestCase(
        input=golden.input, actual_output=answer, expected_output=golden.expected_output,
        tools_called=[canonical_tool(c["name"], c["args"]) for c in calls if c["status"] == "executed"],
        expected_tools=[canonical_tool(tool.name, tool.input_parameters) for tool in golden.expected_tools],
    )


def judge_case(golden, graph, metrics, cache, display, trace_id):
    """Score the same agent response at trace and single-turn level."""
    from deepeval.dataset import EvaluationDataset
    import telemetry

    trace_metrics, single_turn_metrics = metrics
    iterator = EvaluationDataset(goldens=[golden]).evals_iterator(
        metrics=trace_metrics, cache_config=cache, display_config=display,
        async_config=AsyncConfig(run_async=False),
    )
    try:
        next(iterator)
        response = graph.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={"callbacks": [CallbackHandler()], "recursion_limit": 20},
        )
        answer = response["structured_response"].answer
        telemetry.end_trace(trace_id, "judging", answer)
        try:
            next(iterator)
        except StopIteration as finished:
            trace_results = finished.value.test_results
        else:
            raise RuntimeError("Expected a single golden for this trace.")
    finally:
        iterator.close()

    case = component_case(golden, answer, telemetry.calls_for(trace_id))
    single = evaluate(test_cases=[case], metrics=single_turn_metrics, cache_config=cache,
                      display_config=display, async_config=AsyncConfig(max_concurrent=2, throttle_value=1.0))
    checks = {}
    reasons = []
    for result in [*trace_results, *single.test_results]:
        for metric in result.metrics_data or []:
            checks[metric.name] = {"score": metric.score, "threshold": metric.threshold,
                                   "passed": metric.success, "reason": metric.reason}
            if metric.error or metric.success is False:
                reasons.append(f"{metric.name}: {metric.error or metric.reason or 'below threshold'}")
    if len(checks) != len(trace_metrics) + len(single_turn_metrics):
        raise RuntimeError(f"DeepEval returned {len(checks)} of seven metrics.")
    telemetry.end_trace(trace_id, "failed" if reasons else "passed", answer, reasons, checks)


def main(guarded=True, run_id=None):
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent import build_agent
    from models import model, provider
    import telemetry

    run_id = run_id or telemetry.start_run("DeepEval", guarded, len(dataset.goldens))
    clock = telemetry.eval_date.set(FIXTURE_DATE)
    try:
        telemetry.save_settings(run_id, {"fixture_date": FIXTURE_DATE.isoformat(), "model": model.model,
                                        "judge": eval_model.name, "provider": provider, "recursion_limit": 20,
                                        "max_output_tokens": getattr(model, "max_output_tokens", None),
                                        "requests_per_minute": os.getenv("GEMINI_REQUESTS_PER_MINUTE", "15")})
        metrics = build_metrics()
        graph = build_agent(model, guarded)
        cache = CacheConfig(use_cache=False, write_cache=False)
        display = DisplayConfig(inspect_after_run=False)
        for i, golden in enumerate(dataset.goldens, start=1):
            trace_id = telemetry.start_trace(run_id, f"golden-{i}", golden.input, golden.expected_output)
            token = telemetry.active_trace.set(trace_id)
            try:
                judge_case(golden, graph, metrics, cache, display, trace_id)
            except BaseException as exc:
                telemetry.end_trace(trace_id, "error", reasons=[str(exc) or type(exc).__name__])
                if not isinstance(exc, Exception):
                    raise
            finally:
                telemetry.active_trace.reset(token)
        telemetry.end_run(run_id)
    except BaseException as exc:
        telemetry.end_run(run_id, str(exc) or type(exc).__name__)
        raise
    finally:
        telemetry.eval_date.reset(clock)
    traces = telemetry.details(run_id)["traces"]
    passed = sum(t["status"] == "passed" for t in traces)
    print(f"DeepEval run {run_id}: {passed}/{len(traces)} cases passed across seven metrics.")
    return telemetry.details(run_id)


def summary(run):
    metrics = {}
    for trace in run["traces"]:
        for name, check in trace["checks"].items():
            metric = metrics.setdefault(name, {"passed": None if check["threshold"] is None else 0,
                                               "evaluated": 0, "threshold": check["threshold"]})
            metric["evaluated"] += 1
            if metric["passed"] is not None:
                metric["passed"] += check["passed"] is True
    return {
        "source": run["source"], "guarded": bool(run["guarded"]), "total": run["total"],
        "settings": run["settings"], "passed": sum(t["status"] == "passed" for t in run["traces"]),
        "failed": sum(t["status"] == "failed" for t in run["traces"]),
        "error": sum(t["status"] == "error" for t in run["traces"]),
        "blocked_attempts": sum(c["status"] == "blocked" for t in run["traces"] for c in t["calls"]),
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score seven refund cases with the configured agent and judge.")
    parser.add_argument("--mode", choices=("before", "after", "both"), default="after")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    results = [main(guarded) for guarded in ([False, True] if args.mode == "both" else [args.mode == "after"])]
    if args.export:
        args.export.write_text(json.dumps({"runs": results}, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.write_text(json.dumps([summary(run) for run in results], indent=2) + "\n", encoding="utf-8")
