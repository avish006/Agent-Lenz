import sys
from contextlib import contextmanager
from uuid import uuid4
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

from models import model
from tools import calculate_right_refund, get_today_date
from tools import issue_refund_ticket, get_user_purchase_history
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from prompts import agent_system_prompt
from objects import Answer
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage, AIMessage
from guardrails import RefundTools, completed_calls
import telemetry

def build_agent(chat_model, guarded=True):
    prompt = agent_system_prompt
    if guarded:
        prompt += """
For a refund request, first look up purchases and identify the requested items.
If none of those items were purchased, explain that and stop tool use.
For an information-only request, return the purchase history and stop tool use.
For requested items that were purchased, call get_today_date and compare each
purchase date with today. Only price items aged 0 through 30 days inclusive.
Issue a ticket only for the exact successful quote. Run dependent calls in
separate steps. If a call is blocked, use its reason to revise your answer
or retry with just the eligible items. Report only tickets actually issued.
"""
    graph = create_agent(
        model=chat_model, system_prompt=prompt, middleware=[RefundTools(guarded)],
        tools=[calculate_right_refund, get_user_purchase_history, issue_refund_ticket, get_today_date],
        response_format=ToolStrategy(Answer), checkpointer=InMemorySaver(),
    )
    invoke, ainvoke = graph.invoke, graph.ainvoke

    def traced_invoke(input, config=None, **kwargs):
        with _turn(input, config, guarded) as (cfg, finish):
            return finish(invoke(input, config=cfg, **kwargs))

    async def traced_ainvoke(input, config=None, **kwargs):
        with _turn(input, config, guarded) as (cfg, finish):
            return finish(await ainvoke(input, config=cfg, **kwargs))

    graph.invoke = traced_invoke
    graph.ainvoke = traced_ainvoke
    return graph

@contextmanager
def _turn(input_data, config, guarded):
    cfg = dict(config) if config else {}
    cfg["configurable"] = dict(cfg.get("configurable", {}))
    cfg["configurable"].setdefault("thread_id", str(uuid4()))
    trace_id = telemetry.active_trace.get()
    owner = trace_id is None
    if owner:
        messages = input_data.get("messages", []) if isinstance(input_data, dict) else []
        last = messages[-1] if messages else ""
        prompt = last.get("content") if isinstance(last, dict) else getattr(last, "content", str(last))
        run_id = telemetry.start_run("Agent invocation", guarded, 1)
        trace_id = telemetry.start_trace(run_id, "conversation", str(prompt))
        token = telemetry.active_trace.set(trace_id)
    cfg["metadata"] = {**(cfg.get("metadata") or {}), "agent_lenz_trace_id": trace_id}
    def finish(result):
        _ensure_answer(result)
        if guarded:
            _reconcile_ticket(result, trace_id)
        result["trace_id"] = trace_id
        if owner:
            telemetry.end_trace(trace_id, "complete", result["structured_response"].answer)
            telemetry.end_run(run_id)
        return result
    try:
        yield cfg, finish
    except BaseException as exc:
        if owner:
            telemetry.end_trace(trace_id, "error", reasons=[str(exc) or type(exc).__name__])
            telemetry.end_run(run_id, str(exc) or type(exc).__name__)
        raise
    finally:
        if owner:
            telemetry.active_trace.reset(token)


def _reconcile_ticket(result, trace_id):
    calls = completed_calls(result.get("messages", []))
    blocks = [msg for _, _, msg in calls if msg.additional_kwargs.get("refund_guardrail")]
    if not blocks:
        return
    # A recorded or live model can claim success even after a blocked ticket.
    tickets = [args["refund_amount"] for name, args, msg in calls
               if name == "issue_refund_ticket" and msg.status == "success"]
    answer = result["structured_response"]
    if tickets:
        amounts = ", ".join(f"${amount}" for amount in tickets)
        text = f"Refund ticket issued for {amounts}."
    else:
        text = "No refund ticket was issued."
    # Include the actionable item-level denial when a mixed basket was rejected.
    for msg in blocks:
        if "is ineligible" in msg.content:
            text += " " + msg.content.split(" Retry only")[0]
            break
    if not tickets and "is ineligible" not in text:
        text += " " + blocks[0].content
    telemetry.record_answer_change(trace_id, answer.answer)
    result["structured_response"] = Answer(answer=text, conversation=not tickets and "is ineligible" not in text)


def _ensure_answer(result):
    if result.get("structured_response") is None:
        last_text = ""
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content:
                last_text = msg.content
                break
        if not last_text:
            last_text = "I have processed your request."
        
        lower = last_text.lower()
        is_done = (
            "refund ticket" in lower
            or "no refund will be issued" in lower
            or "not eligible" in lower
            or "outside 30 days" in lower
            or "outside of the 30" in lower
        )
        result["structured_response"] = Answer(
            answer=last_text,
            conversation=not is_done
        )


agent = build_agent(model)

def run_conversation():
    config = {"configurable": {"thread_id": str(uuid4())}}

    text = "I would like to request a refund"
    print(text)

    question = HumanMessage(content=text)
    conversation = True

    while conversation:
        response = agent.invoke({"messages": [question]}, config=config)
        structured_response = response["structured_response"]
        print(f"Trace {response['trace_id']}")

        print(structured_response.answer)

        conversation = structured_response.conversation

        if conversation:
            user_input = input("reply: \n")
            question = HumanMessage(content=user_input)

    print("the job is done!")

if __name__ == "__main__":
    run_conversation()
