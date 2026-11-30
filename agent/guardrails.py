"""Enforce eligibility at dispatch, using completed tool results in this turn."""
from datetime import date
from contextlib import contextmanager

from langchain.agents.middleware import AgentMiddleware
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from data import users_data
import telemetry


def completed_calls(messages):
    pending = {}
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            pending.clear()
            history.clear()
        elif isinstance(msg, AIMessage):
            pending.update((call["id"], call) for call in msg.tool_calls)
        elif isinstance(msg, ToolMessage) and msg.tool_call_id in pending:
            call = pending[msg.tool_call_id]
            history.append((call["name"], call["args"], msg))
    return history


def rejection(call, messages):
    name, args = call["name"], call["args"]
    if name not in ("calculate_right_refund", "issue_refund_ticket"):
        return ""
    if len(messages[-1].tool_calls) != 1:
        return "Run each pricing or ticket call separately after its prerequisites finish."
    history = completed_calls(messages)
    user = args.get("user")
    purchases = users_data.get(user, {}) if isinstance(user, str) else {}
    # A new lookup changes the customer context and invalidates older quotes.
    for index in range(len(history) - 1, -1, -1):
        tool, params, result = history[index]
        if tool == "get_user_purchase_history":
            if params.get("user") != user or result.status != "success" or not purchases:
                return "Look up this customer's purchase history first."
            history = history[index + 1:]
            break
    else:
        return "Look up this customer's purchase history first."

    if name == "issue_refund_ticket":
        # A rejected ticket does not consume its quote. An issued ticket does.
        latest = next(((tool, params, msg) for tool, params, msg in reversed(history)
                       if tool == "calculate_right_refund" or
                       (tool == "issue_refund_ticket" and msg.status == "success")), None)
        if latest is None or latest[0] != "calculate_right_refund":
            return "A ticket needs a successful eligible quote for this customer."
        _, quoted, result = latest
        amount = args.get("refund_amount")
        if (quoted.get("user") != user or result.status != "success" or type(amount) is not int
                or result.content != f"the value of the refund is: {amount}"):
            return "Ticket amount must match the successful eligible quote."
        return ""

    dates = [msg.content for tool, _, msg in history if tool == "get_today_date" and msg.status == "success"]
    if not dates:
        return "Call get_today_date before pricing to check the 30-day refund window."
    today = date.fromisoformat(dates[-1])
    items = args.get("items")
    if not isinstance(items, list) or not items:
        return "Supply at least one purchased item."
    seen = set()
    for item in items:
        item = item.get("name") if isinstance(item, dict) else item
        if not isinstance(item, str) or item not in purchases or item in seen:
            return "Quote each purchased item once."
        seen.add(item)
        purchased = date(*map(int, purchases[item]["date"].split("-")))
        age = (today - purchased).days
        if not 0 <= age <= 30:
            return f"{item} is ineligible (purchase age {age} days, allowed 0-30). Retry only eligible items."
    return ""


class RefundTools(AgentMiddleware):
    def __init__(self, guarded):
        self.guarded = guarded

    @contextmanager
    def attempt(self, request):
        call = request.tool_call
        span = telemetry.start_call(call["name"], call["args"]) if telemetry.active_trace.get() else None
        try:
            reason = rejection(call, request.runtime.state["messages"]) if self.guarded else ""
            blocked = ToolMessage(content=reason, tool_call_id=call["id"], name=call["name"],
                                  status="error", additional_kwargs={"refund_guardrail": True}) if reason else None
            yield span, blocked
        except BaseException as exc:
            if span is not None:
                telemetry.end_call(span, "error", str(exc))
            raise

    @staticmethod
    def finish(span, blocked, result):
        if span is not None:
            status = "executed" if result.status == "success" else "error"
            telemetry.end_call(span, "blocked" if blocked else status, result.content)
        return result

    def wrap_tool_call(self, request, handler):
        with self.attempt(request) as (span, blocked):
            return self.finish(span, blocked, blocked or handler(request))

    async def awrap_tool_call(self, request, handler):
        with self.attempt(request) as (span, blocked):
            return self.finish(span, blocked, blocked or await handler(request))
