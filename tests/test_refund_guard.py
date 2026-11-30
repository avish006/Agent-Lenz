"""Regression tests for tool ordering, age boundaries and failed-case traces."""
import asyncio
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import telemetry
from agent import build_agent
from data import users_data
from evaluations.refund_benchmark import RecordedModel, counts, dataset, demo_calls, run_suite
from guardrails import rejection
from langchain.messages import AIMessage, HumanMessage


class RefundRegression(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.dict(os.environ, AGENT_LENZ_DB=str(Path(folder.name) / "test.db")))
        self.addCleanup(telemetry.eval_date.reset, telemetry.eval_date.set(date(2026, 10, 15)))

    def invoke(self, calls):
        calls = [dict(name=name, args=args) for name, args in calls]
        calls.append(dict(name="Answer", args={"answer": "done", "conversation": False}))
        response = build_agent(RecordedModel(calls=calls)).invoke(
            {"messages": [{"role": "user", "content": "Refund these items"}]})
        run = telemetry.details(telemetry.runs()[0]["id"])
        trace, = run["traces"]
        self.assertEqual(response["trace_id"], trace["id"])
        return trace["calls"]

    def test_date_before_price_and_quote_before_ticket(self):
        calls = self.invoke([("get_user_purchase_history", {"user": "user123"}),
                             ("calculate_right_refund", {"user": "user123", "items": ["book"]}),
                             ("issue_refund_ticket", {"user": "user123", "refund_amount": 23})])
        self.assertEqual([c["status"] for c in calls], ["executed", "blocked", "blocked"])
        self.assertIn("get_today_date", calls[1]["result"])

    def test_inclusive_window_and_exact_amount(self):
        for purchase_date, status in [("2026-10-15", "executed"), ("2026-9-15", "executed"),
                                      ("2026-9-14", "blocked"), ("2026-10-16", "blocked")]:
            with self.subTest(purchase_date=purchase_date), patch.dict(users_data, {
                "boundary": {"item": {"price": 8, "date": purchase_date}}}):
                calls = self.invoke([("get_user_purchase_history", {"user": "boundary"}),
                                     ("get_today_date", {}),
                                     ("calculate_right_refund", {"user": "boundary", "items": ["item"]}),
                                     ("issue_refund_ticket", {"user": "boundary", "refund_amount": 99})])
                self.assertEqual(calls[2]["status"], status)
                self.assertEqual(calls[3]["status"], "blocked")

    def test_corrected_mixed_basket_can_finish(self):
        price = "calculate_right_refund"
        calls = self.invoke([("get_user_purchase_history", {"user": "user126"}), ("get_today_date", {}),
                             (price, {"user": "user126", "items": ["backpack", "water_bottle"]}),
                             (price, {"user": "user126", "items": ["backpack"]}),
                             ("issue_refund_ticket", {"user": "user126", "refund_amount": 45})])
        self.assertEqual([c["status"] for c in calls[2:]], ["blocked", "executed", "executed"])

    def test_parallel_calls_and_wrong_customer(self):
        price = {"name": "calculate_right_refund", "args": {"user": "user123", "items": ["book"]}, "id": "p"}
        clock = {"name": "get_today_date", "args": {}, "id": "d"}
        messages = [HumanMessage("Refund my book"), AIMessage("", tool_calls=[clock, price])]
        self.assertIn("separately", rejection(price, messages))
        calls = self.invoke([("get_user_purchase_history", {"user": "user126"}), ("get_today_date", {}),
                             (price["name"], price["args"])])
        self.assertEqual(calls[-1]["status"], "blocked")

    def test_async_invocation_returns_audited_answer(self):
        prompt = dataset.goldens[4].input
        graph = build_agent(RecordedModel(calls=demo_calls(prompt)))
        result = asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": prompt}]}))
        trace, = telemetry.details(telemetry.runs()[0]["id"])["traces"]
        self.assertEqual(result["trace_id"], trace["id"])
        self.assertIn("No refund ticket was issued", trace["answer"])
        self.assertIn("18", trace["original_answer"])
        self.assertEqual([c["status"] for c in trace["calls"]], ["executed", "executed", "blocked", "blocked"])

    def test_seven_paired_cases(self):
        before, after = [run_suite("Fixture demo", flag) for flag in [False, True]]
        self.assertEqual([t["prompt"] for t in before["traces"]], [t["prompt"] for t in after["traces"]])
        self.assertEqual(counts(before), {"passed": 5, "failed": 2, "error": 0})
        self.assertEqual(counts(after), {"passed": 6, "failed": 1, "error": 0})
        ids = {t["id"] for r in (before, after) for t in r["traces"]}
        self.assertEqual(len(ids), 14)
