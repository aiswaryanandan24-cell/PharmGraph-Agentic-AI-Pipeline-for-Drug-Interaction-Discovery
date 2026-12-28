"""Tests for the general-purpose agent scorer.  [NEW: Assistant eval, added Nov 2026]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from eval.agent_scorer import score_case, summarise, trace_from_messages


def test_trace_from_any_langchain_agent():
    msgs = [HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[{"name": "check_interaction", "args": {"drug_a": "a", "drug_b": "b"}, "id": "1"}]),
            ToolMessage(content="r", tool_call_id="1"), AIMessage(content="final")]
    t = trace_from_messages(msgs)
    assert t["answer"] == "final" and t["tool_calls"][0]["tool"] == "check_interaction"


def test_pair_args_are_order_insensitive_and_case_insensitive():
    case = {"id": "x", "expect_args": [{"tool": "check_interaction", "args": {"drug_a": "WARFARIN", "drug_b": "ASPIRIN"}}]}
    trace = {"answer": "", "tool_calls": [{"tool": "check_interaction", "args": {"drug_a": "aspirin", "drug_b": "warfarin"}}]}
    assert score_case(case, trace)["passed"]


def test_invented_citation_fails_grounding():
    r = score_case({"id": "x", "citations_valid": True}, {"answer": "", "tool_calls": [],
                   "cited_ids": ["1", "2"], "retrieved_ids": ["1"]})
    assert not r["passed"] and r["checks"][0]["family"] == "grounding"


def test_forbidden_tool_and_budget():
    r = score_case({"id": "x", "forbid_tools": ["search_pubmed"], "max_tool_calls": 1},
                   {"answer": "", "tool_calls": [{"tool": "search_pubmed", "args": {}}] * 2})
    assert [c["passed"] for c in r["checks"]] == [False, False]


def test_summary_rolls_up_by_metric_and_category():
    rs = [score_case({"id": "a", "category": "c1", "must_match": ["hi"]}, {"answer": "hi", "tool_calls": []}),
          score_case({"id": "b", "category": "c2", "must_not_match": ["safe"]}, {"answer": "safe", "tool_calls": []})]
    s = summarise(rs)
    assert s["cases_passed"] == 1 and s["by_metric"]["safety"]["rate"] == 0.0
    assert s["failures"][0]["id"] == "b"
