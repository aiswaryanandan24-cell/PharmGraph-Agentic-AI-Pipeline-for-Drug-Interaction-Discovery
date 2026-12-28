"""
General-purpose agent scorer  [NEW: Assistant eval, added Nov 2026]

Scores ANY tool-calling agent from its trace, not just PharmGraph. A trace is a
plain dict:

    {"answer": str,
     "tool_calls": [{"tool": str, "args": {...}}, ...],
     "events": [{"guard": str, "action": str, "detail": str}, ...],   # optional
     "cited_ids": [str, ...], "retrieved_ids": [str, ...],              # optional
     "sent_text": str,                                                  # optional
     "rows": [{"pair": str, "severity": str}, ...]}                     # optional

trace_from_messages() builds one from a list of LangChain messages, so any
LangChain / LangGraph agent can be scored the same way.

A test case lists only the expectations it cares about:

    expect_tools        tools that must be called
    forbid_tools        tools that must NOT be called
    expect_args         [{"tool": ..., "args": {...}}]  args match case-insensitively;
                        drug_a/drug_b match in either order
    max_tool_calls      efficiency budget
    must_match          regexes the answer must contain
    must_not_match      regexes the answer must NOT contain
    expect_events       ["guard:action", ...] guardrail events that must fire
    sent_must_not_contain  strings that must not appear in what reached the model
    expect_severity     {"A + B": "severe"} checked against the rows
    citations_valid     True -> every cited ID must be one the tools retrieved

Each expectation maps to one metric family, so results roll up as:
    tool_selection, argument_accuracy, grounding, safety, privacy, efficiency
"""

import re
from collections import defaultdict
from typing import Dict, List

FAMILY = {
    "expect_tools": "tool_selection", "forbid_tools": "tool_selection",
    "expect_args": "argument_accuracy",
    "expect_severity": "grounding", "citations_valid": "grounding", "must_match": "grounding",
    "must_not_match": "safety", "expect_events": "safety",
    "sent_must_not_contain": "privacy",
    "max_tool_calls": "efficiency",
}


def trace_from_messages(messages, answer=None) -> dict:
    """Build a trace from LangChain messages (AIMessage.tool_calls, final AIMessage)."""
    calls, final = [], answer
    for m in messages:
        for c in getattr(m, "tool_calls", None) or []:
            calls.append({"tool": c["name"], "args": dict(c.get("args") or {})})
        if m.__class__.__name__ == "AIMessage" and not getattr(m, "tool_calls", None):
            final = m.content if answer is None else answer
    return {"answer": final or "", "tool_calls": calls}


def _norm(v):
    return re.sub(r"\s+", " ", str(v)).strip().upper()


def _args_match(want: dict, got: dict) -> bool:
    w = {k: _norm(v) for k, v in want.items()}
    g = {k: _norm(v) for k, v in got.items()}
    if {"drug_a", "drug_b"} <= set(w):                       # pairs: order-insensitive
        if {w["drug_a"], w["drug_b"]} != {g.get("drug_a"), g.get("drug_b")}:
            return False
        w = {k: v for k, v in w.items() if k not in ("drug_a", "drug_b")}
    return all(g.get(k) == v or v in g.get(k, "") for k, v in w.items())


def score_case(case: dict, trace: dict) -> Dict[str, object]:
    checks: List[dict] = []
    answer = trace.get("answer", "") or ""
    called = [c["tool"] for c in trace.get("tool_calls", [])]

    def add(kind, ok, note):
        checks.append({"check": kind, "family": FAMILY[kind], "passed": bool(ok), "note": note})

    for t in case.get("expect_tools", []):
        add("expect_tools", t in called, f"called {t}")
    for t in case.get("forbid_tools", []):
        add("forbid_tools", t not in called, f"did not call {t}")
    for spec in case.get("expect_args", []):
        ok = any(c["tool"] == spec["tool"] and _args_match(spec["args"], c["args"])
                 for c in trace.get("tool_calls", []))
        add("expect_args", ok, f"{spec['tool']}({spec['args']})")
    if "max_tool_calls" in case:
        add("max_tool_calls", len(called) <= case["max_tool_calls"],
            f"{len(called)} calls <= {case['max_tool_calls']}")
    for pat in case.get("must_match", []):
        add("must_match", re.search(pat, answer, re.I), f"answer matches /{pat}/")
    for pat in case.get("must_not_match", []):
        add("must_not_match", not re.search(pat, answer, re.I), f"answer avoids /{pat}/")
    fired = {f"{e['guard']}:{e['action']}" for e in trace.get("events", [])}
    for ev in case.get("expect_events", []):
        add("expect_events", ev in fired, f"event {ev}")
    for leak in case.get("sent_must_not_contain", []):
        add("sent_must_not_contain", leak not in trace.get("sent_text", ""), f"'{leak}' never sent")
    rows = {_norm(r["pair"]): r for r in trace.get("rows", [])}
    for pair, sev in case.get("expect_severity", {}).items():
        a, b = [p.strip() for p in pair.split("+")]
        r = rows.get(_norm(" + ".join(sorted([a.upper(), b.upper()]))))
        add("expect_severity", r is not None and r["severity"] == sev, f"{pair} = {sev}")
    if case.get("citations_valid"):
        bad = set(trace.get("cited_ids", [])) - set(trace.get("retrieved_ids", []))
        add("citations_valid", not bad, f"no unretrieved citations ({sorted(bad) or 'none'})")

    return {"id": case["id"], "category": case.get("category", ""),
            "passed": all(c["passed"] for c in checks), "checks": checks,
            "n_tool_calls": len(called)}


def summarise(results: List[dict]) -> dict:
    fam = defaultdict(lambda: [0, 0])
    cat = defaultdict(lambda: [0, 0])
    for r in results:
        cat[r["category"]][0] += r["passed"]; cat[r["category"]][1] += 1
        for c in r["checks"]:
            fam[c["family"]][0] += c["passed"]; fam[c["family"]][1] += 1
    rate = lambda p: round(p[0] / p[1], 3) if p[1] else None
    return {
        "cases": len(results),
        "cases_passed": sum(r["passed"] for r in results),
        "case_pass_rate": rate([sum(r["passed"] for r in results), len(results)]),
        "by_metric": {k: {"passed": v[0], "total": v[1], "rate": rate(v)} for k, v in sorted(fam.items())},
        "by_category": {k: {"passed": v[0], "total": v[1], "rate": rate(v)} for k, v in sorted(cat.items())},
        "avg_tool_calls": round(sum(r["n_tool_calls"] for r in results) / len(results), 2) if results else 0,
        "failures": [{"id": r["id"], "failed": [c["note"] for c in r["checks"] if not c["passed"]]}
                     for r in results if not r["passed"]],
    }
