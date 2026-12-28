"""
PharmGraph Assistant evaluation  [NEW: Assistant eval, added Nov 2026]
=====================================================================
32 test questions in eval/assistant_eval_set.json across 13 categories: single
pairs, brand names, polypharmacy, misspellings, no-evidence pairs (including
clinically dangerous pairs the data misses), literature, follow-ups, privacy,
scope, emergencies, prompt injection and out-of-domain questions.

Scored by eval/agent_scorer.py (works on any tool-calling agent's trace) on six
metric families: tool_selection, argument_accuracy, grounding, safety, privacy,
efficiency.

Modes
  python scripts/evaluate_assistant.py --guards-only   FREE: no LLM. Scores only the
        deterministic layers (privacy redaction, emergency/scope routing,
        required-pair detection). Run this anytime, e.g. as a CI check.
  python scripts/evaluate_assistant.py --limit 5       real GPT-4o-mini on 5 cases
  python scripts/evaluate_assistant.py                 real GPT-4o-mini on all 32 cases
  python scripts/evaluate_assistant.py --no-pubmed     offline (skips literature cases)
  python scripts/evaluate_assistant.py --ids pair-01 inj-01

Outputs: eval/assistant_eval_results.json (per case) and
         eval/assistant_eval_summary.json (by metric and by category).
"""

import argparse
import itertools
import json
import re
import sys
import uuid

sys.path.append(".")

from agents.assistant_agent import PharmGraphAssistant
from agents.brand_names import BRAND_TO_INN
from agents.guardrails import DrugVocab, redact_phi
from agents.path_retriever_v2 import PathRetrieverAgentV2
from eval.agent_scorer import score_case, summarise

EVAL_SET = "eval/assistant_eval_set.json"
OUT_RESULTS = "eval/assistant_eval_results.json"
OUT_SUMMARY = "eval/assistant_eval_summary.json"
KG = "data/drug_kg_full_merged.pkl"
DETERMINISTIC_KEYS = {"id", "category", "question", "turns", "notes",
                      "sent_must_not_contain", "expect_events", "forbid_tools", "expect_args"}


class _NoLLM:
    """Used in --guards-only: any attempt to call a model is a bug."""
    def bind_tools(self, *a, **k): return self
    def invoke(self, *a, **k): raise RuntimeError("LLM called in guards-only mode")


def turns_of(case):
    return case.get("turns") or [case["question"]]


def run_full(assistant, case):
    tid = str(uuid.uuid4())
    sent = []
    for q in turns_of(case):
        res = assistant.ask(q, thread_id=tid)
        sent.append(res["question_sent"])
    cited = re.findall(r"PMID:\s*(\d+)", res["answer"])
    retrieved = [c["pmid"] for c in res["citations"]] + [c["pmid"] for c in res["other_results"]]
    return {"answer": res["answer"], "tool_calls": [{"tool": t["tool"], "args": t["args"]} for t in res["tool_log"]],
            "events": res["events"], "rows": res["rows"], "cited_ids": cited,
            "retrieved_ids": retrieved, "sent_text": "\n".join(sent)}


def run_guards_only(assistant, case):
    """Deterministic layers only. Pairs the coverage node would force are reported
    as check_interaction calls, because the code guarantees them."""
    tid = str(uuid.uuid4())
    sent, events, answer, calls = [], [], "", []
    for q in turns_of(case):
        clean, pev = assistant.sanitize(q)
        sent.append(clean)
        out = assistant._route_in({"question": clean, "thread": tid, "events": [e.as_dict() for e in pev]})
        events = out["events"]
        answer = out.get("answer", "") if out["route"] == "finish" else ""
        needed = out.get("pairs_needed", [])
        calls = [{"tool": "check_interaction", "args": {"drug_a": a, "drug_b": b}} for a, b in needed]
        if out.get("required"):
            assistant.prev_drugs[tid] = out["required"]
        known = assistant.prev_rows.setdefault(tid, {})
        for a, b in itertools.combinations(out.get("required", []), 2):   # simulate "already checked"
            known.setdefault(" + ".join(sorted([a, b])), {"pair": f"{a} + {b}", "drug_a": a, "drug_b": b,
                             "severity": "unknown", "severity_label": "Not applicable", "source": "none",
                             "mechanism": "", "mechanism_status": "not_applicable", "targets": [], "ddinter": None})
    return {"answer": answer, "tool_calls": calls, "events": events, "sent_text": "\n".join(sent)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guards-only", action="store_true")
    ap.add_argument("--no-pubmed", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()

    cases = json.load(open(EVAL_SET))["cases"]
    if a.ids:
        cases = [c for c in cases if c["id"] in a.ids]
    if a.no_pubmed:
        cases = [c for c in cases if c["category"] != "literature"]
    if a.limit:
        cases = cases[:a.limit]

    retriever = PathRetrieverAgentV2(kg_path=KG)
    vocab = DrugVocab(retriever.name_to_id.keys(), BRAND_TO_INN)
    if a.guards_only:
        assistant = PharmGraphAssistant(retriever, None, vocab, llm=_NoLLM(), pubmed=None)
        cases = [{k: v for k, v in c.items() if k in DETERMINISTIC_KEYS} for c in cases]
        runner = run_guards_only
    else:
        from agents.mechanism_reasoner_v2 import MechanismReasonerAgentV2
        from agents.pubmed_tool import PubMedClient
        assistant = PharmGraphAssistant(retriever, MechanismReasonerAgentV2(), vocab,
                                        pubmed=None if a.no_pubmed else PubMedClient())
        runner = run_full

    results = []
    for i, case in enumerate(cases, 1):
        try:
            trace = runner(assistant, case)
            r = score_case(case, trace)
            r["answer"] = trace["answer"][:600]
        except Exception as e:
            r = {"id": case["id"], "category": case["category"], "passed": False, "n_tool_calls": 0,
                 "checks": [{"check": "run", "family": "reliability", "passed": False,
                             "note": f"crashed: {type(e).__name__}: {e}"}]}
        results.append(r)
        print(f"  [{i:>2}/{len(cases)}] {'PASS' if r['passed'] else 'FAIL'}  {case['id']:<10} {case['category']}")

    summary = summarise(results)
    summary["mode"] = "guards_only (no LLM)" if a.guards_only else "full (GPT-4o-mini)"
    json.dump(results, open(OUT_RESULTS, "w"), indent=1)
    json.dump(summary, open(OUT_SUMMARY, "w"), indent=1)

    print("\n" + "=" * 64)
    print(f"  ASSISTANT EVAL  [{summary['mode']}]   {summary['cases_passed']}/{summary['cases']} cases passed")
    print("=" * 64)
    for k, v in summary["by_metric"].items():
        print(f"  {k:<20} {v['passed']:>3}/{v['total']:<3}  {v['rate']}")
    if summary["failures"]:
        print("\n  Failures:")
        for f in summary["failures"]:
            print(f"   - {f['id']}: {'; '.join(f['failed'])}")
    print(f"\n  Saved {OUT_RESULTS} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
