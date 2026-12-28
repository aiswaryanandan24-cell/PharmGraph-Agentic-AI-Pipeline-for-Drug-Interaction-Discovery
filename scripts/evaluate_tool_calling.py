"""
PharmGraph - Tool-Calling Evaluation  [NEW: tool calling, added Nov 2026]
=========================================================================
Does giving the reasoner tools (agents/kg_tools.py) help, and does the agent
choose the right tools on its own?

Same 1,000 DDInter 2.0 pairs as evaluate_ddinter.py (read from
evaluation_results_ddinter.csv, so the set is identical), and the same
ChEMBL-only graph (data/drug_kg.pkl). DDInter supplies labels only, never
evidence, so there is no leakage.

Three methods
  A. Rule only            : positive if the drugs share >= 1 exact ChEMBL target
  B. Tool ceiling (no LLM): A, plus positive if find_related_targets finds a link.
                            The best any agent could do with these tools.
  C. Rule + v3 agent      : A, plus the v3 agent on every pair with 0 shared
                            targets. The LLM decides which tools to call; the pair
                            counts as positive only if the TOOL RESULTS link both
                            drugs (decided by code, not by the model).

Also reported
  * tool-selection recall : of the pairs where B found a link, how often the
                            agent chose the right tool and found it too
  * blocked claims        : times the model said "linked" but the tools showed
                            no link (the precision guard stopped these)
  * tool usage            : how often and which tools the agent called

Cost: only pairs with 0 shared targets call the LLM (about 870 pairs, 2-3
GPT-4o-mini calls each). Use --limit to try a small run first.

Run from the project root:
    python scripts/evaluate_tool_calling.py --limit 50     # quick check
    python scripts/evaluate_tool_calling.py                # full run
"""

import argparse
import collections
import csv
import json
import os
import random
import sys
import time

sys.path.append(".")

from agents.kg_tools import KGToolbox
from agents.mechanism_reasoner_v3 import MechanismReasonerAgentV3
from agents.path_retriever_v2 import PathRetrieverAgentV2

PAIRS_CSV = "results/evaluation_results_ddinter.csv"
KG_PATH = "data/drug_kg.pkl"          # ChEMBL only - no DDInter edges
OUT_CSV = "results/evaluation_results_tool_calling.csv"
OUT_JSON = "results/evaluation_summary_tool_calling.json"


def metrics(rows, key):
    tp = sum(1 for r in rows if r["ground_truth"] == "positive" and r[key])
    fp = sum(1 for r in rows if r["ground_truth"] == "negative" and r[key])
    tn = sum(1 for r in rows if r["ground_truth"] == "negative" and not r[key])
    fn = sum(1 for r in rows if r["ground_truth"] == "positive" and not r[key])
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": round(p, 3),
            "recall": round(rc, 3), "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(rows), 3) if rows else 0.0, "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only evaluate this many pairs (random, seed 42), for a cheap test run")
    args = ap.parse_args()

    if not os.path.exists(PAIRS_CSV):
        sys.exit(f"{PAIRS_CSV} not found - run evaluate_ddinter.py first.")
    with open(PAIRS_CSV, newline="") as f:
        pairs = [{"drug_a": r["drug_a"], "drug_b": r["drug_b"],
                  "ground_truth": r["ground_truth"], "ddinter_level": r["ddinter_level"]}
                 for r in csv.DictReader(f)]
    if args.limit:
        random.seed(42)
        pairs = random.sample(pairs, min(args.limit, len(pairs)))

    retriever = PathRetrieverAgentV2(kg_path=KG_PATH)
    toolbox = KGToolbox(retriever.G)
    agent = MechanismReasonerAgentV3(G=retriever.G)

    rows, tool_counter = [], collections.Counter()
    print(f"\nEvaluating {len(pairs)} pairs ...\n")
    for i, p in enumerate(pairs, 1):
        a, b = p["drug_a"].upper(), p["drug_b"].upper()
        ev = retriever.get_evidence(a, b)
        if "error" in ev:
            shared_n, ceiling, agent_pos = -1, False, False
            n_calls, tools_used, claimed, link = 0, "", None, "unresolved_drug"
        else:
            shared_n = len(ev["shared_targets"])
            ceiling = shared_n > 0 or bool(toolbox.find_related_targets(a, b)["pairs"])
            if shared_n > 0:
                agent_pos, n_calls, tools_used, claimed, link = True, 0, "", None, "shared_targets"
            else:
                try:
                    chain = agent.reason(ev)
                    link = chain.evidence_link
                    agent_pos = link in ("shared_targets", "related_targets")
                    n_calls = len(chain.tool_calls)
                    tools_used = "|".join(c.tool for c in chain.tool_calls)
                    tool_counter.update(c.tool for c in chain.tool_calls)
                    claimed = chain.model_claimed_link
                except Exception as e:  # keep going; count as negative, log it
                    print(f"   exception on {a}/{b}: {e}")
                    agent_pos, n_calls, tools_used, claimed, link = False, 0, "", None, "error"
                time.sleep(0.2)
        rows.append({**p, "shared_count": shared_n, "rule_pos": shared_n > 0,
                     "ceiling_pos": ceiling, "agent_pos": agent_pos, "evidence_link": link,
                     "model_claimed_link": claimed, "n_tool_calls": n_calls, "tools_used": tools_used})
        if i % 50 == 0 or i == len(pairs):
            print(f"  {i}/{len(pairs)} done")

    m_rule, m_ceiling, m_agent = (metrics(rows, k) for k in ("rule_pos", "ceiling_pos", "agent_pos"))
    zero = [r for r in rows if r["shared_count"] == 0]
    ceiling_hits = [r for r in zero if r["ceiling_pos"]]
    agent_found = [r for r in ceiling_hits if r["agent_pos"]]
    blocked = [r for r in zero if r["model_claimed_link"] == "yes" and not r["agent_pos"]]
    used_any = [r for r in zero if r["n_tool_calls"] > 0]

    summary = {
        "source": "DDInter 2.0 labels, ChEMBL-only graph (no leakage)",
        "n_pairs": len(rows),
        "A_rule_only": m_rule,
        "B_tool_ceiling_no_llm": m_ceiling,
        "C_rule_plus_v3_agent": m_agent,
        "agent_behaviour": {
            "pairs_sent_to_agent (0 shared targets)": len(zero),
            "pairs_where_agent_called_any_tool": len(used_any),
            "avg_tool_calls_per_pair": round(sum(r["n_tool_calls"] for r in zero) / len(zero), 2) if zero else 0,
            "tool_call_counts": dict(tool_counter),
            "tool_selection_recall": (round(len(agent_found) / len(ceiling_hits), 3)
                                      if ceiling_hits else None),
            "links_available_to_find": len(ceiling_hits),
            "links_agent_found": len(agent_found),
            "model_claims_blocked_by_precision_guard": len(blocked),
        },
    }

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("  TOOL-CALLING EVALUATION  [NEW: tool calling]")
    print("=" * 70)
    for name, m in (("A. Rule only", m_rule), ("B. Tool ceiling (no LLM)", m_ceiling),
                    ("C. Rule + v3 agent", m_agent)):
        print(f"  {name:<26} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
              f"TP/FP/TN/FN={m['tp']}/{m['fp']}/{m['tn']}/{m['fn']}")
    print()
    for k, v in summary["agent_behaviour"].items():
        print(f"  {k:<45} {v}")
    print(f"\nSaved {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
