"""
PharmGraph Cross-Validated Evaluation
======================================
Design
------
  Group A: ChEMBL shared_count >= 1  → pipeline SHOULD predict interaction
           Ground truth = DDInter label (did DDInter also confirm it?)
           If DDInter says YES → True Positive
           If DDInter says NO  → False Positive

  Group B: ChEMBL shared_count == 0  → pipeline SHOULD predict no interaction
           Ground truth = DDInter label (does DDInter say there IS one?)
           If DDInter says NO  → True Negative
           If DDInter says YES → KG Gap (False Negative — missed by ChEMBL entirely)

ChEMBL is ONLY used to split into two groups.
DDInter is ONLY used as independent ground truth AFTER sampling.

This measures two things:
  1. How often ChEMBL shared targets align with clinically confirmed interactions.
  2. How many real clinical interactions ChEMBL misses entirely (the KG gap).

Run:
    python scripts/evaluate_crossvalidated.py
    python scripts/evaluate_crossvalidated.py --seed 0 --n 100
    python scripts/evaluate_crossvalidated.py --show-gaps
"""

import argparse
import csv
import json
import os
import random
from collections import Counter

RESULTS_CSV = "results/evaluation_results_ddinter.csv"
OUT_JSON    = "results/evaluation_crossvalidated.json"

POSITIVE_SEVERITIES  = {"moderate", "severe", "major"}
UNCERTAIN_SEVERITIES = {"mild", "uncertain"}
NEGATIVE_SEVERITIES  = {"none", "minor"}


def load_results(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found.\nRun evaluate_ddinter.py first."
        )
    rows = list(csv.DictReader(open(path, newline="")))
    for r in rows:
        try:
            r["_shared"] = int(r["shared_count"])
        except (ValueError, KeyError):
            r["_shared"] = -1
    return rows


def sample_eval_set(rows, n: int, seed: int):
    """
    Group A: ChEMBL shared_count >= 1  (sample freely — no DDInter filter)
    Group B: ChEMBL shared_count == 0  (sample freely — no DDInter filter)
    """
    rng = random.Random(seed)

    pool_A = [r for r in rows if r["_shared"] >= 1]
    pool_B = [r for r in rows if r["_shared"] == 0]

    n_A = min(n, len(pool_A))
    n_B = min(n, len(pool_B))
    n_actual = min(n_A, n_B)

    if n_actual < n:
        print(f"  Warning: requested {n} per group but only {n_actual} available "
              f"(pool_A={len(pool_A)}, pool_B={len(pool_B)}). Using {n_actual}.")

    sample_A = rng.sample(pool_A, n_actual)
    sample_B = rng.sample(pool_B, n_actual)

    combined = sample_A + sample_B
    rng.shuffle(combined)
    return sample_A, sample_B, combined, n_actual


def compute_metrics(sample_A, sample_B):
    """
    Group A (ChEMBL has target):
      DDInter positive → TP  (ChEMBL signal aligns with clinical record)
      DDInter negative → FP  (ChEMBL signal is a false alarm)
      DDInter missing  → abstain

    Group B (ChEMBL has NO target):
      DDInter negative → TN  (no ChEMBL signal, no clinical interaction — correct)
      DDInter positive → KG Gap / FN  (real interaction ChEMBL completely missed)
    """
    tp = fp = tn = fn_gap = abstain_A = abstain_B = 0
    kg_gaps = []        # Group B pairs where DDInter says YES
    false_alarms = []   # Group A pairs where DDInter says NO

    for r in sample_A:
        gt = r["ground_truth"]
        if gt == "positive":
            tp += 1
        elif gt == "negative":
            fp += 1
            false_alarms.append(r)
        else:
            abstain_A += 1

    for r in sample_B:
        gt = r["ground_truth"]
        if gt == "negative":
            tn += 1
        elif gt == "positive":
            fn_gap += 1
            kg_gaps.append(r)
        else:
            abstain_B += 1

    total_A = tp + fp + abstain_A
    total_B = tn + fn_gap + abstain_B

    chembl_precision = tp / (tp + fp) if (tp + fp) > 0 else None
    kg_coverage      = tn / (tn + fn_gap) if (tn + fn_gap) > 0 else None
    kg_gap_rate      = fn_gap / (tn + fn_gap) if (tn + fn_gap) > 0 else None

    return {
        "group_A_total": total_A,
        "group_B_total": total_B,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "kg_gaps": fn_gap,
        "abstain_A": abstain_A,
        "abstain_B": abstain_B,
        "chembl_precision": round(chembl_precision, 4) if chembl_precision is not None else None,
        "kg_coverage": round(kg_coverage, 4) if kg_coverage is not None else None,
        "kg_gap_rate": round(kg_gap_rate, 4) if kg_gap_rate is not None else None,
        "kg_gap_examples": kg_gaps,
        "false_alarm_examples": false_alarms,
    }


def print_report(m, sample_A, sample_B, show_gaps=False):
    sep = "=" * 60
    print(f"\n{sep}")
    print("CROSS-VALIDATED EVALUATION  (ChEMBL vs DDInter)")
    print(sep)
    print(f"\n  Group A  (ChEMBL has shared target):  {m['group_A_total']} pairs")
    print(f"    DDInter confirms interaction  → TP : {m['tp']}")
    print(f"    DDInter says no interaction   → FP : {m['fp']}  (false alarms)")
    print(f"    DDInter record missing        →      {m['abstain_A']}")
    if m["chembl_precision"] is not None:
        print(f"\n  ChEMBL signal precision        : {m['chembl_precision']:.3f}")
        print(f"  (when ChEMBL sees a shared target, DDInter agrees {m['chembl_precision']*100:.1f}% of the time)")

    print(f"\n  Group B  (ChEMBL has NO shared target): {m['group_B_total']} pairs")
    print(f"    DDInter also no interaction   → TN : {m['tn']}")
    print(f"    DDInter says YES interaction  → KG gap: {m['kg_gaps']}  ← ChEMBL missed these entirely")
    print(f"    DDInter record missing        →      {m['abstain_B']}")
    if m["kg_gap_rate"] is not None:
        print(f"\n  KG gap rate                    : {m['kg_gap_rate']:.3f}")
        print(f"  (real clinical interactions invisible to ChEMBL-based KG: {m['kg_gaps']}/{m['tn']+m['kg_gaps']})")

    # DDInter severity breakdown for KG gaps
    if m["kg_gaps"] > 0:
        levels = Counter(r.get("ddinter_level", "?") for r in m["kg_gap_examples"])
        print(f"\n  KG gap severity breakdown (DDInter levels):")
        for lvl, cnt in sorted(levels.items(), key=lambda x: -x[1]):
            print(f"    {lvl:<12}: {cnt}")

    if show_gaps and m["kg_gap_examples"]:
        print(f"\n  KG gap examples (real interactions ChEMBL missed):")
        for r in m["kg_gap_examples"][:20]:
            print(f"    {r['drug_a']:20} + {r['drug_b']:20}  DDInter={r.get('ddinter_level','?')}")

    print(f"\n{sep}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default=RESULTS_CSV)
    ap.add_argument("--output", default=OUT_JSON)
    ap.add_argument("--seed",   type=int, default=42)
    ap.add_argument("--n",      type=int, default=100)
    ap.add_argument("--show-gaps", action="store_true",
                    help="Print all KG-gap examples")
    args = ap.parse_args()

    print(f"Loading {args.input} ...")
    rows = load_results(args.input)
    print(f"  {len(rows)} pairs loaded.")

    print(f"\nSampling eval set  (seed={args.seed}, n={args.n} per group) ...")
    sample_A, sample_B, combined, n_actual = sample_eval_set(rows, args.n, args.seed)
    print(f"  {n_actual} Group A  +  {n_actual} Group B  =  {2*n_actual} total")

    m = compute_metrics(sample_A, sample_B)
    print_report(m, sample_A, sample_B, show_gaps=args.show_gaps)

    # serialise — remove non-serialisable row dicts from JSON
    out = {k: v for k, v in m.items()
           if k not in ("kg_gap_examples", "false_alarm_examples")}
    out["kg_gap_drug_pairs"] = [
        {"drug_a": r["drug_a"], "drug_b": r["drug_b"],
         "ddinter_level": r.get("ddinter_level", "")}
        for r in m["kg_gap_examples"]
    ]
    out["false_alarm_drug_pairs"] = [
        {"drug_a": r["drug_a"], "drug_b": r["drug_b"],
         "ddinter_level": r.get("ddinter_level", "")}
        for r in m["false_alarm_examples"]
    ]
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Summary saved to {args.output}")


if __name__ == "__main__":
    main()
