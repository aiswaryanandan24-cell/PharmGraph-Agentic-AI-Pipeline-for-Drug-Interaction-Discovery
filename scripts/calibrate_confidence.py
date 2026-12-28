"""
Empirical calibration of PharmGraph's ChEMBL-evidence confidence tiers
=====================================================================
Question: when the app gives a ChEMBL-only pair a confidence of 60 / 65 / 70
(1 / 2 / >=3 shared targets), how often is there really an interaction?

Setup (same fair setup as evaluate_ddinter.py):
  * graph       : data/drug_kg.pkl  (ChEMBL only, DDInter NOT inside)
  * test pairs  : evaluation_results_ddinter.csv  (500 DDInter positives, 500 negatives)
  * ground truth: DDInter 2.0 (held out)
  * shared target = both drugs active < 10,000 nM (same rule as path_retriever_v2)

For each tier we report:
  * observed precision on the balanced test set, with a 95% Wilson interval
  * precision adjusted to the real-world base rate (share of DDInter drug pairs
    that interact), because a 50/50 test set inflates precision
  * the current hand-set score, for comparison

Tiers that contain a DDInter record (90/85/82/75) are NOT calibrated here:
in the app their interaction comes from DDInter itself, so DDInter cannot
also be the judge. Their reliability is DDInter's own curation quality.

Run from the project root:
    python scripts/calibrate_confidence.py
Outputs: data_analysis/confidence_calibration.json
         data_analysis/confidence_calibration.png
"""

import json
import math
import os
import pickle
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

KG_PATH = "data/drug_kg.pkl"
PAIRS_CSV = "results/evaluation_results_ddinter.csv"
VOCAB_JSON = "data/ddinter_kg_vocab.json"
ALLPAIRS_JSON = "data/ddinter_all_pairs_any_level.json"
OUT_DIR = "data_analysis"
ACTIVE_CUTOFF_NM = 10000.0
CURRENT_SCORE = {"1 shared target": 60, "2 shared targets": 65, "3+ shared targets": 70}
ALIASES = {"ACETYLSALICYLIC ACID": "ASPIRIN", "ACETAMINOPHEN": "PARACETAMOL",
           "PARACETAMOL": "ACETAMINOPHEN", "EPINEPHRINE": "ADRENALINE",
           "NOREPINEPHRINE": "NORADRENALINE", "ALBUTEROL": "SALBUTAMOL",
           "MEPERIDINE": "PETHIDINE", "FUROSEMIDE": "FRUSEMIDE"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def adjust_to_prevalence(p_bal, prior):
    """Precision measured on a 50/50 set -> precision at real base rate `prior`.
    On a balanced set, p/(1-p) is the likelihood ratio TPR/FPR."""
    if p_bal >= 1.0:
        return 1.0
    lr = p_bal / (1 - p_bal)
    odds = lr * prior / (1 - prior)
    return odds / (1 + odds)


def main():
    with open(KG_PATH, "rb") as f:
        G = pickle.load(f)
    name_to_id = {d["name"].upper(): n for n, d in G.nodes(data=True)
                  if d.get("node_type") == "drug" and d.get("name")}

    def resolve(name):
        k = name.strip().upper()
        return name_to_id.get(k) or name_to_id.get(ALIASES.get(k, ""))

    def active(drug):
        out = set()
        for _, t, e in G.out_edges(drug, data=True):
            if G.nodes[t].get("node_type") != "target":
                continue
            try:
                v = float(e.get("activity_value"))
            except (TypeError, ValueError):
                continue
            if v < ACTIVE_CUTOFF_NM:
                out.add(t)
        return out

    df = pd.read_csv(PAIRS_CSV)
    rows, unresolved = [], 0
    for r in df.itertuples():
        a, b = resolve(r.drug_a), resolve(r.drug_b)
        if not a or not b:
            unresolved += 1
            continue
        n_shared = len(active(a) & active(b))
        rows.append({"positive": r.ground_truth == "positive", "n_shared": n_shared,
                     "n_shared_old": r.shared_count})
    d = pd.DataFrame(rows)

    def tier(n):
        return None if n == 0 else "1 shared target" if n == 1 else \
               "2 shared targets" if n == 2 else "3+ shared targets"
    d["tier"] = d.n_shared.map(tier)

    # Real-world base rate: share of all DDInter-vocabulary drug pairs that DDInter lists
    vocab = json.load(open(VOCAB_JSON))
    all_pairs = json.load(open(ALLPAIRS_JSON))
    prior = len(all_pairs) / math.comb(len(vocab), 2)

    result = {"setup": {"graph": KG_PATH, "test_pairs": len(d), "unresolved_pairs": unresolved,
                        "positives": int(d.positive.sum()), "negatives": int((~d.positive).sum()),
                        "active_cutoff_nM": ACTIVE_CUTOFF_NM,
                        "real_world_base_rate": round(prior, 4)},
              "tiers": {}}
    for t in ["1 shared target", "2 shared targets", "3+ shared targets"]:
        sub = d[d.tier == t]
        k, n = int(sub.positive.sum()), len(sub)
        p, lo, hi = wilson(k, n)
        result["tiers"][t] = {
            "pairs": n, "confirmed_by_ddinter": k,
            "precision_balanced": round(p, 3), "ci95": [round(lo, 3), round(hi, 3)],
            "precision_at_real_base_rate": round(adjust_to_prevalence(p, prior), 3) if n else None,
            "current_score": CURRENT_SCORE[t],
            "suggested_score": round(100 * p) if n else None,
        }
    zero = d[d.tier.isna()]
    result["no_shared_targets"] = {"pairs": len(zero), "confirmed_by_ddinter": int(zero.positive.sum()),
                                   "share_positive": round(zero.positive.mean(), 3)}
    any_shared = d[d.tier.notna()]
    p, lo, hi = wilson(int(any_shared.positive.sum()), len(any_shared))
    result["any_shared_target"] = {"pairs": len(any_shared), "precision_balanced": round(p, 3),
                                   "ci95": [round(lo, 3), round(hi, 3)],
                                   "recall": round(any_shared.positive.sum() / d.positive.sum(), 3)}
    old_pos = d[d.n_shared_old > 0]
    result["before_cutoff_for_comparison"] = {
        "pairs_with_any_shared": len(old_pos),
        "precision_balanced": round(old_pos.positive.mean(), 3),
        "recall": round(old_pos.positive.sum() / d.positive.sum(), 3)}

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "confidence_calibration.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    # Reliability chart: current score vs observed precision per tier
    tiers = [t for t in result["tiers"] if result["tiers"][t]["pairs"]]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([50, 100], [50, 100], ls="--", color="#94a3b8", label="Perfect calibration")
    for t in tiers:
        r = result["tiers"][t]
        x = r["current_score"]
        y, lo, hi = 100 * r["precision_balanced"], 100 * r["ci95"][0], 100 * r["ci95"][1]
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=10, capsize=6,
                    color="#2563eb")
        ax.scatter(x, 100 * r["precision_at_real_base_rate"], marker="s", s=70,
                   color="#dc2626", zorder=3)
        ax.annotate(f"{t}\n(n={r['pairs']})", (x, y), textcoords="offset points",
                    xytext=(10, -4), fontsize=9)
    ax.scatter([], [], marker="o", color="#2563eb", label="Observed precision, 50/50 test set (95% CI)")
    ax.scatter([], [], marker="s", color="#dc2626",
               label=f"Adjusted to real base rate ({100 * prior:.0f}% of pairs interact)")
    ax.set_xlim(50, 100); ax.set_ylim(0, 105)
    ax.set_xlabel("Confidence score the app gives (current hand-set tier)")
    ax.set_ylabel("How often DDInter confirms an interaction (%)")
    ax.set_title("Calibration of ChEMBL-only confidence tiers\n"
                 "ChEMBL-only graph, DDInter held out as ground truth", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confidence_calibration.png"), dpi=160)
    print("Saved data_analysis/confidence_calibration.{json,png}")


if __name__ == "__main__":
    main()
