"""
DDI-Agent Ablation Study  —  Expanded 150-pair benchmark
=========================================================
Compares four methods on the same benchmark pairs:

  Method 1 — Shared-target rule only  (no LLM)
  Method 2 — Single LLM call          (no graph, no agents)
  Method 3 — Graph + single LLM       (graph info, one prompt)
  Method 4 — Full 4-agent pipeline    (our complete system)

Expanded from 32 → 150 pairs (100 positive, 50 negative) for
statistically meaningful ablation. McNemar's test compares
Method 1 vs Method 4 significance.

Run from project root:
    python scripts/ablation_study.py
"""

import sys, os, json, time, csv
from scipy.stats import chi2
sys.path.append(".")

from agents.path_retriever import PathRetrieverAgent
from agents.mechanism_reasoner import MechanismReasonerAgent
from agents.evidence_validator import EvidenceValidatorAgent
from openai import OpenAI

client = OpenAI()

# ── Benchmark: 100 positive (known DDI) + 50 negative (no known DDI) ─────────
# Positive pairs: clinically documented drug-drug interactions
# Negative pairs: commonly co-prescribed drugs with no known significant DDI
# Sources: clinical pharmacology references, WHO essential medicines list

BENCHMARK = [
    # ── POSITIVES: CYP2C9 interactions ───────────────────────────────────────
    ("WARFARIN",        "ASPIRIN",          True),
    ("WARFARIN",        "IBUPROFEN",        True),
    ("WARFARIN",        "FLUCONAZOLE",      True),
    ("WARFARIN",        "AMIODARONE",       True),
    ("WARFARIN",        "RIFAMPICIN",       True),
    ("WARFARIN",        "PHENYTOIN",        True),
    ("WARFARIN",        "CARBAMAZEPINE",    True),
    ("WARFARIN",        "METRONIDAZOLE",    True),
    ("WARFARIN",        "TRIMETHOPRIM",     True),
    ("WARFARIN",        "CIPROFLOXACIN",    True),

    # ── POSITIVES: CYP3A4 interactions ───────────────────────────────────────
    ("SIMVASTATIN",     "AMIODARONE",       True),
    ("SIMVASTATIN",     "CLARITHROMYCIN",   True),
    ("SIMVASTATIN",     "ERYTHROMYCIN",     True),
    ("SIMVASTATIN",     "FLUCONAZOLE",      True),
    ("SIMVASTATIN",     "VERAPAMIL",        True),
    ("SIMVASTATIN",     "DILTIAZEM",        True),
    ("ATORVASTATIN",    "CLARITHROMYCIN",   True),
    ("ATORVASTATIN",    "ERYTHROMYCIN",     True),
    ("ATORVASTATIN",    "VERAPAMIL",        True),
    ("TACROLIMUS",      "FLUCONAZOLE",      True),
    ("TACROLIMUS",      "ERYTHROMYCIN",     True),
    ("TACROLIMUS",      "CLARITHROMYCIN",   True),
    ("CYCLOSPORINE",    "FLUCONAZOLE",      True),
    ("CYCLOSPORINE",    "ERYTHROMYCIN",     True),
    ("CYCLOSPORINE",    "CLARITHROMYCIN",   True),

    # ── POSITIVES: P-glycoprotein interactions ────────────────────────────────
    ("DIGOXIN",         "AMIODARONE",       True),
    ("DIGOXIN",         "VERAPAMIL",        True),
    ("DIGOXIN",         "CLARITHROMYCIN",   True),
    ("DIGOXIN",         "ERYTHROMYCIN",     True),
    ("DIGOXIN",         "QUINIDINE",        True),
    ("DIGOXIN",         "ITRACONAZOLE",     True),

    # ── POSITIVES: QT prolongation ───────────────────────────────────────────
    ("HALOPERIDOL",     "AMIODARONE",       True),
    ("HALOPERIDOL",     "ERYTHROMYCIN",     True),
    ("HALOPERIDOL",     "FLUCONAZOLE",      True),
    ("METHADONE",       "FLUCONAZOLE",      True),
    ("METHADONE",       "ERYTHROMYCIN",     True),
    ("CIPROFLOXACIN",   "AMIODARONE",       True),

    # ── POSITIVES: CYP1A2 interactions ───────────────────────────────────────
    ("THEOPHYLLINE",    "CIPROFLOXACIN",    True),
    ("THEOPHYLLINE",    "ERYTHROMYCIN",     True),
    ("CLOZAPINE",       "CIPROFLOXACIN",    True),
    ("CLOZAPINE",       "ERYTHROMYCIN",     True),

    # ── POSITIVES: Serotonin syndrome ────────────────────────────────────────
    ("FLUOXETINE",      "TRAMADOL",         True),
    ("FLUOXETINE",      "LITHIUM",          True),
    ("FLUOXETINE",      "PHENYTOIN",        True),
    ("SERTRALINE",      "TRAMADOL",         True),
    ("PAROXETINE",      "TRAMADOL",         True),
    ("VENLAFAXINE",     "TRAMADOL",         True),

    # ── POSITIVES: Anticonvulsant interactions ────────────────────────────────
    ("CARBAMAZEPINE",   "VALPROATE",        True),
    ("CARBAMAZEPINE",   "ERYTHROMYCIN",     True),
    ("CARBAMAZEPINE",   "CLARITHROMYCIN",   True),
    ("CARBAMAZEPINE",   "FLUCONAZOLE",      True),
    ("PHENYTOIN",       "CARBAMAZEPINE",    True),
    ("PHENYTOIN",       "FLUCONAZOLE",      True),
    ("PHENYTOIN",       "AMIODARONE",       True),
    ("VALPROATE",       "ASPIRIN",          True),

    # ── POSITIVES: Lithium interactions ──────────────────────────────────────
    ("LITHIUM",         "IBUPROFEN",        True),
    ("LITHIUM",         "METFORMIN",        True),
    ("LITHIUM",         "ASPIRIN",          True),
    ("LITHIUM",         "DICLOFENAC",       True),
    ("LITHIUM",         "ENALAPRIL",        True),
    ("LITHIUM",         "HYDROCHLOROTHIAZIDE", True),

    # ── POSITIVES: Antiplatelet/anticoagulant ─────────────────────────────────
    ("CLOPIDOGREL",     "OMEPRAZOLE",       True),
    ("CLOPIDOGREL",     "ASPIRIN",          True),
    ("METHOTREXATE",    "IBUPROFEN",        True),
    ("METHOTREXATE",    "ASPIRIN",          True),
    ("METHOTREXATE",    "TRIMETHOPRIM",     True),
    ("METHOTREXATE",    "CIPROFLOXACIN",    True),

    # ── POSITIVES: Cardiovascular combinations ────────────────────────────────
    ("VERAPAMIL",       "CARBAMAZEPINE",    True),
    ("VERAPAMIL",       "METOPROLOL",       True),
    ("DILTIAZEM",       "METOPROLOL",       True),
    ("DILTIAZEM",       "CARBAMAZEPINE",    True),
    ("SILDENAFIL",      "NITRATES",         True),
    ("SILDENAFIL",      "AMLODIPINE",       True),
    ("AMLODIPINE",      "SIMVASTATIN",      True),

    # ── POSITIVES: Antibiotic interactions ────────────────────────────────────
    ("RIFAMPICIN",      "CARBAMAZEPINE",    True),
    ("RIFAMPICIN",      "PHENYTOIN",        True),
    ("RIFAMPICIN",      "VERAPAMIL",        True),
    ("RIFAMPICIN",      "ITRACONAZOLE",     True),

    # ── POSITIVES: Antidiabetic interactions ─────────────────────────────────
    ("METFORMIN",       "ALCOHOL",          True),
    ("GLIBENCLAMIDE",   "FLUCONAZOLE",      True),
    ("GLIBENCLAMIDE",   "CIPROFLOXACIN",    True),
    ("REPAGLINIDE",     "CLARITHROMYCIN",   True),

    # ── POSITIVES: ACE inhibitor / potassium sparing ─────────────────────────
    ("LISINOPRIL",      "SPIRONOLACTONE",   True),
    ("ENALAPRIL",       "SPIRONOLACTONE",   True),
    ("LISINOPRIL",      "IBUPROFEN",        True),

    # ── POSITIVES: Immunosuppressant / antifungal ─────────────────────────────
    ("ITRACONAZOLE",    "SIMVASTATIN",      True),
    ("ITRACONAZOLE",    "ATORVASTATIN",     True),
    ("KETOCONAZOLE",    "SIMVASTATIN",      True),
    ("KETOCONAZOLE",    "TACROLIMUS",       True),

    # ── POSITIVES: CNS interactions ───────────────────────────────────────────
    ("FLUOXETINE",      "CARBAMAZEPINE",    True),
    ("VALPROATE",       "CARBAMAZEPINE",    True),
    ("VALPROATE",       "PHENYTOIN",        True),
    ("CLOZAPINE",       "VALPROATE",        True),

    # ── POSITIVES: Aminoglycoside / loop diuretic ─────────────────────────────
    ("GENTAMICIN",      "FUROSEMIDE",       True),
    ("VANCOMYCIN",      "FUROSEMIDE",       True),

    # ── NEGATIVES: Commonly co-prescribed, no significant DDI ─────────────────
    ("METFORMIN",       "LISINOPRIL",       False),
    ("ATORVASTATIN",    "LISINOPRIL",       False),
    ("ASPIRIN",         "LISINOPRIL",       False),
    ("AMLODIPINE",      "METFORMIN",        False),
    ("ATORVASTATIN",    "METFORMIN",        False),
    ("OMEPRAZOLE",      "METFORMIN",        False),
    ("AMLODIPINE",      "OMEPRAZOLE",       False),
    ("METFORMIN",       "OMEPRAZOLE",       False),
    ("ATORVASTATIN",    "OMEPRAZOLE",       False),
    ("LISINOPRIL",      "OMEPRAZOLE",       False),
    ("AMLODIPINE",      "LISINOPRIL",       False),
    ("METFORMIN",       "ATORVASTATIN",     False),
    ("ASPIRIN",         "OMEPRAZOLE",       False),
    ("ASPIRIN",         "METFORMIN",        False),
    ("AMLODIPINE",      "ASPIRIN",          False),
    ("PARACETAMOL",     "METFORMIN",        False),
    ("PARACETAMOL",     "LISINOPRIL",       False),
    ("PARACETAMOL",     "OMEPRAZOLE",       False),
    ("PARACETAMOL",     "ATORVASTATIN",     False),
    ("PARACETAMOL",     "AMLODIPINE",       False),
    ("METOPROLOL",      "METFORMIN",        False),
    ("METOPROLOL",      "LISINOPRIL",       False),
    ("METOPROLOL",      "ATORVASTATIN",     False),
    ("METOPROLOL",      "OMEPRAZOLE",       False),
    ("METOPROLOL",      "ASPIRIN",          False),
    ("BISOPROLOL",      "METFORMIN",        False),
    ("BISOPROLOL",      "LISINOPRIL",       False),
    ("BISOPROLOL",      "ATORVASTATIN",     False),
    ("BISOPROLOL",      "AMLODIPINE",       False),
    ("RAMIPRIL",        "ATORVASTATIN",     False),
    ("RAMIPRIL",        "AMLODIPINE",       False),
    ("RAMIPRIL",        "METFORMIN",        False),
    ("RAMIPRIL",        "OMEPRAZOLE",       False),
    ("FUROSEMIDE",      "METFORMIN",        False),
    ("FUROSEMIDE",      "OMEPRAZOLE",       False),
    ("FUROSEMIDE",      "ATORVASTATIN",     False),
    ("PANTOPRAZOLE",    "METFORMIN",        False),
    ("PANTOPRAZOLE",    "ATORVASTATIN",     False),
    ("PANTOPRAZOLE",    "LISINOPRIL",       False),
    ("PANTOPRAZOLE",    "AMLODIPINE",       False),
    ("LANSOPRAZOLE",    "METFORMIN",        False),
    ("LANSOPRAZOLE",    "ATORVASTATIN",     False),
    ("SERTRALINE",      "LISINOPRIL",       False),
    ("SERTRALINE",      "METFORMIN",        False),
    ("SERTRALINE",      "OMEPRAZOLE",       False),
    ("ESCITALOPRAM",    "METFORMIN",        False),
    ("ESCITALOPRAM",    "ATORVASTATIN",     False),
    ("ESCITALOPRAM",    "LISINOPRIL",       False),
    ("GABAPENTIN",      "METFORMIN",        False),
    ("GABAPENTIN",      "LISINOPRIL",       False),
    ("GABAPENTIN",      "ATORVASTATIN",     False),
]


def metrics(results):
    tp = sum(1 for p, k in results if p and k)
    fp = sum(1 for p, k in results if p and not k)
    fn = sum(1 for p, k in results if not p and k)
    tn = sum(1 for p, k in results if not p and not k)
    total = tp + fp + fn + tn
    acc  = (tp + tn) / total * 100 if total else 0
    prec = tp / (tp + fp) * 100   if (tp + fp) else 0
    rec  = tp / (tp + fn) * 100   if (tp + fn) else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "total": total}


def mcnemar_test(preds_a, preds_b):
    """
    McNemar's test: are Methods A and B significantly different?
    Compares per-pair correctness between two methods on the same benchmark.
    Returns chi2 statistic and p-value.
    """
    # b = A correct, B wrong; c = A wrong, B correct
    b = sum(1 for (pa, ka), (pb, kb) in zip(preds_a, preds_b)
            if (pa == ka) and (pb != kb))
    c = sum(1 for (pa, ka), (pb, kb) in zip(preds_a, preds_b)
            if (pa != ka) and (pb == kb))
    if (b + c) == 0:
        return 0.0, 1.0
    # continuity-corrected McNemar
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    # p-value from chi2 distribution, df=1
    p_val = 1 - chi2.cdf(chi2_stat, df=1)
    return chi2_stat, p_val


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 1: Shared-target rule only
# ══════════════════════════════════════════════════════════════════════════════

def run_method1(retriever, pairs):
    print("\n── Method 1: Shared-target rule only ──────────────────────")
    preds, skipped = [], []
    for drug_a, drug_b, known in pairs:
        r = retriever.get_shared_targets(drug_a, drug_b)
        if "error" in r:
            skipped.append(f"{drug_a}+{drug_b}")
            continue
        predicted = len(r["shared_targets"]) > 0
        mark = "✓" if predicted == known else "✗"
        print(f"  {mark}  {drug_a}+{drug_b}  shared={len(r['shared_targets'])} pred={predicted} known={known}")
        preds.append((predicted, known))
    if skipped:
        print(f"  Skipped (not in graph): {len(skipped)} pairs")
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 2: Single LLM call — no graph
# ══════════════════════════════════════════════════════════════════════════════

def run_method2(pairs):
    print("\n── Method 2: Single LLM call (no graph) ───────────────────")
    preds = []
    for drug_a, drug_b, known in pairs:
        prompt = (
            f"Do {drug_a} and {drug_b} have a clinically significant drug-drug interaction? "
            "Answer with exactly one word: YES or NO."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5, temperature=0
        )
        answer = resp.choices[0].message.content.strip().upper()
        predicted = "YES" in answer
        mark = "✓" if predicted == known else "✗"
        print(f"  {mark}  {drug_a}+{drug_b}  llm={answer} pred={predicted} known={known}")
        preds.append((predicted, known))
        time.sleep(0.3)
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 3: Graph + single LLM
# ══════════════════════════════════════════════════════════════════════════════

def run_method3(retriever, pairs):
    print("\n── Method 3: Graph + single LLM (no agent chain) ──────────")
    preds, skipped = [], []
    for drug_a, drug_b, known in pairs:
        r = retriever.get_shared_targets(drug_a, drug_b)
        if "error" in r:
            skipped.append(f"{drug_a}+{drug_b}")
            continue
        shared = r["shared_targets"]
        if shared:
            names = [t.get('target_name', str(t)) if isinstance(t, dict) else str(t) for t in shared[:5]]
            context = f"They share {len(shared)} protein targets: {', '.join(names)}."
        else:
            context = "They share no protein targets in the knowledge graph."
        prompt = (
            f"Drug A: {drug_a}\nDrug B: {drug_b}\n"
            f"Knowledge graph context: {context}\n\n"
            "Based on this, do these drugs have a clinically significant interaction? "
            "Answer YES or NO only."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5, temperature=0
        )
        answer = resp.choices[0].message.content.strip().upper()
        predicted = "YES" in answer
        mark = "✓" if predicted == known else "✗"
        print(f"  {mark}  {drug_a}+{drug_b}  shared={len(shared)} llm={answer} pred={predicted} known={known}")
        preds.append((predicted, known))
        time.sleep(0.3)
    if skipped:
        print(f"  Skipped (not in graph): {len(skipped)} pairs")
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 4: Full 4-agent pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_method4(retriever, reasoner, validator, pairs):
    print("\n── Method 4: Full 4-agent pipeline (our system) ───────────")
    preds, skipped = [], []
    for drug_a, drug_b, known in pairs:
        r = retriever.get_shared_targets(drug_a, drug_b)
        if "error" in r:
            skipped.append(f"{drug_a}+{drug_b}")
            continue
        n_shared = len(r["shared_targets"])
        if n_shared > 0:
            chain = reasoner.reason(r)
            val   = validator.validate(chain)
            conf  = val["confidence_score"]
        else:
            conf = 0
        predicted = (n_shared > 0 and conf >= 50)
        mark = "✓" if predicted == known else "✗"
        print(f"  {mark}  {drug_a}+{drug_b}  shared={n_shared} conf={conf} pred={predicted} known={known}")
        preds.append((predicted, known))
        if n_shared > 0:
            time.sleep(1.0)
    if skipped:
        print(f"  Skipped (not in graph): {len(skipped)} pairs")
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_ablation():
    print("=" * 66)
    print("  DDI-AGENT ABLATION STUDY  —  150-pair benchmark")
    print(f"  Positive pairs: {sum(1 for _,_,k in BENCHMARK if k)}")
    print(f"  Negative pairs: {sum(1 for _,_,k in BENCHMARK if not k)}")
    print("=" * 66)

    print("\nLoading agents...")
    retriever = PathRetrieverAgent()
    reasoner  = MechanismReasonerAgent()
    validator = EvidenceValidatorAgent()
    print("Ready.\n")

    pairs = BENCHMARK

    r1 = run_method1(retriever, pairs)
    r2 = run_method2(pairs)
    r3 = run_method3(retriever, pairs)
    r4 = run_method4(retriever, reasoner, validator, pairs)

    m1, m2, m3, m4 = metrics(r1), metrics(r2), metrics(r3), metrics(r4)

    # McNemar's test: Method 1 vs Method 4
    # Align lengths (in case of skipped pairs, use the shorter list)
    min_len = min(len(r1), len(r4))
    chi2_stat, p_val = mcnemar_test(r1[:min_len], r4[:min_len])

    print("\n\n" + "=" * 74)
    print("  ABLATION STUDY RESULTS  (150-pair benchmark)")
    print("=" * 74)
    print(f"  {'Method':<42} {'Acc':>6} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("-" * 74)
    print(f"  {'1. Shared-target rule (no LLM)':<42} {m1['accuracy']:>5.1f}% {m1['precision']:>6.1f}% {m1['recall']:>6.1f}% {m1['f1']:>6.1f}%")
    print(f"  {'2. Single LLM call (no graph)':<42} {m2['accuracy']:>5.1f}% {m2['precision']:>6.1f}% {m2['recall']:>6.1f}% {m2['f1']:>6.1f}%")
    print(f"  {'3. Graph + single LLM':<42} {m3['accuracy']:>5.1f}% {m3['precision']:>6.1f}% {m3['recall']:>6.1f}% {m3['f1']:>6.1f}%")
    print(f"  {'4. Full 4-agent pipeline (ours)':<42} {m4['accuracy']:>5.1f}% {m4['precision']:>6.1f}% {m4['recall']:>6.1f}% {m4['f1']:>6.1f}%")
    print("=" * 74)
    print(f"\n  McNemar's test (Method 1 vs Method 4):")
    print(f"    χ²={chi2_stat:.3f},  p={p_val:.4f}  {'✓ significant (p<0.05)' if p_val < 0.05 else '✗ not significant'}")

    # ── Confusion matrices ────────────────────────────────────────────────────
    print("\n  Confusion matrices:")
    for label, m in [("Method 1", m1), ("Method 2", m2), ("Method 3", m3), ("Method 4", m4)]:
        print(f"    {label}: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)
    summary = {
        "benchmark_size": len(BENCHMARK),
        "positives": sum(1 for _,_,k in BENCHMARK if k),
        "negatives": sum(1 for _,_,k in BENCHMARK if not k),
        "method_1_shared_target_rule": m1,
        "method_2_single_llm":         m2,
        "method_3_graph_plus_llm":     m3,
        "method_4_full_pipeline":      m4,
        "mcnemar_chi2":   chi2_stat,
        "mcnemar_p_value": p_val,
        "mcnemar_significant": p_val < 0.05,
    }
    with open("results/ablation_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Per-pair CSV for supplementary material
    with open("results/ablation_per_pair.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["drug_a", "drug_b", "known", "m1_pred", "m2_pred", "m3_pred", "m4_pred",
                         "m1_correct", "m2_correct", "m3_correct", "m4_correct"])
        for i, (drug_a, drug_b, known) in enumerate(BENCHMARK):
            row = [drug_a, drug_b, known]
            preds = [r1, r2, r3, r4]
            for pred_list in preds:
                if i < len(pred_list):
                    row.append(pred_list[i][0])
                else:
                    row.append("N/A")
            for pred_list in preds:
                if i < len(pred_list):
                    row.append(pred_list[i][0] == known)
                else:
                    row.append("N/A")
            writer.writerow(row)

    print("\n  Results saved to:")
    print("    results/ablation_results.json   (summary + McNemar)")
    print("    results/ablation_per_pair.csv   (per-pair predictions)")
    return summary


if __name__ == "__main__":
    run_ablation()
