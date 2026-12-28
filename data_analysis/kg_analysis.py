"""
PharmGraph Knowledge Graph Analysis
=====================================
Generates summary statistics and publication-quality plots for the
ChEMBL 37 knowledge graph underlying PharmGraph.

Outputs:
  data_analysis/kg_stats.json              — full statistics (for Table 1 in paper)
  data_analysis/kg_overview.png      — 6-panel summary figure
  data_analysis/top_drugs.png        — top 20 most-connected drugs
  data_analysis/assay_types.png      — assay type distribution
  data_analysis/target_types.png     — target type distribution
  data_analysis/degree_distribution.png — KG degree distribution (log-log)
"""

import pickle, json, os, collections
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

os.makedirs("data_analysis", exist_ok=True)

# ── Load KG ──────────────────────────────────────────────────────────────────
print("Loading knowledge graph...")
with open("data/drug_kg.pkl", "rb") as f:
    data = pickle.load(f)

if isinstance(data, dict):
    kg = data.get("graph") or data.get("kg") or data
    if not isinstance(kg, nx.Graph):
        # maybe data itself is a graph-like dict, try direct
        kg = data
else:
    kg = data

print(f"KG type: {type(kg)}")
print(f"Nodes: {kg.number_of_nodes()}, Edges: {kg.number_of_edges()}")

# ── Node analysis ─────────────────────────────────────────────────────────────
drug_nodes   = [(n, d) for n, d in kg.nodes(data=True) if d.get("node_type") == "drug"]
target_nodes = [(n, d) for n, d in kg.nodes(data=True) if d.get("node_type") == "target"]
other_nodes  = [(n, d) for n, d in kg.nodes(data=True)
                if d.get("node_type") not in ("drug", "target")]

print(f"\nNode breakdown:")
print(f"  Drugs:   {len(drug_nodes)}")
print(f"  Targets: {len(target_nodes)}")
print(f"  Other:   {len(other_nodes)}")

# ── Edge analysis ─────────────────────────────────────────────────────────────
activity_types  = collections.Counter()
target_types    = collections.Counter()
drug_degrees    = {}   # drug → number of unique targets
target_degrees  = {}   # target → number of unique drugs

for u, v, ed in kg.edges(data=True):
    at = ed.get("activity_type", "unknown")
    activity_types[at] += 1

for n, d in target_nodes:
    tt = d.get("target_type", "unknown")
    target_types[tt] += 1

for n, d in drug_nodes:
    targets = [nb for nb in kg.neighbors(n)
               if kg.nodes[nb].get("node_type") == "target"]
    drug_degrees[d.get("name", n)] = len(targets)

for n, d in target_nodes:
    drugs = [nb for nb in kg.neighbors(n)
             if kg.nodes[nb].get("node_type") == "drug"]
    target_degrees[d.get("name", n)] = len(drugs)

# ── Coverage stats ────────────────────────────────────────────────────────────
drug_names_in_kg = {d.get("name", "").upper() for _, d in drug_nodes if d.get("name")}

# DDInter vocabulary (from evaluation CSVs if available, else skip)
ddinter_drugs = set()
for fname in ["ddinter_downloads_code_H.csv", "ddinter_downloads_code_A.csv"]:
    path = f"ddinter/{fname}"
    try:
        import csv
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for key in ("Drug1", "Drug2", "drug_a", "drug_b", "Drug_A", "Drug_B"):
                    if key in row and row[key]:
                        ddinter_drugs.add(row[key].strip().upper())
    except:
        pass

coverage_pct = (len(drug_names_in_kg & ddinter_drugs) / len(ddinter_drugs) * 100
                if ddinter_drugs else None)

# ── Summary stats dict ────────────────────────────────────────────────────────
stats = {
    "total_nodes": kg.number_of_nodes(),
    "total_edges": kg.number_of_edges(),
    "drug_nodes": len(drug_nodes),
    "target_nodes": len(target_nodes),
    "activity_type_counts": dict(activity_types.most_common()),
    "target_type_counts": dict(target_types.most_common(10)),
    "top_20_most_connected_drugs": sorted(drug_degrees.items(),
                                          key=lambda x: x[1], reverse=True)[:20],
    "top_20_most_targeted_proteins": sorted(target_degrees.items(),
                                            key=lambda x: x[1], reverse=True)[:20],
    "drugs_with_0_targets": sum(1 for v in drug_degrees.values() if v == 0),
    "drugs_with_1_target":  sum(1 for v in drug_degrees.values() if v == 1),
    "drugs_with_5plus_targets": sum(1 for v in drug_degrees.values() if v >= 5),
    "drugs_with_10plus_targets": sum(1 for v in drug_degrees.values() if v >= 10),
    "median_drug_target_count": float(np.median(list(drug_degrees.values()))) if drug_degrees else 0,
    "mean_drug_target_count":   float(np.mean(list(drug_degrees.values()))) if drug_degrees else 0,
    "ddinter_drug_vocabulary_size": len(ddinter_drugs) if ddinter_drugs else "N/A",
    "kg_coverage_of_ddinter_pct": round(coverage_pct, 1) if coverage_pct else "N/A",
}

with open("data_analysis/kg_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print("\n── KG Summary ───────────────────────────────────────────────")
print(f"  Total nodes       : {stats['total_nodes']:,}")
print(f"  Total edges       : {stats['total_edges']:,}")
print(f"  Drug nodes        : {stats['drug_nodes']:,}")
print(f"  Target nodes      : {stats['target_nodes']:,}")
print(f"  Activity types    : {dict(activity_types.most_common(5))}")
print(f"  Median targets/drug: {stats['median_drug_target_count']:.1f}")
print(f"  DDInter coverage  : {stats['kg_coverage_of_ddinter_pct']}%")

# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

NAVY   = "#1e3a5f"
TEAL   = "#2a9d8f"
AMBER  = "#e9c46a"
CORAL  = "#e76f51"
STEEL  = "#457b9d"
LIGHT  = "#a8dadc"
BG     = "#f8f9fa"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": BG,
    "figure.facecolor": "white",
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

# ── Plot 1: 6-panel overview ──────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# Panel A — Node composition pie
ax0 = fig.add_subplot(gs[0, 0])
sizes  = [len(drug_nodes), len(target_nodes)]
labels = [f"Drugs\n({len(drug_nodes):,})", f"Targets\n({len(target_nodes):,})"]
colors = [NAVY, TEAL]
wedges, texts, autotexts = ax0.pie(sizes, labels=labels, colors=colors,
                                    autopct="%1.1f%%", startangle=90,
                                    textprops={"fontsize": 8})
for at in autotexts:
    at.set_color("white"); at.set_fontweight("bold")
ax0.set_title("A  Node Composition", fontweight="bold", color=NAVY)

# Panel B — Assay type bar chart
ax1 = fig.add_subplot(gs[0, 1])
top_assays = activity_types.most_common(6)
if top_assays:
    names_a = [x[0] if x[0] != "unknown" else "Unknown" for x, _ in
               [(a, b) for a, b in top_assays]]
    names_a = [x[0] for x in top_assays]
    counts_a = [x[1] for x in top_assays]
    bars = ax1.barh(names_a[::-1], counts_a[::-1],
                    color=[TEAL, STEEL, LIGHT, AMBER, CORAL, NAVY][:len(names_a)])
    ax1.set_xlabel("Edge count")
    ax1.set_title("B  Assay Types (ChEMBL)", fontweight="bold", color=NAVY)
    for bar, val in zip(bars, counts_a[::-1]):
        ax1.text(bar.get_width() + max(counts_a)*0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:,}", va="center", fontsize=7)

# Panel C — Target type bar
ax2 = fig.add_subplot(gs[0, 2])
top_tt = target_types.most_common(6)
if top_tt:
    tt_names  = [x[0][:20] for x in top_tt]
    tt_counts = [x[1] for x in top_tt]
    bars2 = ax2.barh(tt_names[::-1], tt_counts[::-1],
                     color=[NAVY, TEAL, STEEL, AMBER, CORAL, LIGHT][:len(tt_names)])
    ax2.set_xlabel("Target count")
    ax2.set_title("C  Target Types", fontweight="bold", color=NAVY)
    for bar, val in zip(bars2, tt_counts[::-1]):
        ax2.text(bar.get_width() + max(tt_counts)*0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:,}", va="center", fontsize=7)

# Panel D — Drug target count distribution (histogram)
ax3 = fig.add_subplot(gs[1, 0])
deg_vals = [v for v in drug_degrees.values() if v > 0]
if deg_vals:
    ax3.hist(deg_vals, bins=40, color=TEAL, edgecolor="white", linewidth=0.4)
    ax3.axvline(np.median(deg_vals), color=CORAL, linewidth=1.5,
                linestyle="--", label=f"Median={np.median(deg_vals):.0f}")
    ax3.set_xlabel("Number of targets per drug")
    ax3.set_ylabel("Number of drugs")
    ax3.set_title("D  Drug–Target Degree Distribution", fontweight="bold", color=NAVY)
    ax3.legend(fontsize=7)

# Panel E — Top 10 most connected drugs
ax4 = fig.add_subplot(gs[1, 1])
top10 = sorted(drug_degrees.items(), key=lambda x: x[1], reverse=True)[:10]
if top10:
    d_names = [x[0][:14] for x in top10]
    d_counts = [x[1] for x in top10]
    colors_bar = [NAVY if i == 0 else TEAL for i in range(len(d_names))]
    ax4.barh(d_names[::-1], d_counts[::-1], color=colors_bar[::-1])
    ax4.set_xlabel("Number of targets")
    ax4.set_title("E  Top 10 Most-Connected Drugs", fontweight="bold", color=NAVY)

# Panel F — Summary KPI tiles
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis("off")
kpis = [
    ("Total Nodes", f"{kg.number_of_nodes():,}"),
    ("Total Edges", f"{kg.number_of_edges():,}"),
    ("Drugs Indexed", f"{len(drug_nodes):,}"),
    ("Protein Targets", f"{len(target_nodes):,}"),
    ("Median Targets/Drug", f"{np.median(list(drug_degrees.values())):.1f}"),
    ("Assay Types", f"{len(activity_types)}"),
]
for i, (label, value) in enumerate(kpis):
    y = 0.88 - i * 0.15
    ax5.text(0.0, y, label, transform=ax5.transAxes,
             fontsize=8, color="#666", va="center")
    ax5.text(1.0, y, value, transform=ax5.transAxes,
             fontsize=10, color=NAVY, va="center", ha="right", fontweight="bold")
    ax5.plot([0, 1], [y - 0.04, y - 0.04], color="#ddd", linewidth=0.5,
             transform=ax5.transAxes, clip_on=False)
ax5.set_title("F  KG Statistics Summary", fontweight="bold", color=NAVY)

fig.suptitle("PharmGraph Knowledge Graph — Data Infrastructure Overview",
             fontsize=13, fontweight="bold", color=NAVY, y=1.01)

plt.savefig("data_analysis/kg_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: data_analysis/kg_overview.png")

# ── Plot 2: Top 20 most connected drugs ──────────────────────────────────────
fig2, ax = plt.subplots(figsize=(10, 8))
top20 = sorted(drug_degrees.items(), key=lambda x: x[1], reverse=True)[:20]
names20  = [x[0][:18] for x in top20]
counts20 = [x[1] for x in top20]
palette  = [NAVY if c == max(counts20) else (TEAL if c >= np.percentile(counts20, 75) else STEEL)
            for c in counts20]
bars = ax.barh(names20[::-1], counts20[::-1], color=palette[::-1], edgecolor="white")
for bar, val in zip(bars, counts20[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(val), va="center", fontsize=8, color=NAVY)
ax.set_xlabel("Number of unique protein targets", fontsize=10)
ax.set_title("Top 20 Most-Connected Drugs in PharmGraph KG\n(ChEMBL 37 bioactivity data)",
             fontweight="bold", color=NAVY, fontsize=12)
ax.set_facecolor(BG)
fig2.patch.set_facecolor("white")
plt.tight_layout()
plt.savefig("data_analysis/top_drugs.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: data_analysis/top_drugs.png")

# ── Plot 3: Degree distribution log-log ──────────────────────────────────────
fig3, axes = plt.subplots(1, 2, figsize=(12, 5))

# Drug degree
deg_all = [v for v in drug_degrees.values()]
counts_hist = collections.Counter(deg_all)
x_drug = sorted(counts_hist.keys())
y_drug = [counts_hist[k] for k in x_drug]
axes[0].scatter(x_drug, y_drug, color=TEAL, alpha=0.7, s=20, edgecolors="none")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("Number of targets (log scale)")
axes[0].set_ylabel("Number of drugs (log scale)")
axes[0].set_title("Drug Degree Distribution (log-log)", fontweight="bold", color=NAVY)
axes[0].set_facecolor(BG)

# Target degree
t_deg_all = [v for v in target_degrees.values()]
t_counts  = collections.Counter(t_deg_all)
x_tgt = sorted(t_counts.keys())
y_tgt = [t_counts[k] for k in x_tgt]
axes[1].scatter(x_tgt, y_tgt, color=NAVY, alpha=0.7, s=20, edgecolors="none")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("Number of drugs targeting (log scale)")
axes[1].set_ylabel("Number of targets (log scale)")
axes[1].set_title("Target Degree Distribution (log-log)", fontweight="bold", color=NAVY)
axes[1].set_facecolor(BG)

fig3.suptitle("PharmGraph KG — Degree Distributions", fontweight="bold", color=NAVY)
fig3.patch.set_facecolor("white")
plt.tight_layout()
plt.savefig("data_analysis/degree_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: data_analysis/degree_distribution.png")

print("\n✓ All plots saved to data_analysis/")
print("✓ Statistics saved to data_analysis/kg_stats.json")
print("\nDone.")
