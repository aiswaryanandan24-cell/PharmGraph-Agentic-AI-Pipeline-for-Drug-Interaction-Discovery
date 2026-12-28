"""
PharmGraph ETL Data Analysis
=============================
Generates detailed visualisations of:
1. ChEMBL 37 drug coverage — with vs without target binding data
2. DDInter 2.0 interaction severity distribution
3. ETL pipeline flow diagram
4. KG integration overlap (drugs in both sources)
"""

import pickle, json, csv, os, collections
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.sankey import Sankey
import numpy as np

os.makedirs("data_analysis", exist_ok=True)

NAVY   = "#1e3a5f"
TEAL   = "#2a9d8f"
AMBER  = "#e9c46a"
CORAL  = "#e76f51"
STEEL  = "#457b9d"
LIGHT  = "#a8dadc"
GREEN  = "#52b788"
PURPLE = "#7b5ea7"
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

# ── Load KG ──────────────────────────────────────────────────────────────────
print("Loading KG...")
with open("data/drug_kg.pkl", "rb") as f:
    kg = pickle.load(f)
if isinstance(kg, dict):
    kg = kg.get("graph") or kg.get("kg") or kg

drug_nodes   = [(n, d) for n, d in kg.nodes(data=True) if d.get("node_type") == "drug"]
target_nodes = [(n, d) for n, d in kg.nodes(data=True) if d.get("node_type") == "target"]

# Drugs with / without targets
drugs_with_targets    = []
drugs_without_targets = []
target_count_per_drug = {}
for n, d in drug_nodes:
    targets = [nb for nb in kg.neighbors(n)
               if kg.nodes[nb].get("node_type") == "target"]
    name = d.get("name", n)
    target_count_per_drug[name] = len(targets)
    if len(targets) > 0:
        drugs_with_targets.append(name)
    else:
        drugs_without_targets.append(name)

print(f"ChEMBL drugs with targets:    {len(drugs_with_targets):,}")
print(f"ChEMBL drugs without targets: {len(drugs_without_targets):,}")

# ── Load DDInter CSV ──────────────────────────────────────────────────────────
print("Loading DDInter...")
ddinter_pairs   = []
ddinter_drugs   = set()
severity_counts = collections.Counter()

with open("ddinter/ddinter_downloads_code_H.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        level  = row.get("Level", "Unknown").strip()
        drug_a = row.get("Drug_A", "").strip()
        drug_b = row.get("Drug_B", "").strip()
        ddinter_pairs.append((drug_a, drug_b, level))
        ddinter_drugs.add(drug_a.upper())
        ddinter_drugs.add(drug_b.upper())
        severity_counts[level] += 1

# Also load the full pairs list for "no interaction" count
with open("data/ddinter_all_pairs_any_level.json") as f:
    all_pairs = json.load(f)

# Estimate no-interaction pairs: all possible pairs in DDInter vocab - known pairs
n_ddinter_drugs   = len(ddinter_drugs)
n_known_pairs     = len(ddinter_pairs)
n_possible_pairs  = n_ddinter_drugs * (n_ddinter_drugs - 1) // 2
n_no_interaction  = n_possible_pairs - n_known_pairs

print(f"DDInter drugs in H-file: {n_ddinter_drugs:,}")
print(f"DDInter pairs:           {n_known_pairs:,}")
print(f"Severity counts:         {dict(severity_counts)}")

# KG overlap
chembl_drug_names = {d.get("name","").upper() for _, d in drug_nodes if d.get("name")}
overlap           = chembl_drug_names & ddinter_drugs
only_chembl       = chembl_drug_names - ddinter_drugs
only_ddinter      = ddinter_drugs - chembl_drug_names

print(f"\nOverlap (both sources): {len(overlap):,}")
print(f"ChEMBL only:            {len(only_chembl):,}")
print(f"DDInter only:           {len(only_ddinter):,}")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — ChEMBL drug coverage
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("ChEMBL 37 — Drug Coverage Analysis", fontweight="bold",
             color=NAVY, fontsize=13)

# A — Donut: with vs without targets
ax = axes[0]
sizes  = [len(drugs_with_targets), len(drugs_without_targets)]
colors = [TEAL, "#d0d0d0"]
wedges, texts, autotexts = ax.pie(
    sizes, colors=colors, startangle=90,
    autopct="%1.1f%%", pctdistance=0.75,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2)
)
for at in autotexts:
    at.set_fontweight("bold"); at.set_fontsize(9)
centre = plt.Circle((0, 0), 0.35, fc="white")
ax.add_patch(centre)
ax.text(0, 0, f"{len(drug_nodes):,}\ndrugs", ha="center", va="center",
        fontsize=10, fontweight="bold", color=NAVY)
ax.legend([f"With targets ({len(drugs_with_targets):,})",
           f"Without targets ({len(drugs_without_targets):,})"],
          loc="lower center", fontsize=8, frameon=False)
ax.set_title("A  Drug Target Coverage", fontweight="bold", color=NAVY)

# B — Target count buckets bar chart
ax = axes[1]
buckets = collections.OrderedDict([
    ("0 targets\n(no data)",    sum(1 for v in target_count_per_drug.values() if v == 0)),
    ("1 target",                sum(1 for v in target_count_per_drug.values() if v == 1)),
    ("2–4 targets",             sum(1 for v in target_count_per_drug.values() if 2 <= v <= 4)),
    ("5–9 targets",             sum(1 for v in target_count_per_drug.values() if 5 <= v <= 9)),
    ("10–19 targets",           sum(1 for v in target_count_per_drug.values() if 10 <= v <= 19)),
    ("20+ targets",             sum(1 for v in target_count_per_drug.values() if v >= 20)),
])
bar_colors = ["#d0d0d0", LIGHT, TEAL, STEEL, NAVY, PURPLE]
bars = ax.bar(list(buckets.keys()), list(buckets.values()),
              color=bar_colors, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, buckets.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
            f"{val:,}", ha="center", fontsize=7.5, color=NAVY)
ax.set_ylabel("Number of drugs")
ax.set_title("B  Drugs by Target Count", fontweight="bold", color=NAVY)
ax.tick_params(axis="x", labelsize=7.5)

# C — Assay type breakdown
ax = axes[2]
assay_counts = collections.Counter()
for u, v, ed in kg.edges(data=True):
    at = ed.get("activity_type", "Unknown")
    assay_counts[at] += 1
top_assays = assay_counts.most_common(6)
a_labels = [x[0] for x in top_assays]
a_vals   = [x[1] for x in top_assays]
a_colors = [NAVY, TEAL, STEEL, AMBER, CORAL, LIGHT]
wedges2, texts2, autos2 = ax.pie(
    a_vals, labels=a_labels, colors=a_colors[:len(a_labels)],
    autopct="%1.1f%%", startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
    textprops={"fontsize": 8}
)
for at in autos2:
    at.set_fontsize(7.5); at.set_fontweight("bold"); at.set_color("white")
ax.set_title("C  Bioassay Type Distribution\n(96,763 total edges)", fontweight="bold", color=NAVY)

plt.tight_layout()
plt.savefig("data_analysis/chembl_coverage.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: data_analysis/chembl_coverage.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — DDInter severity distribution
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("DDInter 2.0 — Interaction Severity Analysis", fontweight="bold",
             color=NAVY, fontsize=13)

# A — Severity donut
ax = axes[0]
sev_order  = ["Major", "Moderate", "Minor", "Unknown"]
sev_colors = [CORAL, AMBER, TEAL, "#d0d0d0"]
sev_vals   = [severity_counts.get(s, 0) for s in sev_order]
sev_labels = [f"{s}\n({severity_counts.get(s,0):,})" for s in sev_order]
non_zero   = [(l, v, c) for l, v, c in zip(sev_labels, sev_vals, sev_colors) if v > 0]
wedges3, texts3, autos3 = ax.pie(
    [x[1] for x in non_zero],
    labels=[x[0] for x in non_zero],
    colors=[x[2] for x in non_zero],
    autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    pctdistance=0.75, textprops={"fontsize": 8}
)
for at in autos3:
    at.set_fontweight("bold")
centre2 = plt.Circle((0, 0), 0.35, fc="white")
ax.add_patch(centre2)
ax.text(0, 0.08, f"{n_known_pairs:,}", ha="center", va="center",
        fontsize=11, fontweight="bold", color=NAVY)
ax.text(0, -0.12, "interactions", ha="center", va="center",
        fontsize=7, color="#666")
ax.set_title("A  DDInter Severity Distribution", fontweight="bold", color=NAVY)

# B — Stacked bar: DDInter drugs vs ChEMBL overlap
ax = axes[1]
categories = ["ChEMBL KG\n(10,000 drugs)", "DDInter\n(H-file drugs)", "Shared\n(both sources)"]
with_t    = [len(drugs_with_targets),
             len(overlap & {n for n in ddinter_drugs}),   # DDInter drugs that have ChEMBL targets
             len(overlap)]
without_t = [len(drugs_without_targets),
             len(ddinter_drugs) - len(overlap),
             0]

x = np.arange(len(categories))
w = 0.5
b1 = ax.bar(x, with_t, w, label="With ChEMBL targets", color=TEAL, edgecolor="white")
b2 = ax.bar(x, without_t, w, bottom=with_t,
            label="Without ChEMBL targets / DDInter only", color="#d0d0d0", edgecolor="white")

for bar, val, bot in zip(b1, with_t, [0]*3):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bot + val/2,
                f"{val:,}", ha="center", va="center", fontsize=8,
                fontweight="bold", color="white")
for bar, val, bot in zip(b2, without_t, with_t):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bot + val/2,
                f"{val:,}", ha="center", va="center", fontsize=8, color=NAVY)

ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=8.5)
ax.set_ylabel("Number of drugs")
ax.set_title("B  Drug Coverage Across Sources", fontweight="bold", color=NAVY)
ax.legend(fontsize=8, frameon=False)

plt.tight_layout()
plt.savefig("data_analysis/ddinter_severity.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: data_analysis/ddinter_severity.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — ETL Pipeline Flow (visual diagram)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7)
ax.axis("off")
fig.patch.set_facecolor("white")

def box(ax, x, y, w, h, color, text, subtext="", fontsize=9):
    rect = mpatches.FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.12",
                                    facecolor=color, edgecolor="white",
                                    linewidth=2, zorder=3)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2 + (0.15 if subtext else 0), text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color="white", zorder=4)
    if subtext:
        ax.text(x + w/2, y + h/2 - 0.22, subtext,
                ha="center", va="center", fontsize=7,
                color="white", alpha=0.9, zorder=4)

def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#555",
                                lw=1.5, mutation_scale=15), zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.05, my + 0.15, label, fontsize=7, color="#555", ha="center")

# Source boxes
box(ax, 0.3, 4.5, 2.8, 1.8, NAVY,  "ChEMBL 37",
    "10,000 drugs\n96,763 bioassay edges")
box(ax, 0.3, 1.8, 2.8, 1.8, CORAL, "DDInter 2.0",
    f"{n_known_pairs:,} interactions\nMajor/Moderate/Minor")

# ETL boxes
box(ax, 4.2, 4.5, 2.8, 1.8, STEEL, "Parse & Normalise",
    "Drug name → ChEMBL ID\nIC50/Ki/Kd/EC50 edges")
box(ax, 4.2, 1.8, 2.8, 1.8, STEEL, "Parse & Normalise",
    "Severity labels\nDDInter drug IDs")

# Merge box
box(ax, 8.0, 2.8, 2.8, 2.2, TEAL,  "Merge KG",
    "NetworkX DiGraph\n15,557 nodes\n96,763 edges")

# Output boxes
box(ax, 11.5, 4.5, 2.2, 1.2, PURPLE, "drug_kg.pkl",    "ChEMBL only", 8)
box(ax, 11.5, 2.8, 2.2, 1.2, PURPLE, "drug_kg_merged\n.pkl",  "ChEMBL+DDInter", 7)
box(ax, 11.5, 1.2, 2.2, 1.2, PURPLE, "drug_kg_full\n_merged.pkl", "Full KG", 8)

# Arrows
arrow(ax, 3.1, 5.4, 4.2, 5.4, "Extract")
arrow(ax, 3.1, 2.7, 4.2, 2.7, "Extract")
arrow(ax, 7.0, 5.4, 8.0, 4.5, "Transform")
arrow(ax, 7.0, 2.7, 8.0, 3.5, "Transform")
arrow(ax, 10.8, 5.0, 11.5, 5.1, "Load")
arrow(ax, 10.8, 3.9, 11.5, 3.4, "Load")
arrow(ax, 10.8, 3.2, 11.5, 1.8, "Load")

# Labels
ax.text(0.3, 6.55, "DATA SOURCES", fontsize=8, color="#888", fontweight="bold")
ax.text(4.2, 6.55, "TRANSFORM",    fontsize=8, color="#888", fontweight="bold")
ax.text(8.0, 6.55, "KNOWLEDGE GRAPH", fontsize=8, color="#888", fontweight="bold")
ax.text(11.5, 6.55, "OUTPUT (.pkl)", fontsize=8, color="#888", fontweight="bold")

# Stats annotation
ax.text(0.3, 0.9,
        f"ChEMBL: {len(drugs_with_targets):,} drugs with targets  |  "
        f"{len(drugs_without_targets):,} drugs without targets  |  "
        f"{len(overlap):,} drugs shared with DDInter",
        fontsize=8, color="#555", style="italic")

ax.set_title("PharmGraph ETL Pipeline — From Raw Sources to Knowledge Graph",
             fontsize=13, fontweight="bold", color=NAVY, pad=15)

plt.tight_layout()
plt.savefig("data_analysis/etl_pipeline.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: data_analysis/etl_pipeline.png")

print("\n✓ All ETL analysis plots saved to data_analysis/")
