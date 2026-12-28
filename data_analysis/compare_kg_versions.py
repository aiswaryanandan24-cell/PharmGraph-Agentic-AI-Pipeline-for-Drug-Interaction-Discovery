"""
Side-by-side picture of PharmGraph's two knowledge graphs (NetworkX + Matplotlib)
================================================================================
LEFT : data/drug_kg.pkl             ChEMBL only        -> used by evaluate_ddinter.py
RIGHT: data/drug_kg_full_merged.pkl ChEMBL + DDInter   -> used by the Streamlit app

Same drugs on both sides, real data from both files:
  * drug -> target edges (ChEMBL activity, both drugs active < 10,000 nM)
  * drug -> drug "known_interaction" edges (DDInter), only exist on the right

Run from the project root:
    python data_analysis/compare_kg_versions.py
    python data_analysis/compare_kg_versions.py --drugs haloperidol metoclopramide risperidone tamsulosin
Output: data_analysis/kg_chembl_vs_merged.png
"""

import argparse
import pickle
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

ACTIVE_CUTOFF_NM = 10000.0
SEV_COLOR = {"major": "#b91c1c", "moderate": "#ea580c", "minor": "#ca8a04"}


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def ids_by_name(G):
    return {d["name"].upper(): n for n, d in G.nodes(data=True)
            if d.get("node_type") == "drug" and d.get("name")}


def nm(e):
    try:
        return float(e.get("activity_value"))
    except (TypeError, ValueError):
        return None


def active_targets(G, drug):
    out = {}
    for _, t, e in G.out_edges(drug, data=True):
        if G.nodes[t].get("node_type") == "target":
            v = nm(e)
            if v is not None and v < ACTIVE_CUTOFF_NM:
                out[t] = v
    return out


def pick_targets(G, drugs, per_drug, max_shared=10):
    """Targets shared by >=2 of the drugs, plus each drug's strongest own targets.
    Merges targets with the same name (ChEMBL sometimes has 2 IDs for one protein)."""
    tmaps = {d: active_targets(G, d) for d in drugs}
    count = {}
    for d in drugs:
        for t in tmaps[d]:
            count[t] = count.get(t, 0) + 1
    best = {t: min(tmaps[d][t] for d in drugs if t in tmaps[d]) for t in count}
    chosen = set(sorted((t for t, c in count.items() if c >= 2),
                        key=lambda t: (-count[t], best[t]))[:max_shared])
    for d in drugs:
        chosen |= set(sorted(tmaps[d], key=tmaps[d].get)[:per_drug])
    by_name = {}
    for t in chosen:
        by_name.setdefault(G.nodes[t].get("name", t), t)
    keep = set(by_name.values())
    shared_names = {G.nodes[t].get("name") for t, c in count.items() if c >= 2}
    return tmaps, keep, shared_names


def build(G, drug_names, per_drug, with_ddinter):
    idx = ids_by_name(G)
    drugs = [idx[n.upper()] for n in drug_names]
    tmaps, targets, shared_names = pick_targets(G, drugs, per_drug)
    H = nx.Graph()
    for d in drugs:
        H.add_node(d, kind="drug", label=G.nodes[d]["name"].title())
    name_of = {t: G.nodes[t].get("name", t) for t in targets}
    for t in targets:
        H.add_node(t, kind="shared" if name_of[t] in shared_names else "target",
                   label=name_of[t].replace("receptor", "rec.")[:26])
    for d in drugs:
        for t in targets:
            # connect via any ChEMBL ID with the same protein name
            if any(G.nodes[x].get("name") == name_of[t] for x in tmaps[d]):
                H.add_edge(d, t, kind="activity")
    ddi = 0
    if with_ddinter:
        for a, b in combinations(drugs, 2):
            e = G.get_edge_data(a, b) or G.get_edge_data(b, a)
            if e and e.get("edge_type") == "known_interaction":
                H.add_edge(a, b, kind="ddinter", severity=e.get("severity", "unknown"))
                ddi += 1
    return H, drugs, ddi


def draw_panel(ax, H, drugs, title, subtitle):
    import math
    kinds = nx.get_node_attributes(H, "kind")
    pos = {}
    n = len(drugs)
    for i, d in enumerate(drugs):                       # drugs on an inner ring
        ang = 2 * math.pi * i / n + math.pi / 2
        pos[d] = (0.62 * math.cos(ang), 0.62 * math.sin(ang))
    targets = [t for t in H if kinds[t] != "drug"]
    def mean_angle(t):                                  # place target near its drugs
        xs = [pos[d][0] for d in H.neighbors(t)]; ys = [pos[d][1] for d in H.neighbors(t)]
        return math.atan2(sum(ys), sum(xs))
    targets.sort(key=mean_angle)
    for i, t in enumerate(targets):                     # targets on an outer ring
        ang = mean_angle(targets[0]) + 2 * math.pi * i / len(targets)
        pos[t] = (1.55 * math.cos(ang), 1.55 * math.sin(ang))

    act = [(u, v) for u, v, d in H.edges(data=True) if d["kind"] == "activity"]
    nx.draw_networkx_edges(H, pos, edgelist=act, edge_color="#cbd5e1", width=0.9, ax=ax)
    for kind, color, size in (("target", "#cbd5e1", 420), ("shared", "#dc2626", 520)):
        nx.draw_networkx_nodes(H, pos, nodelist=[x for x in H if kinds[x] == kind],
                               node_color=color, node_size=size, edgecolors="white", ax=ax)
    ddi = [(u, v, d) for u, v, d in H.edges(data=True) if d["kind"] == "ddinter"]
    for u, v, d in ddi:
        c = SEV_COLOR.get(d["severity"], "#475569")
        nx.draw_networkx_edges(H, pos, edgelist=[(u, v)], width=5, edge_color=c, ax=ax)
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        ax.text(mx, my, d["severity"].upper(), fontsize=9, fontweight="bold", ha="center",
                va="center", color=c, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c))
    nx.draw_networkx_nodes(H, pos, nodelist=drugs, node_color="#2563eb", node_size=3400,
                           edgecolors="white", linewidths=2, ax=ax)
    labels = nx.get_node_attributes(H, "label")
    nx.draw_networkx_labels(H, pos, {d: labels[d] for d in drugs}, font_color="white",
                            font_size=8.5, font_weight="bold", ax=ax)
    for t in targets:
        x, y = pos[t]
        ax.text(x * 1.1, y * 1.1, labels[t], fontsize=7.5, ha="left" if x >= 0 else "right",
                va="center", color="#7f1d1d" if kinds[t] == "shared" else "#475569")
    if not ddi:
        ax.text(0, 0, "no drug-drug\nedges", ha="center", va="center", fontsize=9,
                color="#64748b", style="italic")
    ax.set_title(f"{title}\n", fontsize=13, fontweight="bold")
    ax.text(0.5, 1.0, subtitle, transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, color="#334155")
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal"); ax.axis("off")


def main(drug_names, per_drug, kg_chembl, kg_merged, out):
    G1, G2 = load(kg_chembl), load(kg_merged)
    H1, d1, _ = build(G1, drug_names, per_drug, with_ddinter=False)
    H2, d2, n_ddi = build(G2, drug_names, per_drug, with_ddinter=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 10))
    draw_panel(a1, H1, d1, "drug_kg.pkl  —  ChEMBL only",
               f"Used for EVALUATION (DDInter kept outside the graph as ground truth)\n"
               f"Full graph: {G1.number_of_nodes():,} nodes, {G1.number_of_edges():,} edges")
    draw_panel(a2, H2, d2, "drug_kg_full_merged.pkl  —  ChEMBL + DDInter",
               f"Used by the STREAMLIT APP and Assistant\n"
               f"Full graph: {G2.number_of_nodes():,} nodes, {G2.number_of_edges():,} edges "
               f"(+{G2.number_of_edges() - G1.number_of_edges():,} DDInter edges)")

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563eb", markersize=13, label="Drug"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markersize=10,
               label="Target shared by 2+ drugs (ChEMBL, active < 10 µM; top 10 shown)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#cbd5e1", markersize=9,
               label="Other strong target (ChEMBL)"),
        Line2D([0], [0], color="#94a3b8", lw=1.2, label="drug → target activity edge (ChEMBL)"),
        Line2D([0], [0], color="#b91c1c", lw=4, label="drug → drug known_interaction (DDInter)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle("PharmGraph: the same drugs in both knowledge graphs", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 0.95))
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}  |  DDInter edges among these drugs: {n_ddi}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drugs", nargs="+",
                   default=["haloperidol", "metoclopramide", "warfarin", "aspirin"])
    p.add_argument("--per-drug", type=int, default=2, help="strongest own targets shown per drug")
    p.add_argument("--kg-chembl", default="data/drug_kg.pkl")
    p.add_argument("--kg-merged", default="data/drug_kg_full_merged.pkl")
    p.add_argument("--out", default="data_analysis/kg_chembl_vs_merged.png")
    a = p.parse_args()
    main(a.drugs, a.per_drug, a.kg_chembl, a.kg_merged, a.out)
