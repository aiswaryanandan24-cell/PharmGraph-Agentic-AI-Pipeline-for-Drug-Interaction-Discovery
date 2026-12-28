"""
PharmGraph knowledge-graph visualiser (NetworkX + Matplotlib)
=============================================================
Draws the part of the knowledge graph that PathRetriever (Agent 1) looks at
for one drug pair:

  * the two DRUG nodes
  * their SHARED protein targets (the evidence Agent 2 reasons over)
  * a few of each drug's OTHER targets (most potent first), for context
  * the DDInter "known_interaction" edge between the drugs, if there is one

Graph schema (data/drug_kg_full_merged.pkl, a networkx.DiGraph):
  node  : node_type = "drug" | "target", name = ...
  edge  drug -> target : activity_type (IC50/Ki/Kd/EC50), activity_value (nM)
  edge  drug -> drug   : edge_type = "known_interaction", severity (DDInter)

Run from the project root:
    python data_analysis/visualize_kg.py
    python data_analysis/visualize_kg.py --drug-a warfarin --drug-b aspirin --others 6
Output: data_analysis/kg_pair_<drugA>_<drugB>.png
"""

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

KG_PATH = "data/drug_kg_full_merged.pkl"
OUT_DIR = "data_analysis"

DRUG_COLOR, SHARED_COLOR, OTHER_COLOR = "#2563eb", "#dc2626", "#cbd5e1"
SEV_COLOR = {"major": "#b91c1c", "moderate": "#ea580c", "minor": "#ca8a04"}


def load_graph(path=KG_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def drug_id(G, name):
    want = name.strip().upper()
    for n, d in G.nodes(data=True):
        if d.get("node_type") == "drug" and (d.get("name") or "").upper() == want:
            return n
    raise SystemExit(f"Drug '{name}' not found in the knowledge graph.")


def targets_of(G, drug):
    """{target_id: edge_data} for drug -> target activity edges."""
    return {t: d for _, t, d in G.out_edges(drug, data=True)
            if G.nodes[t].get("node_type") == "target"}


def potency(d):
    try:
        return float(d.get("activity_value"))
    except (TypeError, ValueError):
        return float("inf")


def short(name, n=28):
    return name if len(name) <= n else name[: n - 1] + "…"


def build_subgraph(G, a, b, n_other):
    ta, tb = targets_of(G, a), targets_of(G, b)
    shared = sorted(set(ta) & set(tb), key=lambda t: potency(ta[t]))
    other_a = sorted(set(ta) - set(tb), key=lambda t: potency(ta[t]))[:n_other]
    other_b = sorted(set(tb) - set(ta), key=lambda t: potency(tb[t]))[:n_other]

    H = nx.Graph()
    for d in (a, b):
        H.add_node(d, kind="drug", label=G.nodes[d]["name"].title())
    for t in shared:
        H.add_node(t, kind="shared", label=short(G.nodes[t].get("name", t)))
    for t in other_a + other_b:
        H.add_node(t, kind="other", label=short(G.nodes[t].get("name", t)))

    for drug, tmap in ((a, ta), (b, tb)):
        for t in tmap:
            if t in H:
                e = tmap[t]
                H.add_edge(drug, t, kind="activity",
                           label=f"{e.get('activity_type','')} {potency(e):,.0f} nM")

    ddi = G.get_edge_data(a, b) or G.get_edge_data(b, a)
    if ddi and ddi.get("edge_type") == "known_interaction":
        H.add_edge(a, b, kind="ddinter", severity=ddi.get("severity", "unknown"))
    return H, shared, other_a, other_b, ddi


def layout(a, b, shared, other_a, other_b):
    """Drug A on the left, Drug B on the right, shared targets in the middle."""
    pos = {a: (-3.0, 0.0), b: (3.0, 0.0)}

    def column(nodes, x):
        n = len(nodes)
        for i, t in enumerate(nodes):
            pos[t] = (x, (n - 1) / 2 - i)

    column(shared, 0.0)
    column(other_a, -6.0)
    column(other_b, 6.0)
    return pos


def draw(G, drug_a, drug_b, n_other=5, out=None):
    a, b = drug_id(G, drug_a), drug_id(G, drug_b)
    H, shared, other_a, other_b, ddi = build_subgraph(G, a, b, n_other)
    pos = layout(a, b, shared, other_a, other_b)

    rows = max(len(shared), len(other_a), len(other_b), 3)
    fig, ax = plt.subplots(figsize=(16, max(6, rows * 0.9 + 2)))

    kinds = nx.get_node_attributes(H, "kind")
    for kind, color, size in (("drug", DRUG_COLOR, 3200),
                              ("shared", SHARED_COLOR, 1400),
                              ("other", OTHER_COLOR, 900)):
        nodes = [n for n in H if kinds[n] == kind]
        nx.draw_networkx_nodes(H, pos, nodelist=nodes, node_color=color,
                               node_size=size, edgecolors="white", linewidths=2, ax=ax)

    act = [(u, v) for u, v, d in H.edges(data=True) if d["kind"] == "activity"]
    act_shared = [e for e in act if kinds[e[0]] == "shared" or kinds[e[1]] == "shared"]
    act_other = [e for e in act if e not in act_shared]
    nx.draw_networkx_edges(H, pos, edgelist=act_other, edge_color="#94a3b8",
                           width=1.0, style="dotted", ax=ax)
    nx.draw_networkx_edges(H, pos, edgelist=act_shared, edge_color=SHARED_COLOR,
                           width=2.2, ax=ax)

    ddi_edges = [(u, v) for u, v, d in H.edges(data=True) if d["kind"] == "ddinter"]
    if ddi_edges:
        sev = H.edges[ddi_edges[0]]["severity"]
        nx.draw_networkx_edges(H, pos, edgelist=ddi_edges, width=4,
                               edge_color=SEV_COLOR.get(sev, "#475569"),
                               connectionstyle="arc3,rad=-0.35", arrows=True,
                               arrowstyle="-", ax=ax)
        ax.text(0, 1.35, f"DDInter: {sev.upper()} interaction",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                color=SEV_COLOR.get(sev, "#475569"),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))

    labels = nx.get_node_attributes(H, "label")
    nx.draw_networkx_labels(H, pos, {n: l for n, l in labels.items() if kinds[n] == "drug"},
                            font_color="white", font_weight="bold", font_size=11, ax=ax)
    for n, l in labels.items():
        if kinds[n] != "drug":
            x, y = pos[n]
            ax.text(x, y - 0.38, l, ha="center", va="top", fontsize=8.5,
                    color="#7f1d1d" if kinds[n] == "shared" else "#334155")

    shared_edge_labels = {e: H.edges[e]["label"] for e in act_shared}
    nx.draw_networkx_edge_labels(H, pos, shared_edge_labels, font_size=7.5,
                                 font_color="#7f1d1d", label_pos=0.35, ax=ax,
                                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DRUG_COLOR, markersize=14, label="Drug"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SHARED_COLOR, markersize=11,
               label=f"Shared target ({len(shared)}) = evidence for Agent 2"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OTHER_COLOR, markersize=9,
               label=f"Other targets (top {n_other} most potent each)"),
        Line2D([0], [0], color=SHARED_COLOR, lw=2.2, label="ChEMBL activity (IC50/Ki/Kd/EC50)"),
        Line2D([0], [0], color="#b91c1c", lw=4, label="DDInter known_interaction edge"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=3, frameon=False, fontsize=9)

    name_a, name_b = G.nodes[a]["name"].title(), G.nodes[b]["name"].title()
    ax.set_title(f"PharmGraph knowledge graph: {name_a} + {name_b}\n"
                 f"Full graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges",
                 fontsize=14, fontweight="bold")
    ax.axis("off")
    ax.margins(0.08)
    plt.tight_layout()

    out = out or os.path.join(OUT_DIR, f"kg_pair_{name_a.lower()}_{name_b.lower()}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}  |  shared targets: {len(shared)}  |  "
          f"DDInter: {ddi.get('severity') if ddi else 'none'}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drug-a", default="warfarin")
    p.add_argument("--drug-b", default="aspirin")
    p.add_argument("--others", type=int, default=5, help="non-shared targets to show per drug")
    p.add_argument("--kg", default=KG_PATH)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    draw(load_graph(args.kg), args.drug_a, args.drug_b, args.others, args.out)
