"""
[NEW: tool calling, added Nov 2026]

Knowledge-graph tools that the v3 Mechanism Reasoner (LLM) can CHOOSE to call.

Before this, the LLM only ever saw the list of exact shared protein targets that
Agent 1 handed it. When that list was empty or thin, it could not look for
anything else. These tools let the model decide, on its own, to go and fetch
more evidence from the same ChEMBL knowledge graph:

  get_drug_targets(drug_name, keyword)   - one drug's measured protein targets
  get_cyp_profile(drug_name)             - the cytochrome P450 (liver enzyme)
                                           targets a drug hits in ChEMBL
  find_related_targets(drug_a, drug_b)   - targets of the two drugs that are
                                           different members of the SAME protein
                                           family (e.g. alpha-1A vs alpha-1B
                                           adrenergic receptor)

Every tool is read-only and only uses the local graph, so tool use never adds
outside or unverifiable data. Each tool has two layers:

  * a plain Python function that returns structured data (used for grounding
    and provenance), and
  * a LangChain @tool wrapper (built by make_kg_tools) that returns text for
    the model.
"""

import re
from langchain_core.tools import tool

MAX_TARGETS_SHOWN = 15

# Words that are too generic to define a protein family on their own.
_GENERIC = {"receptor", "protein", "subunit", "family", "member", "type", "human",
            "kinase", "channel", "isoform", "chain", "domain", "like", "putative"}
_ROMAN = r"\b(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b"


# ── helpers ───────────────────────────────────────────────────────────────────

def _is_cyp(name: str) -> bool:
    return "cytochrome p450" in (name or "").lower()


def family_key(target_name: str) -> str:
    """Strip subtype labels so related subtypes share one key.

    'Alpha-1A adrenergic receptor'      -> 'alpha adrenergic receptor'
    '5-hydroxytryptamine receptor 2A'   -> 'hydroxytryptamine receptor'
    'D(2) dopamine receptor'            -> 'dopamine receptor'
    'Carbonic anhydrase II'             -> 'carbonic anhydrase'
    Returns '' when what is left is too generic to mean anything.
    """
    s = (target_name or "").lower()
    s = re.sub(r"\([^)]*\)", " ", s)                  # (2), (1A)
    tokens = [t for t in re.split(r"[\s\-,/]+", s) if t]
    words, prev = [], ""
    for tok in tokens:
        if prev in ("family", "subfamily"):
            words.append(tok)                          # keep the family ID: 'family 22', 'sub-family c'
        elif prev == "member" and re.match(r"\d+[a-z]", tok):
            words.append(re.match(r"\d+[a-z]", tok).group())   # subfamily: 'member 1A1' -> '1a' (1A1~1A2, not 4C1)
        elif re.fullmatch(_ROMAN, tok) or tok[0].isdigit() or len(tok) == 1:
            pass                                       # subtype labels: II, 1A, 2C9, single letters
        else:
            words.append(re.sub(r"[^a-z]", "", tok))
        prev = tok
    words = [w for w in words if w]
    if len([w for w in words if w not in _GENERIC]) < 1 or len(words) < 2:
        return ""
    return " ".join(words)


def _potency_nm(edge: dict) -> float:
    """Activity value for sorting (lower = more potent). Non-numeric -> last."""
    try:
        return float(edge.get("activity_value"))
    except (TypeError, ValueError):
        return float("inf")


class KGToolbox:
    """Plain-Python versions of the tools, bound to one knowledge graph."""

    def __init__(self, G):
        self.G = G
        self.name_to_id = {
            d["name"].upper(): n
            for n, d in G.nodes(data=True)
            if d.get("node_type") == "drug" and d.get("name")
        }

    # -- internal --------------------------------------------------------------
    def _id(self, drug_name):
        return self.name_to_id.get((drug_name or "").strip().upper())

    def _targets(self, drug_id):
        """List of target dicts for one drug, most potent first."""
        out = []
        for t in self.G.successors(drug_id):
            nd = self.G.nodes[t]
            if nd.get("node_type") != "target":
                continue
            e = self.G.edges[drug_id, t]
            out.append({
                "target_id": t,
                "target_name": nd.get("name", t),
                "target_type": nd.get("target_type", "unknown"),
                "activity": f"{e.get('activity_type')} = {e.get('activity_value')} {e.get('units', '') or ''}".strip(),
                "_potency": _potency_nm(e),
            })
        out.sort(key=lambda r: r["_potency"])
        for r in out:
            r.pop("_potency")
        return out

    # -- tools -----------------------------------------------------------------
    def get_drug_targets(self, drug_name: str, keyword: str = "") -> dict:
        did = self._id(drug_name)
        if not did:
            return {"text": f"{drug_name} is not in the knowledge graph.", "targets": []}
        targets = self._targets(did)
        if keyword:
            targets = [t for t in targets if keyword.lower() in t["target_name"].lower()]
        if not targets:
            msg = f"No ChEMBL targets recorded for {drug_name}"
            msg += f" matching '{keyword}'." if keyword else "."
            return {"text": msg, "targets": []}
        shown = targets[:MAX_TARGETS_SHOWN]
        lines = [f"{drug_name}: {len(targets)} ChEMBL target(s)"
                 + (f" matching '{keyword}'" if keyword else "")
                 + f", showing {len(shown)} most potent:"]
        lines += [f"- {t['target_name']} ({t['target_id']}): {t['activity']}" for t in shown]
        return {"text": "\n".join(lines), "targets": shown}

    def get_cyp_profile(self, drug_name: str) -> dict:
        did = self._id(drug_name)
        if not did:
            return {"text": f"{drug_name} is not in the knowledge graph.", "targets": []}
        cyps = [t for t in self._targets(did) if _is_cyp(t["target_name"])]
        if not cyps:
            return {"text": f"No cytochrome P450 enzyme data in ChEMBL for {drug_name}.",
                    "targets": []}
        lines = [f"{drug_name} has measured activity on {len(cyps)} CYP enzyme(s):"]
        lines += [f"- {t['target_name']} ({t['target_id']}): {t['activity']}" for t in cyps]
        return {"text": "\n".join(lines), "targets": cyps}

    def find_related_targets(self, drug_a: str, drug_b: str) -> dict:
        ida, idb = self._id(drug_a), self._id(drug_b)
        missing = [n for n, i in ((drug_a, ida), (drug_b, idb)) if not i]
        if missing:
            return {"text": f"Not in the knowledge graph: {', '.join(missing)}.", "targets": [], "pairs": []}
        ta, tb = self._targets(ida), self._targets(idb)
        ids_b = {t["target_id"] for t in tb}
        by_fam_b = {}
        for t in tb:
            if _is_cyp(t["target_name"]):
                continue  # different CYP isoforms do not imply an interaction
            k = family_key(t["target_name"])
            if k:
                by_fam_b.setdefault(k, []).append(t)
        pairs = []
        for t in ta:
            if _is_cyp(t["target_name"]) or t["target_id"] in ids_b:
                continue  # exact shared targets are Agent 1's job, not this tool's
            k = family_key(t["target_name"])
            for u in by_fam_b.get(k, []):
                if u["target_id"] != t["target_id"]:
                    pairs.append({"family": k, "a": t, "b": u})
        if not pairs:
            return {"text": (f"No related (same-family) targets found between {drug_a} and {drug_b}. "
                             f"{drug_a} has {len(ta)} target(s), {drug_b} has {len(tb)}."),
                    "targets": [], "pairs": []}
        pairs = pairs[:MAX_TARGETS_SHOWN]
        lines = [f"{len(pairs)} same-family target pair(s) between {drug_a} and {drug_b}:"]
        for p in pairs:
            lines.append(f"- family '{p['family']}': {drug_a} -> {p['a']['target_name']} "
                         f"({p['a']['activity']}); {drug_b} -> {p['b']['target_name']} "
                         f"({p['b']['activity']})")
        flat = [p["a"] for p in pairs] + [p["b"] for p in pairs]
        return {"text": "\n".join(lines), "targets": flat, "pairs": pairs}


def make_kg_tools(toolbox: KGToolbox):
    """LangChain @tool wrappers the LLM sees. Names, arguments and docstrings
    here are what the model reads when deciding whether to call a tool."""

    @tool
    def get_drug_targets(drug_name: str, keyword: str = "") -> str:
        """List the protein targets a drug has measured activity on in ChEMBL
        (IC50, Ki, Kd or EC50), most potent first. Optionally filter by a word in
        the target name, e.g. 'adrenergic', 'potassium channel', 'transporter'."""
        return toolbox.get_drug_targets(drug_name, keyword)["text"]

    @tool
    def get_cyp_profile(drug_name: str) -> str:
        """List the cytochrome P450 liver enzymes (CYP3A4, CYP2C9, CYP2D6, ...) a drug
        has measured activity on in ChEMBL. Useful for pharmacokinetic reasoning."""
        return toolbox.get_cyp_profile(drug_name)["text"]

    @tool
    def find_related_targets(drug_a: str, drug_b: str) -> str:
        """Find targets of two drugs that are different subtypes of the same protein
        family (for example alpha-1A and alpha-1B adrenergic receptors). Use this when
        the two drugs share no exact target."""
        return toolbox.find_related_targets(drug_a, drug_b)["text"]

    return [get_drug_targets, get_cyp_profile, find_related_targets]
