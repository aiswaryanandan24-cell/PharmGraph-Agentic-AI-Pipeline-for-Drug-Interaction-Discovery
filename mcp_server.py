"""
PharmGraph MCP server
=====================
Exposes PharmGraph's evidence tools over the Model Context Protocol (MCP), so any
MCP-compatible client (Claude Desktop, Cursor, other agents) can use them.

It is a new front door to the SAME engine the Streamlit Assistant uses: tool calls are
executed by PharmGraphAssistant._execute(), so the evidence, formats and safety
behaviour are identical. Nothing in the app changes.

Guardrails live INSIDE the server, because the calling agent cannot be trusted:
  * every free-text input is PHI-scrubbed (redact_phi) before use, and length-limited
  * drug names must resolve to a known drug; unknown input is not passed on
  * severity comes only from DDInter / the pipeline, never from the caller
  * "no evidence" is always reported as "not evidence of safety"
  * every result carries a research-prototype disclaimer
  * no dosing, diagnosis or treatment advice is offered by any tool

Run (stdio, for Claude Desktop / Cursor):
    python mcp_server.py
Settings (environment variables):
    OPENAI_API_KEY        optional. Without it, check_interaction returns the evidence
                          (DDInter severity + shared targets) with no LLM mechanism text.
    PHARMGRAPH_KG         graph file (default data/drug_kg_full_merged.pkl)
    PHARMGRAPH_PUBMED     "1" (default) to offer search_pubmed, "0" to disable it

Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"pharmgraph": {
        "command": "python",
        "args": ["C:\\\\Users\\\\<you>\\\\Desktop\\\\ddi-agent\\\\mcp_server.py"],
        "env": {"OPENAI_API_KEY": "sk-..."}}}}
"""

from __future__ import annotations

import contextlib
import os
import sys
from itertools import combinations
from typing import List

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)                       # data paths in the project are relative to the root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:                                  # MCP Python SDK v2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                   # MCP Python SDK v1
    from mcp.server.fastmcp import FastMCP as _Server

from agents.guardrails import redact_phi

MAX_INPUT_CHARS = 200
MAX_DRUGS = 6
DISCLAIMER = ("[PharmGraph research prototype: not for clinical decisions. Severity is DDInter's, "
              "not a prediction. Absence of evidence is not evidence of safety. "
              "No dosing or treatment advice is given.]")

INSTRUCTIONS = """PharmGraph checks drug-drug interactions against a knowledge graph built from
ChEMBL 37 (protein targets) and DDInter 2.0 (clinical interaction severity).
Rules for using these tools:
1. Call check_interaction for every pair (or check_drug_list for a medication list).
2. Report severity exactly as the tool gives it; never infer or upgrade it.
3. "No evidence found" means absence of evidence, NOT that a combination is safe.
4. Cite only PubMed IDs returned by search_pubmed.
5. Do not give doses, schedules, diagnoses or start/stop advice; refer to a pharmacist or prescriber.
6. Do not send patient names, dates or other identifiers; inputs are scrubbed anyway."""


# ── engine (loaded once, lazily) ──────────────────────────────────────────────
class _NoLLM:
    """Placeholder so PharmGraphAssistant can be built for tool execution only.
    The server never runs the Assistant's own agent loop; the MCP client is the agent."""
    def bind_tools(self, *a, **k):
        raise RuntimeError("The MCP server only executes tools; it does not run an agent loop.")


class _EvidenceOnlyReasoner:
    """Used when no OPENAI_API_KEY is set: returns the retrieved evidence without an
    LLM-written mechanism. Severity still comes only from DDInter."""
    def reason(self, ev: dict):
        from types import SimpleNamespace
        from agents.mechanism_reasoner_v2 import DDINTER_TO_SEVERITY
        dd = ev.get("ddinter_interaction")
        n_active = len(ev.get("active_shared_targets", ev.get("shared_targets", [])))
        if dd:
            sev, label = DDINTER_TO_SEVERITY.get(dd["severity"], "moderate"), "DDInter-reported"
        else:
            sev, label = "unknown", "Not determined"
        if ev.get("source") == "none":
            mech = "No DDInter record and no shared ChEMBL targets."
        else:
            mech = (f"{n_active} active shared ChEMBL target(s) retrieved. Mechanism text not generated "
                    f"(LLM not configured on this server).")
        return SimpleNamespace(severity=sev, severity_label=label, source=ev.get("source", "none"),
                               mechanism_summary=mech, mechanism_status="not_applicable", tool_calls=[])


_ENGINE = None


def _engine():
    """Build the shared PharmGraph engine on first use (the graph takes a few seconds to load)."""
    global _ENGINE
    if _ENGINE is None:
        # stdout is the MCP message channel on stdio: send any loading output to stderr instead
        with contextlib.redirect_stdout(sys.stderr):
            _ENGINE = _build_engine()
    return _ENGINE


def _build_engine():
    if True:
        from agents.assistant_agent import PharmGraphAssistant
        from agents.brand_names import BRAND_TO_INN
        from agents.guardrails import DrugVocab
        from agents.path_retriever_v2 import PathRetrieverAgentV2

        retriever = PathRetrieverAgentV2(kg_path=os.getenv("PHARMGRAPH_KG", "data/drug_kg_full_merged.pkl"))
        if os.getenv("OPENAI_API_KEY"):
            from agents.mechanism_reasoner_v2 import MechanismReasonerAgentV2
            reasoner = MechanismReasonerAgentV2()
        else:
            reasoner = _EvidenceOnlyReasoner()
        pubmed = None
        if os.getenv("PHARMGRAPH_PUBMED", "1") == "1":
            from agents.pubmed_tool import PubMedClient
            pubmed = PubMedClient()
        vocab = DrugVocab(retriever.name_to_id.keys(), BRAND_TO_INN)
        return PharmGraphAssistant(retriever, reasoner, vocab, llm=_NoLLM(), pubmed=pubmed)


def _clean(text: str) -> str:
    """Server-side input guardrail: length limit + PHI scrubbing, whatever the caller sent."""
    text = str(text or "")[:MAX_INPUT_CHARS]
    eng = _engine()
    cleaned, _ = redact_phi(text, eng.vocab.protected, eng.vocab.looks_like_drug)
    return cleaned


def _run(name: str, args: dict) -> str:
    """Execute one tool through the Assistant's own tool code (same evidence and safety)."""
    state = {"rows": {}, "pmids": {}, "thread": "", "events": []}
    return _engine()._execute(name, args, state).rstrip() + "\n\n" + DISCLAIMER


# ── server and tools ──────────────────────────────────────────────────────────
server = _Server(name="pharmgraph", instructions=INSTRUCTIONS)


@server.tool()
def resolve_drug(name: str) -> str:
    """Map a brand name or misspelled drug name to the generic name used in the
    PharmGraph knowledge graph (e.g. 'Coumadin' -> WARFARIN)."""
    return _run("resolve_drug", {"name": _clean(name)})


@server.tool()
def check_interaction(drug_a: str, drug_b: str) -> str:
    """Check ONE drug pair: DDInter 2.0 clinical severity, shared ChEMBL protein targets
    (both drugs active < 10 uM), and a grounded mechanism when one is supported.
    Severity must be reported exactly as returned."""
    return _run("check_interaction", {"drug_a": _clean(drug_a), "drug_b": _clean(drug_b)})


def _resolve_list(drugs):
    """Clean, resolve and de-duplicate a medication list.
    Returns ([(as_entered, name), ...], notes), capped at MAX_DRUGS."""
    eng = _engine()
    entries, seen, notes = [], set(), []
    for d in (drugs or [])[:20]:
        shown = _clean(d)
        r = eng.vocab.resolve(shown)
        key = r["resolved"] or str(d).upper()
        if key not in seen:
            seen.add(key)
            entries.append((shown, r["resolved"] or shown))
    if len(entries) > MAX_DRUGS:
        notes.append(f"Only the first {MAX_DRUGS} drugs were checked ({len(entries)} given).")
        entries = entries[:MAX_DRUGS]
    return entries, notes


@server.tool()
def check_drug_list(drugs: List[str]) -> str:
    """Check EVERY pair in a medication list (up to 6 drugs = 15 pairs). Coverage is
    guaranteed by the server, not left to the caller."""
    eng = _engine()
    entries, notes = _resolve_list(drugs)
    names = [n for _, n in entries]
    if len(names) < 2:
        return "Give at least two drugs to check.\n\n" + DISCLAIMER
    state = {"rows": {}, "pmids": {}, "thread": "", "events": []}
    lines = [f"Checked {len(list(combinations(names, 2)))} pair(s):"]
    for a, b in combinations(names, 2):
        lines.append("- " + eng._execute("check_interaction", {"drug_a": a, "drug_b": b}, state))
    return "\n".join(lines + notes) + "\n\n" + DISCLAIMER


@server.tool()
def generate_report(drugs: List[str], patient_label: str = "") -> str:
    """Write a structured interaction report for a medication list (2-6 drugs), in the
    same layout as PharmGraph's Agent 4 report: every pair's DDInter severity, shared
    ChEMBL targets, mechanism status and DrugBank record. The report is filled in by
    code from the tool results (no LLM writes it), so show it to the user as returned.
    patient_label must be a non-identifying reference (e.g. 'Case 24'); names are scrubbed."""
    from agents.report_generator import render_evidence_report
    eng = _engine()
    entries, notes = _resolve_list(drugs)
    if len(entries) < 2:
        return "Give at least two drugs to check.\n\n" + DISCLAIMER
    rows, drugbank = {}, {}
    for (_, a), (_, b) in combinations(entries, 2):
        row = eng._check_pair(a, b, rows)
        if row["source"] != "not_found" and eng.drugbank.available:
            drugbank[row["pair"]] = eng.drugbank.check_pair(row["drug_a"], row["drug_b"])["text"]
    label = _clean(patient_label).strip() if patient_label else ""
    return render_evidence_report(list(rows.values()), entries, patient_label=label,
                                  drugbank=drugbank, notes=notes, disclaimer=DISCLAIMER)


@server.tool()
def check_drugbank_pair(drug_a: str, drug_b: str) -> str:
    """Look for a direct DrugBank interaction record for this pair (useful when DDInter
    gives severity but no mechanism, e.g. CYP-mediated interactions)."""
    return _run("check_drugbank_pair", {"drug_a": _clean(drug_a), "drug_b": _clean(drug_b)})


@server.tool()
def get_drugbank_cyp_interactions(drug_name: str) -> str:
    """CYP enzyme induction/inhibition and transporter effects of one drug in DrugBank."""
    return _run("get_drugbank_cyp_interactions", {"drug_name": _clean(drug_name)})


if os.getenv("PHARMGRAPH_PUBMED", "1") == "1":
    @server.tool()
    def search_pubmed(query: str, max_results: int = 3) -> str:
        """Search PubMed for literature on a drug interaction. Returns only RELEVANT titles
        with PubMed IDs; cite only these IDs. Use queries like 'warfarin fluconazole interaction'."""
        n = max(1, min(int(max_results or 3), 5))
        return _run("search_pubmed", {"query": _clean(query), "max_results": n})


# ── resources (read-only data) ────────────────────────────────────────────────
@server.resource("pharmgraph://about", mime_type="text/plain")
def about() -> str:
    """What PharmGraph contains, where the data comes from, and its limits."""
    G = _engine().retriever.G
    n_drugs = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "drug")
    n_targets = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "target")
    n_ddi = sum(1 for *_, d in G.edges(data=True) if d.get("edge_type") == "known_interaction") // 2
    return (f"PharmGraph knowledge graph\n"
            f"- Drugs: {n_drugs:,}; protein targets: {n_targets:,} (ChEMBL 37)\n"
            f"- DDInter 2.0 interaction pairs: about {n_ddi:,}\n"
            f"- Shared targets count for detection; mechanisms use only targets both drugs are active on (< 10 uM)\n"
            f"- Limits: no CYP substrate/inhibitor roles, no pathway-level links; DDInter is the only severity source\n"
            f"{DISCLAIMER}")


@server.resource("pharmgraph://drug/{name}/targets", mime_type="text/plain")
def drug_targets(name: str) -> str:
    """The strongest ChEMBL protein targets of one drug (active < 10 uM), most potent first."""
    eng = _engine()
    r = eng.vocab.resolve(_clean(name))
    if not r["found"]:
        hint = f" Did you mean: {', '.join(r['did_you_mean'])}?" if r.get("did_you_mean") else ""
        return f"Drug '{name}' not found.{hint}"
    ret = eng.retriever
    did = ret.name_to_id[r["resolved"]]
    rows = []
    for _, t, e in ret.G.out_edges(did, data=True):
        if ret.G.nodes[t].get("node_type") != "target":
            continue
        try:
            v = float(e.get("activity_value"))
        except (TypeError, ValueError):
            continue
        if v < 10000:
            rows.append((v, ret.G.nodes[t].get("name", t), e.get("activity_type", "")))
    rows.sort()
    lines = [f"{r['resolved']}: {len(rows)} active target(s), strongest first"]
    lines += [f"- {n} ({typ} = {v:g} nM)" for v, n, typ in rows[:15]]
    return "\n".join(lines)


# ── prompt template ───────────────────────────────────────────────────────────
@server.prompt()
def explain_interaction(drug_a: str, drug_b: str) -> str:
    """A ready-made request to check and explain one drug pair safely."""
    return (f"Use check_interaction for {drug_a} and {drug_b}. Report the severity exactly as returned "
            f"and its source. Explain the mechanism only if the tool provides one; otherwise say it is not "
            f"established. Search PubMed and cite only IDs it returns. Do not give dosing advice, and do not "
            f"call the combination safe if no evidence is found.")


if __name__ == "__main__":
    server.run()   # stdio transport
