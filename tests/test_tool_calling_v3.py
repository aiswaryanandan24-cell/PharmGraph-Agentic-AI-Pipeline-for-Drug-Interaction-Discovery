"""
[NEW: tool calling, added Nov 2026]
Tests for agents/kg_tools.py and agents/mechanism_reasoner_v3.py.

No API key or credits needed: a scripted fake LLM stands in for GPT-4o-mini and
"decides" which tools to call, so we can test every branch of the agent loop.
Run with: pytest tests/test_tool_calling_v3.py -v
"""

import os
import sys

import networkx as nx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.kg_tools import KGToolbox, family_key, make_kg_tools
from agents.mechanism_reasoner_v3 import DDIReasoningChainV3, MechanismReasonerAgentV3


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def G():
    g = nx.DiGraph()
    drugs = {"D1": "ALPHAMAX", "D2": "BETABLOCK", "D3": "LONELY", "D4": "WARF", "D5": "FLUCO"}
    for i, n in drugs.items():
        g.add_node(i, name=n, node_type="drug")
    targets = {
        "T1": "Alpha-1A adrenergic receptor", "T2": "Alpha-1B adrenergic receptor",
        "T3": "Cytochrome P450 2C9", "T4": "Cytochrome P450 3A4",
        "T5": "Thrombin", "T6": "Vitamin K epoxide reductase complex subunit 1",
    }
    for i, n in targets.items():
        g.add_node(i, name=n, node_type="target", target_type="SINGLE PROTEIN")

    def edge(d, t, v, kind="IC50"):
        g.add_edge(d, t, activity_type=kind, activity_value=v, units="nM")

    edge("D1", "T1", 3.0); edge("D2", "T2", 40.0); edge("D3", "T5", 900.0)
    edge("D4", "T3", 20000.0, "Ki"); edge("D4", "T6", 1059.0); edge("D5", "T4", 8000.0)
    return g


class FakeLLM:
    """Stands in for ChatOpenAI. Returns scripted AIMessages in order."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []          # messages passed to each invoke
        self.bound = []          # kwargs passed to each bind_tools

    def bind_tools(self, tools, **kwargs):
        self.bound.append({"tools": [t.name for t in tools], **kwargs})
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.script.pop(0)


def call(name, cid="c1", **args):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def answer(link="yes", sev="moderate", mech="Both drugs act on the alpha adrenergic receptor family.",
           step="ALPHAMAX binds Alpha-1A adrenergic receptor and BETABLOCK binds Alpha-1B adrenergic receptor."):
    return AIMessage(content=(
        f"EVIDENCE_LINK: {link}\nINTERACTION_TYPE: pharmacodynamic\nSEVERITY: {sev}\n"
        f"MECHANISM: {mech}\nRECOMMENDATION: Monitor blood pressure.\n\n"
        f"STEP 1:\nCLAIM: {step}\nEVIDENCE: find_related_targets result\n\n"
        f"STEP 2:\nCLAIM: Additive effect is possible.\nEVIDENCE: same receptor family\n\n"
        f"STEP 3:\nCLAIM: Pharmacodynamic interaction plausible.\nEVIDENCE: tool result"))


def evidence(a, b, shared=None, ddinter=None, source=None):
    shared = shared or []
    if source is None:
        source = ("both" if shared and ddinter else "chembl_only" if shared
                  else "ddinter_only" if ddinter else "none")
    return {"drug_a": a, "drug_b": b, "drug_a_normalized": a, "drug_b_normalized": b,
            "shared_targets": shared, "ddinter_interaction": ddinter, "source": source,
            "provenance": {"chembl_version": "ChEMBL 37"}}


DDI_MAJOR = {"severity": "major", "record_id_a": "DDInter1", "record_id_b": "DDInter2",
             "name_a": "a", "name_b": "b", "source_version": "DDInter 2.0", "retrieved_date": "2026-11-01"}


def agent(G, script, **kw):
    llm = FakeLLM(script)
    return MechanismReasonerAgentV3(G=G, llm=llm, **kw), llm


# ── kg_tools ──────────────────────────────────────────────────────────────────

class TestFamilyKey:
    @pytest.mark.parametrize("name,key", [
        ("Alpha-1A adrenergic receptor", "alpha adrenergic receptor"),
        ("5-hydroxytryptamine receptor 2A", "hydroxytryptamine receptor"),
        ("D(2) dopamine receptor", "dopamine receptor"),
        ("Carbonic anhydrase II", "carbonic anhydrase"),
        ("Thrombin", ""),
        ("", ""),
    ])
    def test_family_key(self, name, key):
        assert family_key(name) == key


class TestToolbox:
    def test_related_family_found(self, G):
        res = KGToolbox(G).find_related_targets("ALPHAMAX", "BETABLOCK")
        assert len(res["pairs"]) == 1
        assert res["pairs"][0]["family"] == "alpha adrenergic receptor"
        assert "Alpha-1A" in res["text"] and "Alpha-1B" in res["text"]

    def test_different_cyp_isoforms_are_not_a_link(self, G):
        res = KGToolbox(G).find_related_targets("WARF", "FLUCO")
        assert res["pairs"] == [] and res["targets"] == []

    def test_related_is_case_insensitive(self, G):
        assert KGToolbox(G).find_related_targets("alphamax", " betablock ")["pairs"]

    def test_unknown_drug(self, G):
        res = KGToolbox(G).find_related_targets("ALPHAMAX", "NOPE")
        assert "NOPE" in res["text"] and res["pairs"] == []

    def test_cyp_profile(self, G):
        res = KGToolbox(G).get_cyp_profile("WARF")
        assert [t["target_name"] for t in res["targets"]] == ["Cytochrome P450 2C9"]
        assert "No cytochrome P450" in KGToolbox(G).get_cyp_profile("LONELY")["text"]

    def test_targets_sorted_by_potency_and_filtered(self, G):
        tb = KGToolbox(G)
        names = [t["target_name"] for t in tb.get_drug_targets("WARF")["targets"]]
        assert names[0].startswith("Vitamin K")          # 1059 nM before 20000 nM
        only = tb.get_drug_targets("WARF", keyword="cytochrome")["targets"]
        assert len(only) == 1
        assert "matching 'kinase'" in tb.get_drug_targets("WARF", keyword="kinase")["text"]

    def test_langchain_tool_wrappers(self, G):
        tools = make_kg_tools(KGToolbox(G))
        assert [t.name for t in tools] == ["get_drug_targets", "get_cyp_profile", "find_related_targets"]
        out = tools[2].invoke({"drug_a": "ALPHAMAX", "drug_b": "BETABLOCK"})
        assert isinstance(out, str) and "same-family" in out
        assert all(t.description for t in tools)   # the model reads these


# ── v3 agent ──────────────────────────────────────────────────────────────────

class TestDelegation:
    def test_two_shared_targets_delegates_to_v2_without_tools(self, G):
        shared = [{"target_name": "Alpha-1A adrenergic receptor", "target_type": "SINGLE PROTEIN",
                   "drug_a_activity": "IC50 = 3", "drug_b_activity": "IC50 = 5"},
                  {"target_name": "Thrombin", "target_type": "SINGLE PROTEIN",
                   "drug_a_activity": "IC50 = 3", "drug_b_activity": "IC50 = 5"}]
        a, llm = agent(G, [answer()])
        chain = a.reason(evidence("ALPHAMAX", "BETABLOCK", shared=shared))
        assert isinstance(chain, DDIReasoningChainV3)
        assert chain.agent_mode == "delegated_v2"
        assert chain.tool_calls == [] and llm.bound == []
        assert chain.mechanism_status == "grounded"


class TestToolAgent:
    def test_model_chooses_tool_and_finds_related_link(self, G):
        a, llm = agent(G, [AIMessage(content="", tool_calls=[
            call("find_related_targets", drug_a="ALPHAMAX", drug_b="BETABLOCK")]), answer()])
        ev = evidence("ALPHAMAX", "BETABLOCK")
        chain = a.reason(ev)
        assert chain.agent_mode == "tool_agent"
        assert [r.tool for r in chain.tool_calls] == ["find_related_targets"]
        assert chain.evidence_link == "related_targets"
        assert chain.source == "tool_retrieved"
        assert chain.severity == "moderate"
        assert chain.severity_label == "Model-predicted (tool-retrieved evidence)"
        assert chain.mechanism_status == "grounded"
        assert ev["provenance"]["tool_calls"][0]["tool"] == "find_related_targets"
        # the tool result was handed back to the model as a ToolMessage
        assert any(isinstance(m, ToolMessage) for m in llm.calls[1])
        assert llm.bound[0]["tools"] == ["get_drug_targets", "get_cyp_profile", "find_related_targets"]

    def test_model_claim_alone_never_creates_interaction(self, G):
        """Precision guard: the LLM says 'yes' but the tools found no link."""
        a, _ = agent(G, [AIMessage(content="", tool_calls=[
            call("find_related_targets", drug_a="WARF", drug_b="FLUCO")]),
            answer(link="yes", sev="severe", mech="Cytochrome P450 inhibition raises levels.")])
        chain = a.reason(evidence("WARF", "FLUCO"))
        assert chain.source == "none" and chain.severity == "unknown"
        assert chain.evidence_link == "none" and chain.model_claimed_link == "yes"
        assert "does not mean" in chain.mechanism_summary.lower() or \
               "none of this means" in chain.mechanism_summary.lower()

    def test_same_target_name_across_two_lookups_is_a_link(self, G):
        G.add_node("T7", name="Thrombin", node_type="target", target_type="SINGLE PROTEIN")
        G.add_edge("D1", "T7", activity_type="Ki", activity_value=50.0, units="nM")  # same name, other ID
        a, _ = agent(G, [AIMessage(content="", tool_calls=[
            call("get_drug_targets", "c1", drug_name="ALPHAMAX"),
            call("get_drug_targets", "c2", drug_name="LONELY")]),
            answer(mech="Both drugs bind thrombin.", step="ALPHAMAX and LONELY both bind thrombin.")])
        chain = a.reason(evidence("ALPHAMAX", "LONELY"))
        assert chain.evidence_link == "related_targets" and chain.mechanism_status == "grounded"
        assert len(chain.tool_calls) == 2

    def test_link_found_but_explanation_ungrounded(self, G):
        a, _ = agent(G, [AIMessage(content="", tool_calls=[
            call("find_related_targets", drug_a="ALPHAMAX", drug_b="BETABLOCK")]),
            answer(mech="Serotonin syndrome is likely.", step="General class effect.")])
        chain = a.reason(evidence("ALPHAMAX", "BETABLOCK"))
        assert chain.mechanism_status == "unresolved"
        assert "Mechanism unresolved" in chain.mechanism_summary

    def test_no_tool_calls_and_no_evidence(self, G):
        a, _ = agent(G, [answer(link="no", sev="unknown", mech="No linking evidence found.")])
        chain = a.reason(evidence("LONELY", "FLUCO"))
        assert chain.tool_calls == [] and chain.source == "none"
        assert "no tools" in chain.mechanism_summary

    def test_ddinter_severity_always_wins(self, G):
        a, _ = agent(G, [AIMessage(content="", tool_calls=[
            call("find_related_targets", drug_a="ALPHAMAX", drug_b="BETABLOCK")]),
            answer(sev="mild")])
        chain = a.reason(evidence("ALPHAMAX", "BETABLOCK", ddinter=DDI_MAJOR))
        assert chain.severity == "severe" and chain.severity_label == "DDInter-reported"
        assert chain.mechanism_status == "grounded"      # tools let us explain a DDInter pair
        assert chain.source == "ddinter_only"

    def test_ddinter_only_without_link_withholds_mechanism(self, G):
        a, _ = agent(G, [AIMessage(content="", tool_calls=[
            call("get_cyp_profile", drug_name="LONELY")]),
            answer(mech="CYP3A4 inhibition.", step="Guess.")])
        chain = a.reason(evidence("LONELY", "FLUCO", ddinter=DDI_MAJOR))
        assert chain.severity == "severe" and chain.mechanism_status == "not_applicable"
        assert "no mechanism is claimed" in chain.mechanism_summary
        assert chain.steps == []

    def test_ddinter_with_shared_target_but_ungrounded_is_unresolved(self, G):
        shared = [{"target_name": "Thrombin", "target_type": "SINGLE PROTEIN",
                   "drug_a_activity": "IC50 = 3", "drug_b_activity": "IC50 = 5"}]
        a, _ = agent(G, [answer(mech="Serotonin syndrome.", step="Class effect.")])
        chain = a.reason(evidence("ALPHAMAX", "LONELY", shared=shared, ddinter=DDI_MAJOR))
        assert chain.severity == "severe" and chain.mechanism_status == "unresolved"
        assert chain.source == "both"

    def test_unknown_tool_name_is_handled(self, G):
        a, _ = agent(G, [AIMessage(content="", tool_calls=[call("delete_database")]),
                         answer(link="no", mech="No linking evidence found.")])
        chain = a.reason(evidence("LONELY", "FLUCO"))
        assert "Unknown tool" in chain.tool_calls[0].result_preview

    def test_bad_arguments_are_handled(self, G):
        a, _ = agent(G, [AIMessage(content="", tool_calls=[call("get_cyp_profile", wrong="x")]),
                         answer(link="no", mech="No linking evidence found.")])
        chain = a.reason(evidence("LONELY", "FLUCO"))
        assert "Bad arguments" in chain.tool_calls[0].result_preview

    def test_tool_budget_forces_final_answer(self, G):
        loop = [AIMessage(content="", tool_calls=[call("get_cyp_profile", f"c{i}", drug_name="WARF")])
                for i in range(2)]
        a, llm = agent(G, loop + [answer(link="no", mech="No linking evidence found.")],
                       max_tool_rounds=2)
        chain = a.reason(evidence("WARF", "FLUCO"))
        assert len(chain.tool_calls) == 2
        assert llm.bound[-1].get("tool_choice") == "none"   # final call cannot use tools
        assert chain.source == "none"

    def test_one_shared_target_uses_tool_agent(self, G):
        shared = [{"target_name": "Thrombin", "target_type": "SINGLE PROTEIN",
                   "drug_a_activity": "IC50 = 3", "drug_b_activity": "IC50 = 5"}]
        a, _ = agent(G, [answer(mech="Both inhibit thrombin.", step="Thrombin is shared.")])
        chain = a.reason(evidence("ALPHAMAX", "LONELY", shared=shared))
        assert chain.agent_mode == "tool_agent"
        assert chain.source == "chembl_only" and chain.severity_label == "Model-predicted"

    def test_requires_api_key_without_injected_llm(self, G, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError):
            MechanismReasonerAgentV3(G=G)


def test_subfamilies_are_not_merged():
    """From manual testing: SLCO1A1 (ibuprofen) and SLCO4C1 (levothyroxine) were treated as one family."""
    a = family_key("Solute carrier organic anion transporter family member 1A1")
    assert a == family_key("Solute carrier organic anion transporter family member 1A2")
    assert a != family_key("Solute carrier organic anion transporter family member 4C1")
