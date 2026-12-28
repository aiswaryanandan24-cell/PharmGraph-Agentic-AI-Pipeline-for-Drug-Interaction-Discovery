"""
Agent 2 v3: Mechanism Reasoner with TOOL CALLING
[NEW: tool calling, added Nov 2026]

What changed from v2, in one sentence:
  In v2, code decided exactly what evidence the LLM saw. In v3, when the evidence
  is thin (0 or 1 shared ChEMBL target), the LLM DECIDES for itself whether to call
  knowledge-graph tools to look for more evidence, and which ones.

How it works
  1. Agent 1 retrieves exact shared targets + any DDInter record (unchanged).
  2. If there are 2+ shared targets, the evidence is already strong, so v3 simply
     delegates to the v2 reasoner (same behaviour as before, no extra cost).
  3. Otherwise the agent loop runs:
       - GPT-4o-mini is given the evidence plus three tools (agents/kg_tools.py)
         via LangChain's bind_tools().
       - The model chooses whether to call a tool and with what arguments.
       - Our code executes the call, logs it (tool, arguments, result) for
         provenance, and returns the result to the model as a ToolMessage.
       - This repeats for up to MAX_TOOL_ROUNDS rounds, then the model must answer
         in the same fixed format as v2.

Safety rules carried over from v2, plus one new one
  * DDInter severity is authoritative whenever a DDInter record exists.
  * The grounding check still applies; it now accepts targets returned by tools
    as well as Agent 1's shared targets.
  * NEW: the model's opinion alone never creates an interaction. A new interaction
    is only reported when the TOOL RESULTS THEMSELVES link both drugs at the target
    level (a related-family or same-protein pair). This check is deterministic code,
    not the LLM, so tool use cannot lower precision by itself.
  * "Nothing found" is still reported as absence of evidence, never as "safe".
"""

import os
import pickle
import re
from typing import Dict, List, Optional

from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agents.kg_tools import KGToolbox, make_kg_tools
from agents.mechanism_reasoner_v2 import (
    DDINTER_TO_SEVERITY,
    DDIReasoningChainV2,
    MechanismReasonerAgentV2,
    _is_grounded,
)

MAX_TOOL_ROUNDS = 4          # model turns that may contain tool calls
TOOL_TRIGGER_MAX_SHARED = 1  # run the tool agent when shared targets <= this
_VALID_SEVERITY = {"mild", "moderate", "severe", "uncertain"}


class ToolCallRecord(BaseModel):
    """[NEW: tool calling] One tool call the model chose to make, for provenance."""
    round: int
    tool: str
    args: Dict[str, str]
    result_preview: str
    targets_returned: int


class DDIReasoningChainV3(DDIReasoningChainV2):
    """v2 output plus a record of what the agent did. [NEW: tool calling]"""
    agent_mode: str = "delegated_v2"     # "delegated_v2" | "tool_agent"
    tool_calls: List[ToolCallRecord] = []
    evidence_link: str = "none"          # "shared_targets" | "related_targets" | "ddinter" | "none"
    model_claimed_link: Optional[str] = None  # what the LLM said, kept for auditing only


SYSTEM_PROMPT = """You are a clinical pharmacologist investigating whether two drugs might interact.
You can call tools that query a ChEMBL-derived knowledge graph of measured drug-protein activity.

Rules:
- Decide for yourself which tools are worth calling. Call find_related_targets first when the
  drugs share no exact target. Call get_cyp_profile for metabolic (pharmacokinetic) questions.
- Base every claim ONLY on evidence in this conversation (the retrieved evidence or tool results).
  Do not rely on outside knowledge about the drugs.
- Name the specific protein targets you rely on.
- If the tools find nothing that links the two drugs, say so plainly. Never imply the
  combination is safe.
- When you are done, stop calling tools and answer in the exact format requested."""

ANSWER_FORMAT = """Answer in this EXACT format:

EVIDENCE_LINK: [yes OR no - did the evidence connect BOTH drugs to the same or related protein targets?]
INTERACTION_TYPE: [pharmacokinetic OR pharmacodynamic OR unknown]
SEVERITY: [mild OR uncertain OR moderate OR severe OR unknown]
MECHANISM: [one sentence naming the specific target(s), or 'No linking evidence found.']
RECOMMENDATION: [what a prescribing doctor should do]

STEP 1:
CLAIM: [what you checked or found, naming a specific target or tool result]
EVIDENCE: [the tool result or retrieved data that supports it]

STEP 2:
CLAIM: [next step]
EVIDENCE: [support]

STEP 3:
CLAIM: [conclusion]
EVIDENCE: [support]"""


class MechanismReasonerAgentV3(MechanismReasonerAgentV2):
    """Drop-in replacement for v2: same .reason(evidence) interface."""

    def __init__(self, G=None, kg_path: Optional[str] = None, model: str = "gpt-4o-mini",
                 llm=None, max_tool_rounds: int = MAX_TOOL_ROUNDS,
                 tool_trigger_max_shared: int = TOOL_TRIGGER_MAX_SHARED):
        if llm is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set. Run: set OPENAI_API_KEY=your_key")
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=model, temperature=0, api_key=api_key)
        self.llm = llm  # v2's .reason() uses self.llm, so delegation shares one client

        if G is None:
            with open(kg_path or "data/drug_kg_full_merged.pkl", "rb") as f:
                G = pickle.load(f)
        self.toolbox = KGToolbox(G)
        self.tools = make_kg_tools(self.toolbox)
        self.registry = {
            "get_drug_targets": self.toolbox.get_drug_targets,
            "get_cyp_profile": self.toolbox.get_cyp_profile,
            "find_related_targets": self.toolbox.find_related_targets,
        }
        self.max_tool_rounds = max_tool_rounds
        self.tool_trigger_max_shared = tool_trigger_max_shared

    # ── public ────────────────────────────────────────────────────────────────
    def reason(self, evidence: dict) -> DDIReasoningChainV3:
        shared = evidence.get("shared_targets", [])
        if len(shared) > self.tool_trigger_max_shared:
            chain = super().reason(evidence)
            return DDIReasoningChainV3(**chain.model_dump(), agent_mode="delegated_v2",
                                       evidence_link="shared_targets")
        return self._tool_agent(evidence)

    # ── the agent loop ────────────────────────────────────────────────────────
    def _run_tool(self, name: str, args: dict) -> dict:
        fn = self.registry.get(name)
        if fn is None:
            return {"text": f"Unknown tool '{name}'.", "targets": []}
        try:
            return fn(**{k: str(v) for k, v in (args or {}).items()})
        except TypeError as e:
            return {"text": f"Bad arguments for {name}: {e}", "targets": []}

    def _tool_agent(self, evidence: dict) -> DDIReasoningChainV3:
        drug_a, drug_b = evidence["drug_a"], evidence["drug_b"]
        name_a = evidence.get("drug_a_normalized", drug_a)
        name_b = evidence.get("drug_b_normalized", drug_b)
        shared = evidence.get("shared_targets", [])
        ddinter = evidence.get("ddinter_interaction")

        known = "Exact shared ChEMBL targets retrieved: "
        if shared:
            known += "; ".join(f"{t['target_name']} ({name_a}: {t['drug_a_activity']}; "
                               f"{name_b}: {t['drug_b_activity']})" for t in shared)
        else:
            known += "none."
        if ddinter:
            known += (f"\nDDInter 2.0 records this pair as a {ddinter['severity']}-severity interaction. "
                      f"That severity will be used as-is; your job is the mechanism.")
        else:
            known += "\nNo DDInter clinical record was found for this pair."

        messages = [SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=f"Drugs: {name_a} and {name_b}.\n{known}\n\n"
                                         f"Investigate with the tools if useful, then answer.\n\n"
                                         f"{ANSWER_FORMAT}")]

        agent = self.llm.bind_tools(self.tools)
        records: List[ToolCallRecord] = []
        tool_targets: List[dict] = []
        related_pairs: List[dict] = []
        targets_seen = {}  # drug name (upper) -> set of lower-cased target names
        final_text = None

        for rnd in range(1, self.max_tool_rounds + 1):
            ai = agent.invoke(messages)
            messages.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                final_text = ai.content
                break
            for call in calls:
                res = self._run_tool(call["name"], call.get("args", {}))
                tool_targets += res.get("targets", [])
                related_pairs += res.get("pairs", [])
                if call["name"] in ("get_drug_targets", "get_cyp_profile"):
                    who = str(call.get("args", {}).get("drug_name", "")).upper()
                    targets_seen.setdefault(who, set()).update(
                        t["target_name"].lower() for t in res.get("targets", []))
                records.append(ToolCallRecord(
                    round=rnd, tool=call["name"],
                    args={k: str(v) for k, v in (call.get("args") or {}).items()},
                    result_preview=res["text"][:300],
                    targets_returned=len(res.get("targets", []))))
                messages.append(ToolMessage(content=res["text"], tool_call_id=call["id"]))

        if final_text is None:  # tool budget used up: force a final answer, no more tools
            forced = self.llm.bind_tools(self.tools, tool_choice="none")
            messages.append(HumanMessage(content="Tool budget used up. Give your final answer now.\n\n"
                                                 + ANSWER_FORMAT))
            final_text = forced.invoke(messages).content

        # record the tool calls in the shared provenance dict as well
        evidence.setdefault("provenance", {})["tool_calls"] = [r.model_dump() for r in records]

        return self._decide(evidence, final_text or "", records, tool_targets,
                            related_pairs, targets_seen)

    # ── deterministic decision on top of the model's answer ───────────────────
    def _decide(self, evidence, text, records, tool_targets, related_pairs, targets_seen):
        drug_a, drug_b = evidence["drug_a"], evidence["drug_b"]
        shared = evidence.get("shared_targets", [])
        ddinter = evidence.get("ddinter_interaction")
        source = evidence.get("source", "none")

        m = re.search(r"EVIDENCE_LINK:\s*(\w+)", text)
        claimed = m.group(1).lower() if m else None

        # Did the TOOL RESULTS link both drugs? (code decides, not the model)
        a_up = evidence.get("drug_a_normalized", drug_a).upper()
        b_up = evidence.get("drug_b_normalized", drug_b).upper()
        same_name = targets_seen.get(a_up, set()) & targets_seen.get(b_up, set())
        if shared:
            link = "shared_targets"
        elif related_pairs or same_name:
            link = "related_targets"
        elif ddinter:
            link = "ddinter"
        else:
            link = "none"

        chain = self._parse_response(drug_a, drug_b, text, source,
                                     ddinter["severity"] if ddinter else None)
        full_text = chain.mechanism_summary + " " + " ".join(
            s.claim + " " + s.evidence for s in chain.steps)
        grounded = _is_grounded(full_text, list(shared) + list(tool_targets))
        has_target_link = link in ("shared_targets", "related_targets")

        base = dict(drug_a=drug_a, drug_b=drug_b, agent_mode="tool_agent",
                    tool_calls=records, evidence_link=link, model_claimed_link=claimed)
        checked = (", ".join(sorted({r.tool for r in records})) or "no tools")

        # Case A: DDInter record exists -> its severity, always.
        if ddinter is not None:
            severity = DDINTER_TO_SEVERITY.get(ddinter["severity"], "moderate")
            if has_target_link and grounded:
                summary, status = chain.mechanism_summary, "grounded"
            elif has_target_link:  # same behaviour as v2: link exists, explanation unverified
                names = [t["target_name"] for t in (list(shared) + list(tool_targets))][:5]
                summary = ("Mechanism unresolved - the model's explanation could not be verified "
                           "against the retrieved targets and is not shown as a conclusion. "
                           "Retrieved targets: " + ", ".join(names) + ".")
                status = "unresolved"
            else:
                summary = (f"DDInter 2.0 records this pair as {ddinter['severity']} severity. "
                           f"The agent searched the knowledge graph ({checked}) but found no "
                           f"target-level evidence linking both drugs, so no mechanism is claimed.")
                status = "not_applicable"
            return DDIReasoningChainV3(
                **base, interaction_type=chain.interaction_type if status != "not_applicable" else "listed_in_ddinter",
                severity=severity, severity_label="DDInter-reported",
                mechanism_summary=summary, mechanism_status=status,
                steps=chain.steps if status != "not_applicable" else [],
                clinical_recommendation=chain.clinical_recommendation or
                "Consult a clinical interaction reference or pharmacist before co-administration.",
                source="both" if shared else "ddinter_only", ddinter_level=ddinter["severity"])

        # Case B: tool results or shared targets link both drugs, and the text is grounded.
        if has_target_link and grounded:
            sev = chain.severity if chain.severity in _VALID_SEVERITY else "uncertain"
            return DDIReasoningChainV3(
                **base, interaction_type=chain.interaction_type, severity=sev,
                severity_label=("Model-predicted" if shared
                                else "Model-predicted (tool-retrieved evidence)"),
                mechanism_summary=chain.mechanism_summary, mechanism_status="grounded",
                steps=chain.steps, clinical_recommendation=chain.clinical_recommendation,
                source="chembl_only" if shared else "tool_retrieved", ddinter_level=None)

        # Case C: there was a link but the explanation did not reference it.
        if has_target_link:
            names = [t["target_name"] for t in (list(shared) + list(tool_targets))][:5]
            return DDIReasoningChainV3(
                **base, interaction_type=chain.interaction_type, severity=chain.severity,
                severity_label="Model-predicted (unresolved)",
                mechanism_summary=("Mechanism unresolved - the model's explanation could not be "
                                   "verified against the retrieved targets. Retrieved targets: "
                                   + ", ".join(names) + "."),
                mechanism_status="unresolved", steps=chain.steps,
                clinical_recommendation=chain.clinical_recommendation,
                source="chembl_only" if shared else "tool_retrieved", ddinter_level=None)

        # Case D: nothing links the drugs, even after the agent looked.
        return DDIReasoningChainV3(
            **base, interaction_type="unknown", severity="unknown",
            severity_label="Not applicable",
            mechanism_summary=(f"No DDInter record found. No shared ChEMBL targets retrieved. "
                               f"The agent also checked the knowledge graph ({checked}) and found "
                               f"no target-level link between the two drugs. None of this means "
                               f"the combination is safe."),
            mechanism_status="not_applicable", steps=[],
            clinical_recommendation=("Consult a clinical pharmacist or an independent interaction "
                                     "reference before co-administration."),
            source="none", ddinter_level=None)
