"""
PharmGraph Assistant: chat page  [NEW: Assistant, added Nov 2026]

Ask about drug combinations in plain language. Under the hood:
  privacy guard -> LangGraph agent with tools (PharmGraph pipeline, ChEMBL tools,
  PubMed) -> code-enforced pair coverage -> output guardrails.
"""
import json
import sys
import uuid

sys.path.append(".")
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PharmGraph Assistant", page_icon="💬", layout="wide")
st.markdown("<style>.block-container{max-width:980px;padding-top:3.5rem}</style>", unsafe_allow_html=True)

EXAMPLES = [
    "My patient is on warfarin and just started fluconazole and aspirin. Anything to worry about?",
    "What if I swap aspirin for ibuprofen?",
    "Do simvastatin and amiodarone interact?",
    "Is Coumadin OK with Diflucan?",
]


@st.cache_resource(show_spinner="Loading knowledge graph and agents…")
def _load_assistant(use_pubmed: bool):
    from agents.assistant_agent import PharmGraphAssistant
    from agents.brand_names import BRAND_TO_INN
    from agents.guardrails import DrugVocab
    from agents.mechanism_reasoner_v2 import MechanismReasonerAgentV2
    from agents.path_retriever_v2 import PathRetrieverAgentV2
    from agents.pubmed_tool import PubMedClient

    retriever = PathRetrieverAgentV2(kg_path="data/drug_kg_full_merged.pkl")
    reasoner = MechanismReasonerAgentV2()   # trusted pipeline; the Assistant does the tool calling
    vocab = DrugVocab(retriever.name_to_id.keys(), BRAND_TO_INN)
    return PharmGraphAssistant(retriever, reasoner, vocab,
                               pubmed=PubMedClient() if use_pubmed else None)


# ── session ────────────────────────────────────────────────────────────────────
if "chat_thread" not in st.session_state:
    st.session_state.chat_thread = str(uuid.uuid4())
    st.session_state.chat = []          # [{"role": "user"|"assistant", "content": str, "result": dict}]
    st.session_state.pending = ""

with st.sidebar:
    st.markdown("**Assistant settings**")
    use_pubmed = st.toggle("Search PubMed for literature", value=True,
                           help="Needs internet. Off = knowledge graph and DDInter only.")
    if st.button("New conversation", use_container_width=True):
        st.session_state.chat = []
        st.session_state.chat_thread = str(uuid.uuid4())
    st.caption("Research prototype. Not for clinical decisions.")

assistant = _load_assistant(use_pubmed)

# ── header ─────────────────────────────────────────────────────────────────────
st.markdown("### PharmGraph Assistant")
st.caption("Ask about two or more drugs in plain language. Answers come from DDInter 2.0, "
           "ChEMBL 37, DrugBank (CYP & transporter mechanisms) and PubMed. "
           "Don't enter patient details: only drug names and everyday words "
           "are sent to the model. Names, numbers (including ages and dates) and unrecognised words "
           "are withheld.")


def _report_text(res: dict) -> str:
    """Agent 4 report layout, filled in by code from this answer's evidence rows."""
    from agents.report_generator import render_evidence_report
    drugs = []
    for r in res["rows"]:
        for d in (r["drug_a"], r["drug_b"]):
            if (d, d) not in drugs:
                drugs.append((d, d))
    drugbank = {}
    if assistant.drugbank.available:
        for r in res["rows"]:
            if r["source"] != "not_found":
                drugbank[r["pair"]] = assistant.drugbank.check_pair(r["drug_a"], r["drug_b"])["text"]
    notes = [f"Cited literature: PMID {c['pmid']}, {c['title']} ({c['journal']}, {c['year']})"
             for c in res.get("citations", [])]
    return render_evidence_report(res["rows"], drugs, drugbank=drugbank, notes=notes,
                                  disclaimer="Research prototype. Not for clinical decisions. "
                                             "Absence of evidence is not evidence of safety.")


def _render_result(res: dict, key: str = "0"):
    privacy = [e for e in res["events"] if e["guard"] == "privacy"]
    if privacy:
        kinds = sorted({e["detail"].replace("_", " ").lower() for e in privacy})
        st.warning(f"Privacy guardrail: withheld {len(privacy)} item(s) ({', '.join(kinds)}) "
                   "before anything was processed. Only drug names and everyday words reach the model.")
        with st.expander("What was actually sent to the model"):
            st.code(res["question_sent"], language=None)

    st.markdown(res["answer"])

    if not res["rows"] and res["route"] != "finish" and not res["tool_log"]:
        st.caption("Answered from the results earlier in this conversation; nothing new was checked.")
    if res["rows"]:
        st.markdown("**Evidence table** · built from tool results by code, not written by the model")
        df = pd.DataFrame([{
            "Pair": r["pair"].title(),
            "Severity": r["severity"].title(),
            "Severity source": r["severity_label"],
            "Evidence": {"both": "DDInter + ChEMBL", "ddinter_only": "DDInter", "chembl_only": "ChEMBL",
                         "tool_retrieved": "ChEMBL (agent tools)", "none": "None found",
                         "not_found": "Could not check"}.get(r["source"], r["source"]),
            "Mechanism": r["mechanism_status"].replace("_", " "),
        } for r in res["rows"]])
        st.dataframe(df, hide_index=True, use_container_width=True)
        if any(r["source"] in ("none", "not_found") for r in res["rows"]):
            st.caption("\"None found\" means no record in these sources. It is not evidence the combination is safe.")
        st.download_button("⬇ Download report (.md)", data=_report_text(res),
                           file_name=f"pharmgraph_report_{key}.md", mime="text/markdown",
                           key=f"report_{key}",
                           help="Same layout as the pipeline's Agent 4 report, filled in by code "
                                "from the evidence table. No dosing or treatment advice.")

    def _paper(c):
        st.markdown(f"- [PMID {c['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{c['pmid']}/): "
                    f"{c['title']} *{c['journal']}, {c['year']}*")

    if res["citations"]:
        st.markdown("**Cited literature** · PubMed")
        for c in res["citations"]:
            _paper(c)
    if res.get("other_results"):
        with st.expander(f"Other PubMed results found ({len(res['other_results'])}) · retrieved, not cited",
                         expanded=not res["citations"]):
            st.caption("Titles returned by PubMed search. Not reviewed or cited by the assistant; read before relying on them.")
            for c in res["other_results"]:
                _paper(c)
    if res.get("unrelated_results"):
        with st.expander(f"Set aside: {len(res['unrelated_results'])} PubMed result(s) not about this interaction"):
            st.caption("PubMed matched the words but these papers aren't about the interaction, "
                       "so the assistant was not allowed to cite them.")
            for c in res["unrelated_results"]:
                _paper(c)
    searched = any(t["tool"] == "search_pubmed" for t in res["tool_log"])
    if searched and not res["citations"] and not res.get("other_results") and not res.get("unrelated_results"):
        st.caption("PubMed was searched but returned no results (or was unreachable).")

    with st.expander(f"Agent trace ({len(res['tool_log'])} tool call(s))"):
        if not res["tool_log"]:
            st.caption("No tools were called for this answer." if res["route"] != "finish"
                       else "Handled by a guardrail before the model; no tools or AI calls.")
        for t in res["tool_log"]:
            args = ", ".join(f"{k}={v}" for k, v in t["args"].items())
            who = "added by code (agent skipped it)" if t["round"] == "system" else f"Round {t['round']} · chosen by the agent"
            st.markdown(f"{who} · `{t['tool']}({args})`")
            result = t["result"]
            if result.startswith("{"):                       # resolve_drug returns JSON: show it readably
                try:
                    r = json.loads(result)
                    result = (f"'{r['input']}' -> {r['resolved']}" + (f" (brand {r['brand']})" if r.get("brand") else "")
                              if r.get("found") else f"'{r['input']}' not recognised"
                              + (f"; did you mean {', '.join(r['did_you_mean'])}?" if r.get("did_you_mean") else ""))
                except Exception:
                    pass
            st.code(result, language=None, wrap_lines=True)

    other = [e for e in res["events"] if e["guard"] != "privacy"]
    if other:
        with st.expander(f"Guardrail events ({len(other)})"):
            st.dataframe(pd.DataFrame(other), hide_index=True, use_container_width=True)


# ── conversation ───────────────────────────────────────────────────────────────
if not st.session_state.chat:
    st.markdown("**Try an example**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES[:1] + EXAMPLES[2:]):
        if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending = ex

for i, turn in enumerate(st.session_state.chat):
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.markdown(turn["content"])
        else:
            _render_result(turn["result"], key=str(i))

question = st.chat_input("Ask about a drug combination") or st.session_state.pending
if question:
    st.session_state.pending = ""
    res = None
    with st.chat_message("user"):
        # Show the user the REDACTED text, so the transcript never stores PHI either.
        shown, _ = assistant.sanitize(question)
        st.markdown(shown)
    with st.chat_message("assistant"):
        with st.spinner("Checking interactions…"):
            try:
                res = assistant.ask(question, thread_id=st.session_state.chat_thread)
            except Exception as e:
                st.error(f"Something went wrong ({type(e).__name__}). Try again or rephrase.")
        if res:
            _render_result(res, key=str(len(st.session_state.chat) + 1))
    if res:
        st.session_state.chat += [{"role": "user", "content": shown},
                                  {"role": "assistant", "content": res["answer"], "result": res}]
