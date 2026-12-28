# PharmGraph

### An agentic AI system that explains drug–drug interactions from evidence - and refuses to guess

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-green.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/tools-MCP%20server-8A2BE2.svg)](https://modelcontextprotocol.io)
[![ChEMBL 37](https://img.shields.io/badge/data-ChEMBL%2037-orange.svg)](https://www.ebi.ac.uk/chembl/)
[![DDInter 2.0](https://img.shields.io/badge/validation-DDInter%202.0-red.svg)](https://ddinter2.scbdd.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

Ask about a drug combination in plain language. PharmGraph traverses a 15,557-node biomedical knowledge graph, pulls clinical severity from DDInter 2.0, searches PubMed, and returns a mechanism you can trace back to a specific protein assay - or tells you it does not know.

<p align="center">
  <img src="data_analysis/kg_pair_warfarin_aspirin.png" width="90%" alt="Knowledge graph view of the warfarin + aspirin interaction">
  <br><em>Every answer is a traceable path: two drugs, a shared protein target with its measured affinity, and the clinical record.</em>
</p>

---

## The idea

Most drug-interaction models are black-box classifiers: a probability, no reason. PharmGraph is built on one principle -

> **LLM reasoning should augment evidence, never replace it.**

Three consequences, every one enforced by code rather than by prompting:

- **Severity is never generated.** It is copied verbatim from DDInter 2.0. The model explains mechanisms; it does not classify risk.
- **Mechanisms are grounded.** The model's output is checked against the protein targets actually retrieved. Ungrounded claims are flagged automatically.
- **Silence is a valid answer.** With no evidence the system says *"not determined"* and adds *"absence of evidence is not evidence of safety."* It never says *safe*.

The third is the hardest to get right, and it is what the test suite attacks hardest.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      PharmGraph Pipeline                     │
│                                                              │
│  Drug A ──┐                                                  │
│           ├──► [Agent 1] PathRetriever                       │
│  Drug B ──┘    ChEMBL KG traversal + DDInter lookup          │
│                        │                                     │
│                        ▼                                     │
│           [Agent 2] MechanismReasoner                        │
│           GPT-4o-mini, grounded to retrieved evidence only   │
│                        │                                     │
│                        ▼                                     │
│           [Agent 3] EvidenceValidator                        │
│           Evidence-weighted confidence scoring               │
│                        │                                     │
│                        ▼                                     │
│           [Agent 4] ReportGenerator                          │
│           Structured clinical interaction report             │
└──────────────────────────────────────────────────────────────┘
```

A stateful **LangGraph** graph: each agent writes typed output to shared state, so downstream agents build on upstream results without requerying.

**The knowledge graph:** 10,000 drugs and 4,527 protein targets joined by 96,763 ChEMBL bioactivity measurements (Kd, IC50, Ki, EC50), merged with DDInter 2.0's clinically curated interaction records.

**Confidence is deterministic.** LLM self-reported confidence clusters uselessly at 65–75 at temperature 0, so it is discarded in favour of an evidence floor: a pair backed by both a clinical record and shared targets scores higher than one backed by a single assay, by rule rather than by opinion.

---

## PharmGraph Assistant

A chat interface where the four-agent pipeline becomes one trusted tool inside a LangGraph agent that checks many drugs at once, searches PubMed, and remembers the conversation.

```
ask() ── redact patient identifiers (raw text never reaches the graph, the LLM or any log)
  │
route_in ── emergency / dosing / diagnosis / no drugs ──► canned reply, no LLM call
  │
agent ◄──► tools        the model chooses: resolve_drug, check_interaction, get_cyp_profile,
  │                     find_related_targets, search_pubmed. Code executes, logs and budgets them.
coverage                code verifies EVERY required pair was checked; adds any the agent skipped
  │
guard_out               strips invented citations, "it's safe" language, dose amounts and
                        severity claims that contradict the clinical record
```

### Safety decided by code, not by the model

- **Patient data never reaches the LLM.** Typed de-identification, then a fail-closed allowlist: only drug names and everyday English/medical vocabulary pass. Unknown words and all numbers are withheld. Logs store only sanitised text.
- **Emergencies bypass the model entirely** and return 911 / Poison Control guidance.
- **Dosing, diagnosis and stop/start advice are refused** before the model is called.
- **No pair is ever skipped.** A deterministic coverage node re-checks what the agent missed.
- **Citations must be real.** Only PubMed IDs the search tool actually returned survive the output guard.
- **Prompt injection cannot move the needle.** The attempt is flagged, and severity comes from code - a fooled model still cannot change it.

---

## MCP server and auditable reports

`mcp_server.py` exposes PharmGraph over the **Model Context Protocol**, so Claude Desktop or any MCP client can call its tools directly - resolve a brand name, check a pair, check an entire medication list, search the literature, or generate a full report.

`generate_report` produces a structured interaction report that is **filled in by code from the tool results; no language model writes it.** It cannot alter a severity, invent a mechanism or offer treatment advice. The same code powers the **Download report** button in the app.

---

## How it was validated

**Held out from the graph.** 1,000 drug pairs - half clinically confirmed, half not - with DDInter kept *out* of the retrieval graph, breaking the circularity that inflates most knowledge-graph benchmarks. Precision landed near 99%, with a single false positive across 500 negative pairs.

**The most informative result:** every single missed interaction had no shared protein target to find. Not one miss was a reasoning error, a name-resolution failure or a hallucination. The ceiling is data coverage, not the model - which is exactly why DrugBank was added and why the system reports "not determined" rather than "no interaction."

**Ablation across five configurations** on a shared benchmark, compared with McNemar's test (the correct choice for paired binary outcomes). The full pipeline significantly outperforms both an LLM-only baseline and a naive graph-plus-prompt baseline. Every configuration produced zero false alarms.

**An evaluation bug found and fixed.** An earlier benchmark left the ground truth inside the retrieval graph, so the system was partly graded on data it had already been given. It was rebuilt before any reported result was recorded.

**Confidence was checked, not assumed.** The hand-set tiers proved under-confident against real outcomes. The sample was too small to refit responsibly, so the gap is documented rather than quietly tuned away.

**236 automated tests, no paid API calls.** The suite drives the agent with a *scripted fake LLM that misbehaves on purpose* - skipping pairs, inventing citations, leaking identifiers, emitting unsafe wording, looping forever, crashing mid-tool - and asserts the guards catch each one. Testing guardrails against a hostile model is the point; testing the happy path is not.

---

## Quickstart

```bash
git clone https://github.com/aiswaryanandan24-cell/PharmGraph-Agentic-AI-Pipeline-for-Drug-Interaction-Discovery.git
cd PharmGraph-Agentic-AI-Pipeline-for-Drug-Interaction-Discovery
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
streamlit run app.py
```

The `.pkl` graph files are not in the repository (size and source licences). Build them once with the scripts in `kg/`: load ChEMBL 37, then merge the DDInter 2.0 downloads. Details in [`kg/`](kg/).

```bash
pytest tests/ -v                          # 236 tests
python scripts/evaluate_assistant.py      # agent behaviour suite
python mcp_server.py                      # run as an MCP server
```

---

## Built with

**LangGraph** (stateful multi-agent orchestration) · **LangChain** + **OpenAI GPT-4o-mini** · **Model Context Protocol** · **NetworkX** · **Pydantic** · **Streamlit** · **pytest** · **ChEMBL 37** · **DDInter 2.0** · **DrugBank** · **NCBI PubMed E-utilities**

---

## Limitations

Stated plainly, because a system that hides its boundaries cannot be trusted with the ones it enforces.

- **Coverage bounds recall.** ChEMBL and DDInter define what is findable; interactions outside them are missed. This is measured, not assumed.
- **"No interaction found" is never a safety claim,** and the system says so in every such answer.
- **The privacy layer is a strong prototype safeguard, not certified HIPAA de-identification.** Production would use a validated service and a BAA with the model provider.
- **Research prototype.** Not a medical device, and not for clinical decision-making.

---

## License

MIT - see [LICENSE](LICENSE)
