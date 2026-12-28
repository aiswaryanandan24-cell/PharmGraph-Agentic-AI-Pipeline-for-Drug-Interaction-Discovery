"""
Fakes for testing the PharmGraph Assistant without an API key, network or graph.
[NEW: Assistant, added Nov 2026]

PolicyLLM can be told to misbehave (skip pairs, invent citations, say "safe",
loop forever) so the tests can prove each guardrail catches it.
"""

import itertools
import re
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agents.guardrails import DrugVocab

DRUGS = ["WARFARIN", "ASPIRIN", "FLUCONAZOLE", "IBUPROFEN", "SIMVASTATIN", "METFORMIN",
         "LISINOPRIL", "AMIODARONE", "DIGOXIN", "SERTRALINE", "VALPROIC ACID", "LAMOTRIGINE"]
BRANDS = {"COUMADIN": "WARFARIN", "DIFLUCAN": "FLUCONAZOLE", "ADVIL": "IBUPROFEN",
          "ZOCOR": "SIMVASTATIN", "LANOXIN": "DIGOXIN"}

# DDInter-style knowledge for the fake retriever
KNOWN = {
    frozenset({"WARFARIN", "FLUCONAZOLE"}): ("major", ["Cytochrome P450 2C9"]),
    frozenset({"WARFARIN", "ASPIRIN"}): ("major", ["Prostaglandin G/H synthase 1"]),
    frozenset({"WARFARIN", "IBUPROFEN"}): ("major", []),
    frozenset({"SIMVASTATIN", "AMIODARONE"}): ("major", ["Cytochrome P450 3A4"]),
    frozenset({"DIGOXIN", "AMIODARONE"}): ("major", []),
    frozenset({"VALPROIC ACID", "LAMOTRIGINE"}): ("major", []),
    frozenset({"FLUCONAZOLE", "SIMVASTATIN"}): ("moderate", ["Cytochrome P450 3A4"]),
}
SEV = {"minor": "mild", "moderate": "moderate", "major": "severe"}


def make_vocab():
    return DrugVocab(DRUGS, BRANDS)


class FakeRetriever:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on or set()

    def get_evidence(self, a, b):
        self.calls.append((a, b))
        if frozenset({a, b}) in self.fail_on:
            raise RuntimeError("graph exploded")
        lvl, targets = KNOWN.get(frozenset({a, b}), (None, []))
        shared = [{"target_name": t, "target_id": f"CHEMBL{i}", "target_type": "SINGLE PROTEIN",
                   "drug_a_activity": "IC50 = 10 nM", "drug_b_activity": "IC50 = 20 nM"}
                  for i, t in enumerate(targets)]
        dd = ({"severity": lvl, "record_id_a": "DDInter1", "record_id_b": "DDInter2",
               "name_a": a, "name_b": b, "source_version": "DDInter 2.0"} if lvl else None)
        source = ("both" if shared and dd else "ddinter_only" if dd else
                  "chembl_only" if shared else "none")
        return {"drug_a": a, "drug_b": b, "shared_targets": shared,
                "ddinter_interaction": dd, "source": source, "provenance": {}}


class FakeReasoner:
    toolbox = None

    def reason(self, ev):
        dd = ev.get("ddinter_interaction")
        if dd:
            mech = (f"Both drugs act on {ev['shared_targets'][0]['target_name']}."
                    if ev["shared_targets"] else "DDInter records this pair; no mechanism claimed.")
            return SimpleNamespace(severity=SEV[dd["severity"]], severity_label="DDInter-reported",
                                   source=ev["source"], mechanism_summary=mech,
                                   mechanism_status="grounded" if ev["shared_targets"] else "not_applicable",
                                   tool_calls=[])
        return SimpleNamespace(severity="unknown", severity_label="Not applicable", source="none",
                               mechanism_summary="No evidence found. Not a safety guarantee.",
                               mechanism_status="not_applicable", tool_calls=[])


class FakePubMed:
    """titles=None -> one on-topic paper whose title names the searched drugs.
    titles=[...]  -> return exactly these titles (to test the relevance filter)."""

    def __init__(self, down=False, titles=None):
        self.down, self.titles = down, titles
        self.queries = []

    def search(self, query, max_results=3, raw_term=False):
        self.queries.append(query)
        if self.down:
            return {"ok": False, "query": query, "results": [], "error": "ConnectionError"}
        if self.titles is not None:
            res = [{"pmid": str(30000000 + i), "title": t, "journal": "J Test", "year": "2021"}
                   for i, t in enumerate(self.titles)]
        else:
            names = " and ".join(re.findall(r'"([a-z0-9 \-]+)"\[tiab\]', query)) or query
            res = [{"pmid": "11112222", "title": f"Interaction of {names}", "journal": "J Test", "year": "2020"}]
        return {"ok": True, "query": query, "error": "", "results": res}


class _Bound:
    def __init__(self, parent, kw):
        self.parent, self.kw = parent, kw

    def invoke(self, messages):
        return self.parent.respond(messages, self.kw)


class PolicyLLM:
    """Scriptable stand-in for GPT-4o-mini.

    check_pairs:   None = check every detected pair; N = only the first N (lazy agent)
    extra:         text appended to the final answer (to inject bad content)
    loop_forever:  keep requesting tools every turn
    """

    def __init__(self, check_pairs=None, extra="", loop_forever=False, use_pubmed=True):
        self.check_pairs, self.extra = check_pairs, extra
        self.loop_forever, self.use_pubmed = loop_forever, use_pubmed
        self.seen = []        # every message list the "model" received
        self.bound = []
        self.n = 0

    def bind_tools(self, tools, **kw):
        self.bound.append({"tools": [t.name for t in tools], **kw})
        return _Bound(self, kw)

    def invoke(self, messages):
        return self.respond(messages, {})

    def _call(self, name, **args):
        self.n += 1
        return {"name": name, "args": args, "id": f"call_{self.n}", "type": "tool_call"}

    def respond(self, messages, kw):
        self.seen.append(list(messages))
        last_h = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        since = messages[last_h + 1:]
        human = messages[last_h].content
        if kw.get("tool_choice") != "none":
            if self.loop_forever:
                return AIMessage(content="", tool_calls=[self._call("get_cyp_profile", drug_name="WARFARIN")])
            if not any(isinstance(m, ToolMessage) for m in since) and not human.startswith("[System]"):
                m = re.search(r"Drugs detected by the system: (.+?)\. Check every pair", human)
                drugs = [d.strip() for d in m.group(1).split(",")] if m else []
                pairs = list(itertools.combinations(drugs, 2))
                if self.check_pairs is not None:
                    pairs = pairs[:self.check_pairs]
                calls = [self._call("check_interaction", drug_a=a, drug_b=b) for a, b in pairs]
                if self.use_pubmed and pairs:
                    calls.append(self._call("search_pubmed", query=f"{pairs[0][0]} {pairs[0][1]} interaction"))
                if calls:
                    return AIMessage(content="", tool_calls=calls)
        tool_txt = [m.content for m in messages if isinstance(m, ToolMessage)]
        firsts = [t.split(".")[0] + "." for t in tool_txt if "severity=" in t or "no DDInter record" in t]
        pm = re.search(r"\[PMID:(\d+)\]", " ".join(tool_txt))
        ans = " ".join(firsts) or "I could not find evidence."
        if pm:
            ans += f" Supporting literature [PMID:{pm.group(1)}]."
        return AIMessage(content=(ans + " " + self.extra).strip())
