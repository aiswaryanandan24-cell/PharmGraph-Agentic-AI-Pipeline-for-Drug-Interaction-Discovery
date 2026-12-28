"""
PubMed search tool  [NEW: Assistant, added Nov 2026]

Uses NCBI's free E-utilities API (no key needed for light use):
  esearch -> PubMed IDs for a query,  esummary -> title, journal, year.

Design choices worth knowing for an interview:
  * Returns titles and IDs only, never abstracts: keeps prompts small and limits
    how much untrusted outside text reaches the model (prompt-injection surface).
  * Queries are re-checked for patient identifiers before leaving the machine
    (defence in depth: the model only ever saw redacted text, but we check anyway).
  * Network failures never crash the assistant: the tool reports "unavailable".
  * Respects NCBI's rate limit (max 3 requests/second without a key) and caches.
  * The PMIDs returned here are the ONLY ones the output guard lets through, so
    the model cannot cite a paper it never retrieved.
"""

import re
import time
from typing import Dict, List

import requests

from agents.guardrails import redact_phi

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
MAX_RESULTS = 5


class PubMedClient:
    def __init__(self, timeout: float = 8.0, min_interval: float = 0.4, session=None):
        self.timeout = timeout
        self.min_interval = min_interval
        self.session = session or requests.Session()
        self._last = 0.0
        self._cache: Dict[str, dict] = {}

    def _get(self, endpoint: str, params: dict) -> dict:
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        r = self.session.get(EUTILS + endpoint, params={**params, "retmode": "json",
                                                         "tool": "pharmgraph"},
                             timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def clean_query(query: str) -> str:
        q, _ = redact_phi(query or "")
        q = re.sub(r"\[[A-Z0-9 +]+\]", " ", q)           # drop [NAME]-style placeholders
        q = re.sub(r"[^\w\s\-\+\"()]", " ", q)
        return re.sub(r"\s+", " ", q).strip()[:200]

    @staticmethod
    def interaction_term(drug_a: str, drug_b: str, strict: bool = True) -> str:
        """Built by code from validated drug names (never from user text): both drugs in
        title/abstract, plus interaction words or the MeSH heading 'Drug Interactions'."""
        a, b = (re.sub(r"[^A-Za-z0-9 \-]", "", d).lower() for d in (drug_a, drug_b))
        term = f'("{a}"[tiab] AND "{b}"[tiab])'
        if strict:
            term += (' AND (interact*[tiab] OR "drug interactions"[mesh] OR coadministration[tiab]'
                     ' OR co-administration[tiab] OR concomitant[tiab])')
        return term

    def search(self, query: str, max_results: int = MAX_RESULTS, raw_term: bool = False) -> dict:
        """raw_term=True: `query` is a PubMed term built by interaction_term(); skip cleaning."""
        q = query.strip()[:400] if raw_term else self.clean_query(query)
        n = max(1, min(int(max_results or MAX_RESULTS), MAX_RESULTS))
        if not q:
            return {"ok": False, "query": q, "results": [], "error": "empty query"}
        key = f"{q}|{n}"
        if key in self._cache:
            return self._cache[key]
        try:
            ids = self._get("esearch.fcgi", {"db": "pubmed", "term": q, "retmax": n,
                                             "sort": "relevance"})["esearchresult"].get("idlist", [])
            results: List[dict] = []
            if ids:
                summ = self._get("esummary.fcgi", {"db": "pubmed", "id": ",".join(ids)})["result"]
                for pmid in ids:
                    d = summ.get(pmid, {})
                    results.append({"pmid": pmid, "title": (d.get("title") or "").strip(),
                                    "journal": d.get("fulljournalname") or d.get("source", ""),
                                    "year": (d.get("pubdate") or "")[:4]})
            out = {"ok": True, "query": q, "results": results, "error": ""}
        except Exception as e:  # network down, timeout, bad JSON: degrade, don't crash
            out = {"ok": False, "query": q, "results": [], "error": type(e).__name__}
        self._cache[key] = out
        return out
