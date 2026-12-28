"""
DrugBank CYP Induction/Inhibition Tool
=======================================
Closes the KG gap for pharmacokinetic interactions that ChEMBL misses:
  - CYP enzyme induction  (e.g. Phenobarbital induces CYP3A4)
  - CYP enzyme inhibition (e.g. Atazanavir inhibits CYP3A4)
  - Transporter interactions (P-gp, BCRP, OATP)

Data source: DrugBank Open Data (drugbank_open_structures.csv + drug-drug-interactions.csv)
  Download free at: https://go.drugbank.com/releases/latest#open-data
  Place files in:   data/drugbank_interactions.csv

If the file is absent the tool degrades gracefully — it returns a "not available"
message so the pipeline never crashes.

CSV format expected (DrugBank open DDI export):
  Drug1_name, Drug2_name, description
  e.g. "Atazanavir","Prednisolone","The metabolism of Prednisolone can be decreased
        when combined with Atazanavir."

Usage in LangChain agent:
  from agents.drugbank_tool import make_drugbank_tool
  tools = make_kg_tools(toolbox) + make_drugbank_tool()
"""

import csv
import os
import re
from functools import lru_cache
from langchain_core.tools import tool

DRUGBANK_CSV = os.path.join(
    os.path.dirname(__file__), "..", "data", "drugbank_interactions.csv"
)

# CYP keywords to detect pharmacokinetic mechanism in description
_CYP_KEYWORDS = re.compile(
    r"CYP\d[A-Z0-9]+|cytochrome\s+P450|metabolism|metabolized|"
    r"inducer|inhibitor|induction|inhibition|substrate",
    re.IGNORECASE,
)

_TRANSPORTER_KEYWORDS = re.compile(
    r"P-glycoprotein|P-gp|BCRP|OATP|MDR1|transporter|efflux|uptake",
    re.IGNORECASE,
)


class DrugBankClient:
    """
    Thin wrapper around the DrugBank open DDI CSV.
    Builds two indexes on first load:
      _by_drug[drug_name_lower] = list of (partner, description) tuples
    """

    def __init__(self, csv_path: str = DRUGBANK_CSV):
        self._path = csv_path
        self._available = False
        self._by_drug: dict[str, list[tuple[str, str]]] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self._path):
            return  # degrade gracefully
        try:
            with open(self._path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                # DrugBank open DDI CSV columns:
                # Drug1 (or drug1_name), Drug2 (or drug2_name), description
                # Normalise column names
                for row in reader:
                    keys = list(row.keys())
                    # find drug name columns flexibly
                    d1_key = next((k for k in keys if "drug1" in k.lower() or k.lower() == "drug_a"), None)
                    d2_key = next((k for k in keys if "drug2" in k.lower() or k.lower() == "drug_b"), None)
                    desc_key = next((k for k in keys if "descri" in k.lower()), None)
                    if not d1_key or not d2_key:
                        continue
                    d1 = row[d1_key].strip()
                    d2 = row[d2_key].strip()
                    desc = row[desc_key].strip() if desc_key else ""
                    self._by_drug.setdefault(d1.lower(), []).append((d2, desc))
                    self._by_drug.setdefault(d2.lower(), []).append((d1, desc))
            self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def get_cyp_interactions(self, drug_name: str) -> dict:
        """
        Return all DrugBank DDI records for drug_name where the description
        mentions CYP enzymes, metabolism induction/inhibition, or transporters.
        """
        if not self._available:
            return {
                "text": (
                    f"DrugBank data not available. To enable this tool, download "
                    f"the DrugBank open DDI CSV from https://go.drugbank.com/releases/latest#open-data "
                    f"and place it at data/drugbank_interactions.csv"
                ),
                "interactions": [],
                "available": False,
            }

        key = drug_name.strip().lower()
        records = self._by_drug.get(key, [])

        # Filter to PK-relevant records only
        pk_records = [
            (partner, desc)
            for partner, desc in records
            if _CYP_KEYWORDS.search(desc) or _TRANSPORTER_KEYWORDS.search(desc)
        ]

        if not pk_records:
            return {
                "text": f"No CYP/transporter interactions found in DrugBank for {drug_name}.",
                "interactions": [],
                "available": True,
            }

        lines = [
            f"DrugBank CYP/transporter interactions for {drug_name} "
            f"({len(pk_records)} pharmacokinetic records):"
        ]
        for partner, desc in pk_records[:20]:      # cap at 20 to avoid prompt overflow
            # Shorten description to first sentence
            sentence = desc.split(".")[0].strip() + "."
            lines.append(f"- {partner}: {sentence}")

        return {
            "text": "\n".join(lines),
            "interactions": [{"partner": p, "description": d} for p, d in pk_records],
            "available": True,
        }

    def check_pair(self, drug_a: str, drug_b: str) -> dict:
        """
        Look up a specific drug pair in DrugBank.
        Returns the description if found, else a not-found message.
        """
        if not self._available:
            return {
                "text": "DrugBank data not available.",
                "found": False,
                "available": False,
            }

        key_a = drug_a.strip().lower()
        key_b = drug_b.strip().lower()

        # Search drug_a's records for drug_b as partner
        for partner, desc in self._by_drug.get(key_a, []):
            if partner.lower() == key_b:
                return {
                    "text": f"DrugBank: {drug_a} + {drug_b} — {desc}",
                    "found": True,
                    "available": True,
                    "description": desc,
                }

        return {
            "text": f"DrugBank: no direct DDI record for {drug_a} + {drug_b}.",
            "found": False,
            "available": True,
        }


# Module-level singleton — loaded once, shared across all tool calls
_client: DrugBankClient | None = None


def _get_client() -> DrugBankClient:
    global _client
    if _client is None:
        _client = DrugBankClient()
    return _client


def make_drugbank_tool():
    """
    Returns LangChain @tool wrappers for the DrugBank CYP/transporter tool.
    Add to the tool list alongside make_kg_tools():
        tools = make_kg_tools(toolbox) + make_drugbank_tool()
    """
    client = _get_client()

    @tool
    def get_drugbank_cyp_interactions(drug_name: str) -> str:
        """Look up CYP enzyme induction/inhibition and transporter interactions
        for a drug in DrugBank. Use this when get_cyp_profile returns nothing or
        when ChEMBL has no CYP data — DrugBank covers pharmacokinetic interactions
        that ChEMBL binding assays do not capture (e.g. CYP3A4 induction by
        barbiturates, CYP3A4 inhibition by HIV protease inhibitors, P-gp efflux).
        Always call this for pairs where shared ChEMBL targets are absent or weak."""
        return client.get_cyp_interactions(drug_name)["text"]

    @tool
    def check_drugbank_pair(drug_a: str, drug_b: str) -> str:
        """Check if DrugBank has a direct drug-drug interaction record for this
        specific pair. Returns the clinical description if found. Use this as a
        fast lookup before reasoning from CYP profiles."""
        return client.check_pair(drug_a, drug_b)["text"]

    return [get_drugbank_cyp_interactions, check_drugbank_pair]
