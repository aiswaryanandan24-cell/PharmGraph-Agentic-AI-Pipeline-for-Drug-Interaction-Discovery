"""Tests for the PharmGraph MCP server (offline: no LLM, no PubMed, no network)."""
import asyncio
import os

import pytest

os.environ.pop("OPENAI_API_KEY", None)          # evidence-only mode, no API calls
os.environ["PHARMGRAPH_PUBMED"] = "0"

mcp = pytest.importorskip("mcp")
import mcp_server as srv  # noqa: E402


def test_tools_are_registered():
    tools = asyncio.run(srv.server.list_tools())
    names = {t.name for t in tools}
    assert {"resolve_drug", "check_interaction", "check_drug_list",
            "check_drugbank_pair", "get_drugbank_cyp_interactions"} <= names
    assert "search_pubmed" not in names              # disabled by PHARMGRAPH_PUBMED=0


def test_brand_name_resolves():
    assert "WARFARIN" in srv.resolve_drug("Coumadin")


def test_severity_comes_from_ddinter():
    out = srv.check_interaction("warfarin", "diflucan")   # brand name for fluconazole
    assert "FLUCONAZOLE + WARFARIN" in out
    assert "DDInter-reported" in out and "level=major" in out


def test_patient_name_is_scrubbed_server_side():
    out = srv.check_interaction("John Smith", "aspirin")
    assert "John" not in out and "Smith" not in out
    assert "[NAME]" in out


def test_drug_list_checks_every_pair():
    out = srv.check_drug_list(["Coumadin", "aspirin", "haloperidol", "metoclopramide"])
    assert "Checked 6 pair(s)" in out
    assert out.count("\n- ") == 6


def test_drug_list_is_capped():
    out = srv.check_drug_list(["warfarin", "aspirin", "haloperidol", "metoclopramide",
                               "tamsulosin", "prazosin", "ibuprofen", "simvastatin"])
    assert "Only the first 6 drugs were checked" in out
    assert "Checked 15 pair(s)" in out


def test_every_result_carries_disclaimer():
    for out in (srv.resolve_drug("aspirin"), srv.check_interaction("aspirin", "warfarin"),
                srv.check_drug_list(["aspirin", "warfarin"])):
        assert "not evidence of safety" in out


def test_input_length_is_limited():
    long = "a" * 5000
    assert len(srv._clean(long)) <= srv.MAX_INPUT_CHARS


def test_report_tool_is_registered():
    names = {t.name for t in asyncio.run(srv.server.list_tools())}
    assert "generate_report" in names


def test_report_uses_agent4_layout_and_ddinter_severity():
    out = srv.generate_report(["Coumadin", "Diflucan"])
    assert "### PharmGraph Drug Interaction Report" in out
    for section in ("## Summary", "## Mechanism of Interaction",
                    "## Clinical Significance", "## Confidence & Limitations"):
        assert section in out
    assert "## Recommendation" not in out                 # no treatment advice
    assert "Coumadin → WARFARIN" in out
    assert "rates this pair **major**" in out
    assert "not evidence of safety" in out


def test_report_covers_every_pair():
    out = srv.generate_report(["warfarin", "aspirin", "haloperidol"])
    assert "**Pairs checked:** 3" in out
    assert out.count("\n**") >= 3                          # one mechanism block per pair


def test_report_no_evidence_is_not_called_safe():
    out = srv.generate_report(["Advil", "Tylenol"])
    assert "ACETAMINOPHEN + IBUPROFEN" in out
    assert "No clinical severity was found for: ACETAMINOPHEN + IBUPROFEN" in out
    assert "is safe" not in out.replace("not evidence that the combination is safe", "")


def test_report_scrubs_patient_name():
    out = srv.generate_report(["warfarin", "aspirin"], patient_label="John Smith")
    assert "John" not in out and "Smith" not in out


def test_report_needs_two_drugs():
    assert "at least two drugs" in srv.generate_report(["warfarin"])


def test_about_resource_reports_sources():
    text = srv.about()
    assert "ChEMBL 37" in text and "DDInter 2.0" in text
