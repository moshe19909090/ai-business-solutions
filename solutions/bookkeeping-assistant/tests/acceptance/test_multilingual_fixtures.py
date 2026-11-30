"""Integrity checks for the multilingual manifest and the golden fixtures."""

import hashlib
import json
import tomllib
import unicodedata
from pathlib import Path
from typing import Any, Final

import pytest

from bookkeeping_assistant.extraction.schema import DocumentExtraction

FIXTURES: Final = Path(__file__).parent.parent / "fixtures"
MANIFEST: Final = FIXTURES / "multilingual" / "scenarios.toml"
GOLDEN_DIRS: Final = (FIXTURES / "golden" / "english", FIXTURES / "golden" / "hebrew")
EXPECTED_IDS: Final = [f"ML-{n:02d}" for n in range(1, 31)] + ["ML-26b"]
LAYERS: Final = {"ingestion", "normalization", "matching", "report"}
SUPPORT_LEVELS: Final = {"supported", "preservation_only", "contract"}
STATUSES: Final = {"pass", "known_gap", "pending_phase5"}
OPS: Final = {"csv", "normalize", "vendor_keys", "match", "report"}


def scenarios() -> list[dict[str, Any]]:
    data = tomllib.loads(MANIFEST.read_bytes().decode("utf-8"))
    result: list[dict[str, Any]] = data["scenario"]
    return result


def test_manifest_has_no_raw_invisible_characters() -> None:
    raw = MANIFEST.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    invisible = sorted({f"U+{ord(c):04X}" for c in text if unicodedata.category(c) == "Cf"})
    assert not invisible, f"write invisible characters as \\u escapes: {invisible}"


def test_manifest_scenario_ids_and_fields_are_valid() -> None:
    items = scenarios()
    assert sorted(s["id"] for s in items) == sorted(EXPECTED_IDS)
    assert len({s["id"] for s in items}) == len(items)
    for scenario in items:
        assert scenario["layer"] in LAYERS, scenario["id"]
        assert scenario["support_level"] in SUPPORT_LEVELS, scenario["id"]
        assert scenario["status"] in STATUSES, scenario["id"]
        assert scenario["fix_owner"], scenario["id"]
        assert scenario["title"], scenario["id"]
        assert scenario["cases"], scenario["id"]
        assert all(case["op"] in OPS for case in scenario["cases"]), scenario["id"]
        if scenario["status"] == "pass":
            assert scenario["fix_owner"] == "none", scenario["id"]


def test_nfd_tagged_inputs_are_really_not_nfc() -> None:
    tagged = 0
    for scenario in scenarios():
        for case in scenario["cases"]:
            for index in case.get("nfd_indexes", []):
                value = case["values"][index]
                assert not unicodedata.is_normalized("NFC", value), (scenario["id"], index)
                tagged += 1
            for name in case.get("nfd_fields", []):
                assert not unicodedata.is_normalized("NFC", case["fields"][name])
                tagged += 1
    assert tagged > 0, "the manifest must contain at least one NFD-tagged input"


@pytest.mark.parametrize("golden", GOLDEN_DIRS, ids=lambda p: p.name)
def test_golden_extractions_are_named_by_the_sha256_of_a_document(golden: Path) -> None:
    document_shas = {
        hashlib.sha256(p.read_bytes()).hexdigest() for p in (golden / "documents").iterdir()
    }
    names = [p.name for p in (golden / "extractions").iterdir()]
    assert names
    for name in names:
        assert len(name) == 69, name
        assert name.endswith(".json"), name
        assert name.removesuffix(".json") in document_shas, name
        assert name == name.lower()


@pytest.mark.parametrize("golden", GOLDEN_DIRS, ids=lambda p: p.name)
def test_golden_files_are_utf8_without_bom_and_documents_are_ascii(golden: Path) -> None:
    for path in [
        golden / "transactions.csv",
        golden / "expected_findings.json",
        *(golden / "extractions").iterdir(),
    ]:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), path.name
        raw.decode("utf-8")
        if path.suffix == ".json":
            json.loads(raw)
    for path in (golden / "documents").iterdir():
        content = path.read_bytes()
        assert content.isascii(), path.name
        assert content.startswith(b"%PDF-"), path.name


def _cf_chars(text: str) -> list[str]:
    return [f"U+{ord(c):04X}" for c in text if unicodedata.category(c) == "Cf"]


@pytest.mark.parametrize("golden", GOLDEN_DIRS, ids=lambda p: p.name)
def test_golden_json_has_no_invisible_characters(golden: Path) -> None:
    for path in [golden / "expected_findings.json", *(golden / "extractions").iterdir()]:
        assert not _cf_chars(path.read_text("utf-8")), path.name


@pytest.mark.parametrize("golden", GOLDEN_DIRS, ids=lambda p: p.name)
def test_golden_extractions_are_valid_extraction_schema(golden: Path) -> None:
    for path in (golden / "extractions").iterdir():
        DocumentExtraction.model_validate_json(path.read_bytes())


def test_english_golden_csv_has_no_invisible_characters() -> None:
    assert not _cf_chars((GOLDEN_DIRS[0] / "transactions.csv").read_text("utf-8"))


def test_hebrew_golden_csv_has_exactly_one_invisible_character_on_the_h16_row() -> None:
    lines = (GOLDEN_DIRS[1] / "transactions.csv").read_text("utf-8").splitlines()
    assert _cf_chars("\n".join(lines)) == ["U+202E"]
    (row,) = [line for line in lines if line.endswith(",H16")]
    assert row.split(",")[1].startswith("\u202e")


@pytest.mark.parametrize("golden", GOLDEN_DIRS, ids=lambda p: p.name)
def test_golden_expected_findings_reference_known_rows_and_documents(golden: Path) -> None:
    ids = {
        line.rsplit(",", 1)[1]
        for line in (golden / "transactions.csv").read_text("utf-8").splitlines()[1:]
    }
    labels = {p.name.split("-")[0] for p in (golden / "documents").iterdir()}
    expected = json.loads((golden / "expected_findings.json").read_text("utf-8"))
    assert expected
    for finding in expected:
        assert set(finding["transactions"]) <= ids, finding
        assert set(finding["documents"]) <= labels, finding
        assert finding["transactions"] or finding["documents"], finding
