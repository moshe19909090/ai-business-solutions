"""Manifest-driven multilingual acceptance tests.

Every scenario in `tests/fixtures/multilingual/scenarios.toml` becomes one test, named by its
ID (``ML-23``). The scenario `status` decides what is expected:

- ``pass``: the scenario must pass.
- ``known_gap`` / ``pending_phase5``: strict xfail. A scenario that starts passing turns the run
  red (XPASS), which tells the QA owner to flip its status to ``pass``.

Expectations are never edited to make a test pass. A failing scenario is a defect for its
`fix_owner`. See the README next to the manifest for the case schema.
"""

import asyncio
import datetime as dt
import hashlib
import importlib
import json
import tomllib
import unicodedata
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import pytest

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.base import FakeExtractor
from bookkeeping_assistant.extraction.schema import (
    DocumentExtraction,
    ExtractionResult,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import (
    CsvValidationError,
    UploadedFile,
    ingest_documents,
    parse_transactions_csv,
)
from bookkeeping_assistant.matching import MatchingOutcome, match_transactions
from bookkeeping_assistant.models import BankTransaction
from bookkeeping_assistant.normalization import normalize_extraction, normalize_vendor
from bookkeeping_assistant.profiles import AccountProfile, CsvEncoding, DateOrder, RegionalFormat

MANIFEST: Final = Path(__file__).parent.parent / "fixtures" / "multilingual" / "scenarios.toml"
XFAIL_STATUSES: Final = frozenset({"known_gap", "pending_phase5"})
BIDI_CONTROLS: Final = frozenset(
    {
        "\u061c",
        "\u200e",
        "\u200f",
        *map(chr, range(0x202A, 0x202F)),
        *map(chr, range(0x2066, 0x206A)),
    }
)
FIELD_NAMES: Final = (
    "document_type",
    "vendor_name",
    "document_date",
    "total",
    "subtotal",
    "tax",
    "tip",
    "currency",
    "document_number",
)
BASE_FIELDS: Final[dict[str, str | None]] = {
    "document_type": "receipt",
    "vendor_name": "SAMPLE COFFEE",
    "document_date": "2026-03-02",
    "total": "12.40",
    "subtotal": None,
    "tax": None,
    "tip": None,
    "currency": "USD",
    "document_number": None,
}
DOC_SPEC_KEYS: Final = {
    "type": "document_type",
    "vendor": "vendor_name",
    "date": "document_date",
    "total": "total",
    "currency": "currency",
    "number": "document_number",
    "tax": "tax",
}

Case = dict[str, Any]


def load_manifest() -> list[dict[str, Any]]:
    data = tomllib.loads(MANIFEST.read_bytes().decode("utf-8"))
    scenarios: list[dict[str, Any]] = data["scenario"]
    return scenarios


# ----------------------------------------------------------------------------- builders


def _payload(fields: Mapping[str, str | None]) -> dict[str, Any]:
    return {
        name: None
        if fields[name] is None
        else {"value": fields[name], "source_text": fields[name], "page": 1}
        for name in FIELD_NAMES
    }


def _extraction_result(document_id: str, fields: Mapping[str, str | None]) -> ExtractionResult:
    return ExtractionResult(
        document_id=document_id,
        status=ExtractionStatus.OK,
        extraction=DocumentExtraction.model_validate(_payload(fields)),
        model="fake",
    )


def _doc_fields(spec: Mapping[str, Any], null_fields: list[str]) -> dict[str, str | None]:
    fields = dict(BASE_FIELDS)
    for key, name in DOC_SPEC_KEYS.items():
        if key in spec:
            fields[name] = spec[key]
    for name in null_fields:
        fields[name] = None
    return fields


def _config(case: Case, date_order: DateOrder) -> ReviewConfig:
    spec: dict[str, Any] = case.get("config", {})
    kwargs: dict[str, Any] = {
        "account": AccountProfile(currency=spec.get("account_currency", "USD")),
        "regional": RegionalFormat(date_order=date_order),
    }
    for name in ("missing_document_threshold", "high_severity_delta"):
        if name in spec:
            kwargs[name] = Decimal(spec[name])
    return ReviewConfig(**kwargs)


def _encode(case: Case) -> bytes:
    return str(case["csv"]).encode(case.get("codec", "utf-8"))


# ----------------------------------------------------------------------------- ops


def _op_csv(case: Case) -> None:
    date_order = DateOrder(case.get("date_order", "mdy"))
    encoding = CsvEncoding(case.get("declared", "utf-8"))
    data = _encode(case)
    if case["outcome"] == "error":
        with pytest.raises(CsvValidationError) as excinfo:
            parse_transactions_csv(data, date_order=date_order, encoding=encoding)
        issues = excinfo.value.issues
        if "error_column" in case:
            assert case["error_column"] in {i.column for i in issues}, issues
        if "error_message_contains_any" in case:
            text = " ".join(i.message for i in issues).lower()
            assert any(s.lower() in text for s in case["error_message_contains_any"]), text
        return
    parsed = parse_transactions_csv(data, date_order=date_order, encoding=encoding)
    rows = case["rows"]
    assert len(parsed.transactions) == len(rows)
    for transaction, expected in zip(parsed.transactions, rows, strict=True):
        assert transaction.posted_date.isoformat() == expected["date"]
        assert transaction.description == expected["description"]
        assert transaction.amount == Decimal(expected["amount"])
        for key in ("date", "description", "amount"):
            if f"raw_{key}" in expected:
                assert transaction.raw[key] == expected[f"raw_{key}"], key
    if case.get("no_bidi_in_description"):
        for transaction in parsed.transactions:
            assert not BIDI_CONTROLS & set(transaction.description)


def _op_normalize(case: Case) -> None:
    fields = dict(BASE_FIELDS)
    fields.update(case.get("fields", {}))
    for name in case.get("null_fields", []):
        fields[name] = None
    date_order = DateOrder(case.get("date_order", "mdy"))
    document = normalize_extraction(_extraction_result("doc-1", fields), date_order=date_order)
    issues = {i.value for i in document.issues}
    if "vendor" in case:
        assert document.vendor == case["vendor"]
    if case.get("vendor_key_nonempty"):
        assert document.vendor_normalized
    if "vendor_is_nfc_of_field" in case:
        original = fields[case["vendor_is_nfc_of_field"]]
        assert original is not None
        assert document.vendor == unicodedata.normalize("NFC", original)
    if case.get("vendor_keeps_niqqud"):
        assert document.vendor is not None
        assert any(unicodedata.category(c) == "Mn" for c in document.vendor)
    if "currency" in case:
        assert (document.currency or "") == case["currency"]
    if "total" in case:
        assert (str(document.total) if document.total is not None else "") == case["total"]
    if "document_date" in case:
        assert (document.document_date.isoformat() if document.document_date else "") == case[
            "document_date"
        ]
    if "document_type" in case:
        assert document.document_type.value == case["document_type"]
    if "issues_exact" in case:
        assert issues == set(case["issues_exact"])
    assert set(case.get("issues_include", [])) <= issues, issues
    assert not set(case.get("issues_exclude", [])) & issues, issues


def _op_vendor_keys(case: Case) -> None:
    values: list[str] = case["values"]
    keys = [normalize_vendor(v) for v in values]
    assert all(keys), keys
    if case["relation"] == "equal":
        assert len(set(keys)) == 1, keys
    else:
        assert len(set(keys)) == len(keys), keys


def _transactions(specs: list[dict[str, Any]]) -> list[BankTransaction]:
    return [
        BankTransaction(
            id=spec["id"],
            row_number=index,
            posted_date=dt.date.fromisoformat(spec["date"]),
            description=spec["description"],
            amount=Decimal(spec["amount"]),
            raw={},
        )
        for index, spec in enumerate(specs, start=1)
    ]


def _run_match(case: Case) -> MatchingOutcome:
    date_order = DateOrder(case.get("date_order", "mdy"))
    null_fields: list[str] = case.get("null_fields", [])
    documents = [
        normalize_extraction(
            _extraction_result(spec["label"], _doc_fields(spec, null_fields)),
            date_order=date_order,
        )
        for spec in case["documents"]
    ]
    return match_transactions(
        _transactions(case["transactions"]), documents, _config(case, date_order)
    )


def _op_match(case: Case) -> None:
    outcome = _run_match(case)
    results = {r.transaction_id: r for r in outcome.results}
    for expected in case.get("expect", []):
        result = results[expected["txn"]]
        status = result.status.value
        if "status" in expected:
            assert status == expected["status"], (expected, result)
        if "status_not" in expected:
            assert status != expected["status_not"], (expected, result)
        if "status_in" in expected:
            assert status in expected["status_in"], (expected, result)
        if "document" in expected:
            assert result.document_id == expected["document"]
    for expected in case.get("candidate_assumptions", []):
        candidates = [
            c for c in results[expected["txn"]].candidates if c.document_id == expected["document"]
        ]
        assert candidates, f"no candidate for {expected}"
        found = {a.value for a in candidates[0].assumptions}
        assert set(expected.get("include", [])) <= found, found
        assert not set(expected.get("exclude", [])) & found, found
    excluded = {e.document_id: {r.value for r in e.reasons} for e in outcome.excluded_documents}
    for expected in case.get("excluded", []):
        assert excluded.get(expected["document"]) == set(expected["reasons"]), excluded
    for label in case.get("not_excluded", []):
        assert label not in excluded


def _build_report(case: Case) -> Any:
    """Run CSV bytes through the full pipeline. `review` is imported here, never at module level."""
    review = importlib.import_module("bookkeeping_assistant.review")
    date_order = DateOrder(case.get("date_order", "mdy"))
    parsed = parse_transactions_csv(_encode(case), date_order=date_order)
    null_fields: list[str] = case.get("null_fields", [])
    uploads: list[UploadedFile] = []
    fixtures: dict[str, str] = {}
    for spec in case["documents"]:
        content = f"%PDF-1.4\n% SYNTHETIC TEST FIXTURE - {spec['label']}\n".encode("ascii")
        uploads.append(UploadedFile(filename=f"{spec['label']}.pdf", content=content))
        fixtures[hashlib.sha256(content).hexdigest()] = json.dumps(
            _payload(_doc_fields(spec, null_fields)), ensure_ascii=False
        )
    ingested = ingest_documents(uploads)
    extractor = FakeExtractor(fixtures)

    async def extract_all() -> list[ExtractionResult]:
        return [await extractor.extract(d) for d in ingested.documents]

    extractions = asyncio.run(extract_all())
    report = review.build_review_report(
        parsed,
        [d.metadata for d in ingested.documents],
        ingested.duplicates,
        extractions,
        _config(case, date_order),
        report_id="R-ACCEPTANCE",
        generated_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )
    report_labels = {
        d.metadata.id: d.metadata.filename.removesuffix(".pdf") for d in ingested.documents
    }
    return report, report_labels


def _finding_view(finding: Any, labels: Mapping[str, str]) -> dict[str, Any]:
    return {
        "type": finding.type.value,
        "severity": finding.severity.value,
        "transactions": list(finding.transaction_ids),
        "documents": sorted(labels[d] for d in finding.document_ids),
        "hints": sorted(h.value for h in finding.hints),
    }


def _op_report(case: Case) -> None:
    report, labels = _build_report(case)
    if "expect_findings" in case:
        expected = [{**e, "hints": sorted(e["hints"])} for e in case["expect_findings"]]
        actual = [_finding_view(f, labels) for f in report.findings]
        assert actual == expected
    payload: str = report.model_dump_json()
    json.loads(payload)
    for text in case.get("json_contains", []):
        assert text in payload, text
    if "json_contains" in case:
        assert "\\u05" not in payload, "Hebrew must not be \\u-escaped in report JSON"
    for text in case.get("evidence_contains", []):
        haystack = [
            part
            for f in report.findings
            for e in f.evidence
            for part in (e.value, e.raw_value, e.quote)
            if part
        ]
        assert any(text in part for part in haystack), text
    for text in case.get("hygiene_strings", []):
        for finding in report.findings:
            assert all(text not in v for v in finding.params.values())
            assert text not in finding.title
            assert text not in finding.explanation


OPS: Final[dict[str, Callable[[Case], None]]] = {
    "csv": _op_csv,
    "normalize": _op_normalize,
    "vendor_keys": _op_vendor_keys,
    "match": _op_match,
    "report": _op_report,
}


def _params() -> list[Any]:
    params = []
    for scenario in load_manifest():
        marks = []
        if scenario["status"] in XFAIL_STATUSES:
            reason = f"{scenario['status']} ({scenario['fix_owner']}): {scenario['title']}"
            raises = (
                ModuleNotFoundError
                if scenario["status"] == "pending_phase5"
                else (AssertionError, CsvValidationError, NotImplementedError)
            )
            marks.append(pytest.mark.xfail(strict=True, reason=reason, raises=raises))
        params.append(pytest.param(scenario, id=scenario["id"], marks=marks))
    return params


@pytest.mark.parametrize("scenario", _params())
def test_scenario(scenario: dict[str, Any]) -> None:
    for index, case in enumerate(scenario["cases"], start=1):
        try:
            OPS[case["op"]](case)
        except BaseException as exc:
            exc.add_note(f"{scenario['id']} case {index} ({case['op']}): {case.get('note', '')}")
            raise


NEGATIVE_CONTROL_SCENARIOS: Final = ("ML-23", "ML-24", "ML-25", "ML-28")


def _negative_cases() -> list[tuple[str, Case]]:
    """Match cases of the negative-control scenarios whose expectation is "not MATCHED"."""
    found = []
    for scenario in load_manifest():
        if scenario["id"] not in NEGATIVE_CONTROL_SCENARIOS:
            continue
        for case in scenario["cases"]:
            if case["op"] == "match" and all(e.get("status") != "matched" for e in case["expect"]):
                found.append((scenario["id"], case))
    return found


def test_zero_false_matched_across_all_negative_controls() -> None:
    controls = _negative_cases()
    assert len(controls) >= 15, "negative controls were removed from the manifest"
    assert {scenario_id for scenario_id, _ in controls} == set(NEGATIVE_CONTROL_SCENARIOS)
    false_matches = [
        (scenario_id, result.transaction_id)
        for scenario_id, case in controls
        for result in _run_match(case).results
        if result.status.value == "matched"
    ]
    assert false_matches == []
