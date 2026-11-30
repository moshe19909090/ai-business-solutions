"""Hebrew golden end to end: CSV bytes -> ingestion -> FakeExtractor -> review report.

Profile: USD account, MDY dates (the golden has one deliberately ambiguous date, 07/06/2026).
Covers all seven rules in a Hebrew context, hard negative controls (סופר ניסוי vs סופר דוגמה,
פארם לניסוי vs פארם לדוגמה, a mixed-script DEAL pair), a transliteration pair, an ILS document
on a USD account, a niqqud duplicate, Arabic and Russian preservation rows, and a U+202E row.

The expected findings are hand-written in `fixtures/golden/hebrew/expected_findings.json`
from docs/contracts.md. They are not generated from the code under test.

These tests need `bookkeeping_assistant.review` (Agent A). Until it is integrated they are
strict xfails, so the lead flips them by deleting `REVIEW_PENDING` at integration time.
"""

import asyncio
import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import random
import unicodedata
from pathlib import Path
from typing import Any, Final

import pytest

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.base import FakeExtractor
from bookkeeping_assistant.ingestion import UploadedFile, ingest_documents, parse_transactions_csv

GOLDEN: Final = Path(__file__).parent.parent / "fixtures" / "golden" / "hebrew"
REVIEW_PENDING: Final = (
    "pending_phase5: bookkeeping_assistant.review (Agent A) is not on this branch yet;"
    " the lead removes this mark at integration"
)
pending = pytest.mark.xfail(strict=True, reason=REVIEW_PENDING, raises=ModuleNotFoundError)

View = dict[str, Any]


def run_pipeline(
    csv_bytes: bytes, uploads: list[tuple[str, bytes]], extractions: dict[str, str]
) -> tuple[Any, dict[str, str]]:
    review = importlib.import_module("bookkeeping_assistant.review")
    parsed = parse_transactions_csv(csv_bytes)
    ingested = ingest_documents([UploadedFile(filename=n, content=c) for n, c in uploads])
    extractor = FakeExtractor(extractions)

    async def extract_all() -> list[Any]:
        return [await extractor.extract(d) for d in ingested.documents]

    report = review.build_review_report(
        parsed,
        [d.metadata for d in ingested.documents],
        ingested.duplicates,
        asyncio.run(extract_all()),
        ReviewConfig(),
        report_id="R-GOLDEN",
        generated_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )
    labels = {d.metadata.id: d.metadata.filename.split("-")[0] for d in ingested.documents}
    return report, labels


def load_inputs(golden: Path) -> tuple[bytes, list[tuple[str, bytes]], dict[str, str]]:
    csv_bytes = (golden / "transactions.csv").read_bytes()
    uploads = [(p.name, p.read_bytes()) for p in sorted((golden / "documents").iterdir())]
    extractions = {
        p.name.removesuffix(".json"): p.read_text(encoding="utf-8")
        for p in sorted((golden / "extractions").iterdir())
    }
    return csv_bytes, uploads, extractions


def views(report: Any, labels: dict[str, str]) -> list[View]:
    return [
        {
            "type": f.type.value,
            "message": f.message.value,
            "severity": f.severity.value,
            "transactions": list(f.transaction_ids),
            "documents": sorted(labels[d] for d in f.document_ids),
            "hints": sorted(h.value for h in f.hints),
        }
        for f in report.findings
    ]


def assert_matches_expected(actual: list[View], expected: list[View]) -> None:
    assert len(actual) == len(expected), (len(actual), len(expected))
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        for key in ("type", "message", "severity", "transactions", "documents"):
            assert got[key] == want[key], (index, key, got, want)
        required = set(want["hints"])
        allowed = required | set(want.get("hints_may_include", []))
        assert required <= set(got["hints"]) <= allowed, (index, got, want)


def canonical(items: list[View]) -> list[str]:
    return sorted(json.dumps(i, sort_keys=True, ensure_ascii=False) for i in items)


def expected_findings() -> list[View]:
    data: list[View] = json.loads((GOLDEN / "expected_findings.json").read_text("utf-8"))
    return data


@pending
def test_hebrew_golden_findings_match_hand_written_expectations() -> None:
    report, labels = run_pipeline(*load_inputs(GOLDEN))
    assert_matches_expected(views(report, labels), expected_findings())


@pending
def test_hebrew_golden_is_identical_on_shuffled_input() -> None:
    csv_bytes, uploads, extractions = load_inputs(GOLDEN)
    base_report, base_labels = run_pipeline(csv_bytes, uploads, extractions)

    lines = csv_bytes.decode("utf-8").splitlines()
    rows = lines[1:]
    random.Random(7).shuffle(rows)
    shuffled_csv = "\n".join([lines[0], *rows, ""]).encode("utf-8")
    shuffled_uploads = list(reversed(uploads))
    report, _ = run_pipeline(shuffled_csv, shuffled_uploads, extractions)

    # Reversed uploads make ingestion keep the other copy of a duplicate as the original, so
    # file names differ. Document IDs are content hashes and stay the same: label by the base run.
    assert canonical(views(report, base_labels)) == canonical(views(base_report, base_labels))
    assert {f.id for f in report.findings} == {f.id for f in base_report.findings}


def test_hebrew_golden_inputs_are_consistent() -> None:
    """Runs now (no review module needed): every extraction belongs to an uploaded document."""
    _, uploads, extractions = load_inputs(GOLDEN)
    shas = {hashlib.sha256(content).hexdigest() for _, content in uploads}
    assert set(extractions) <= shas
    assert (GOLDEN / "transactions.csv").is_file()


def _noisy_csv(csv_bytes: bytes) -> bytes:
    """NFD descriptions, plus RLM/LRM marks in text, date and amount cells."""
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"), newline="")))
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(rows[0])
    for date, description, amount, txn_id in rows[1:]:
        noisy = "\u200f" + unicodedata.normalize("NFD", description) + "\u200e"
        writer.writerow([date + "\u200e", noisy, "\u200f" + amount, txn_id])
    return out.getvalue().encode("utf-8")


def _noisy_extraction(text: str) -> str:
    data = json.loads(text)
    for name, field in data.items():
        if field is None:
            continue
        value = unicodedata.normalize("NFD", field["value"])
        field["value"] = "\u200f" + value if name == "vendor_name" else value + "\u200e"
    return json.dumps(data, ensure_ascii=False)


@pending
def test_hebrew_golden_with_nfd_and_bidi_marks_gives_the_same_findings() -> None:
    csv_bytes, uploads, extractions = load_inputs(GOLDEN)
    noisy_csv = _noisy_csv(csv_bytes)
    noisy_extractions = {k: _noisy_extraction(v) for k, v in extractions.items()}
    # Guard against a vacuous copy: NFD must really have decomposed something (CAF\u00c9).
    assert "E\u0301" in noisy_csv.decode("utf-8")
    assert any("E\u0301" in v or "e\u0301" in v for v in noisy_extractions.values())
    assert "\u200f" in noisy_csv.decode("utf-8")
    report, labels = run_pipeline(noisy_csv, uploads, noisy_extractions)
    assert_matches_expected(views(report, labels), expected_findings())


@pending
def test_hebrew_golden_report_json_keeps_hebrew_and_bidi_safe_evidence() -> None:
    report, _ = run_pipeline(*load_inputs(GOLDEN))
    payload = report.model_dump_json()
    assert "סופר דוגמה" in payload
    for text in ("مخبز التجربة", "Магазин Пример"):
        assert text in payload, text
    assert "\\u05" not in payload, "Hebrew must not be \\u-escaped in report JSON"
    evidence = [
        e
        for f in report.findings
        for e in f.evidence
        if e.field.value == "transaction.description" and e.raw_value and "\u202e" in e.raw_value
    ]
    assert evidence, "the U+202E row must appear as evidence with a verbatim raw_value"
    assert all("\u202e" not in e.value for e in evidence)
    for finding in report.findings:
        for text in ("סופר", "פארם", "מאפיית", "SAMPLE"):
            assert text not in finding.title
            assert text not in finding.explanation
            assert all(text not in v for v in finding.params.values())
