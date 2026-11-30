import datetime as dt
import hashlib
import random
from decimal import ROUND_DOWN, Context, Decimal, localcontext

import pytest
from pydantic import ValidationError

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.schema import (
    DocumentExtraction,
    ExtractedField,
    ExtractionErrorCode,
    ExtractionResult,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import DuplicateUpload, ParsedTransactions
from bookkeeping_assistant.messages import Locale, render
from bookkeeping_assistant.models import (
    BankTransaction,
    FindingType,
    MediaType,
    Severity,
    SourceDocument,
)
from bookkeeping_assistant.profiles import AccountProfile, DateOrder, RegionalFormat
from bookkeeping_assistant.review import (
    REPORT_SCHEMA_VERSION,
    ReviewReport,
    build_review_report,
)

NOW = dt.datetime(2026, 4, 1, 12, 0, tzinfo=dt.UTC)
CONFIG = ReviewConfig()
HEBREW_DESCRIPTION = "קפה שחר תל אביב"


def source(label: str) -> SourceDocument:
    digest = hashlib.sha256(label.encode()).hexdigest()
    return SourceDocument(
        id=digest[:16],
        filename=f"{label}.pdf",
        media_type=MediaType.PDF,
        size_bytes=10,
        sha256=digest,
    )


def txn(number: int, amount: str, description: str, posted: dt.date) -> BankTransaction:
    return BankTransaction(
        id=f"t{number}",
        row_number=number + 1,
        posted_date=posted,
        description=description,
        amount=Decimal(amount),
        raw={"date": posted.isoformat(), "description": description, "amount": amount},
    )


def field(value: str | None) -> ExtractedField | None:
    return None if value is None else ExtractedField(value=value, source_text=value, page=1)


def extraction(
    label: str,
    vendor: str | None,
    total: str | None,
    date: str | None = "2026-03-10",
    currency: str | None = "USD",
) -> ExtractionResult:
    return ExtractionResult(
        document_id=source(label).id,
        status=ExtractionStatus.OK,
        extraction=DocumentExtraction(
            document_type=field("receipt"),
            vendor_name=field(vendor),
            document_date=field(date),
            total=field(total),
            subtotal=None,
            tax=None,
            tip=None,
            currency=field(currency),
            document_number=None,
        ),
        model="fake",
    )


def failed(label: str) -> ExtractionResult:
    return ExtractionResult(
        document_id=source(label).id,
        status=ExtractionStatus.FAILED,
        error_code=ExtractionErrorCode.NO_FIXTURE,
        model="fake",
    )


class Inputs:
    def __init__(self) -> None:
        day = dt.date(2026, 3, 10)
        self.transactions = [
            txn(1, "-12.40", "SQ *SAMPLE COFFEE", day),
            txn(2, "-45.00", "ACME HARDWARE", day),
            txn(3, "-300.00", HEBREW_DESCRIPTION, day),
            txn(4, "100.00", "REFUND", day),
        ]
        self.documents = [source(n) for n in ("coffee", "acme", "extra", "broken")]
        self.extractions = [
            extraction("coffee", "Sample Coffee Co.", "12.40"),
            extraction("acme", "Acme Hardware", "40.00"),
            extraction("extra", "Lonely Shop", "5.55", date="2026-01-01"),
            failed("broken"),
        ]
        self.duplicates = [
            DuplicateUpload(document_id=source("coffee").id, upload_index=7, filename="again.pdf")
        ]

    def build(
        self,
        *,
        seed: int | None = None,
        config: ReviewConfig = CONFIG,
        locale: Locale = Locale.EN,
        report_id: str = "r1",
        generated_at: dt.datetime = NOW,
    ) -> ReviewReport:
        transactions = list(self.transactions)
        documents = list(self.documents)
        extractions = list(self.extractions)
        duplicates = list(self.duplicates)
        if seed is not None:
            rng = random.Random(seed)
            for items in (transactions, documents, extractions, duplicates):
                rng.shuffle(items)
        parsed = ParsedTransactions(
            sha256=hashlib.sha256(b"csv").hexdigest(), transactions=tuple(transactions)
        )
        return build_review_report(
            parsed,
            documents,
            duplicates,
            extractions,
            config,
            report_id=report_id,
            generated_at=generated_at,
            locale=locale,
        )


def test_report_shape_and_findings() -> None:
    report = Inputs().build()
    assert report.schema_version == REPORT_SCHEMA_VERSION == "1"
    assert report.report_id == "r1"
    assert report.generated_at == NOW
    assert report.locale is Locale.EN
    assert report.direction == "ltr"
    assert report.disclaimer == render("report.disclaimer")
    assert report.config == CONFIG
    assert report.inputs.transaction_count == 4
    assert report.inputs.csv_sha256 == hashlib.sha256(b"csv").hexdigest()
    ids = [d.id for d in report.inputs.documents]
    assert ids == sorted(ids)
    assert [u.upload_index for u in report.inputs.duplicate_uploads] == [7]
    assert [d.document_id for d in report.documents] == sorted(
        d.document_id for d in report.documents
    )
    assert [e.document_id for e in report.extractions] == [d.document_id for d in report.documents]
    assert [m.transaction_id for m in report.matches] == ["t1", "t2", "t3"]
    types = {f.type for f in report.findings}
    assert FindingType.MISSING_DOCUMENT in types
    assert FindingType.DUPLICATE_DOCUMENT in types
    assert FindingType.INCOMPLETE_DOCUMENT in types
    assert FindingType.UNMATCHED_DOCUMENT in types
    assert [e.document_id for e in report.excluded_documents] == [source("broken").id]


def test_summary_counts_include_zeros() -> None:
    report = Inputs().build()
    summary = report.summary
    assert summary.total == len(report.findings)
    for finding_type in FindingType:
        expected = sum(1 for f in report.findings if f.type is finding_type)
        assert getattr(summary.by_type, finding_type.value) == expected
    for severity in Severity:
        expected = sum(1 for f in report.findings if f.severity is severity)
        assert getattr(summary.by_severity, severity.value) == expected
    dumped = summary.model_dump()
    assert set(dumped["by_type"]) == {t.value for t in FindingType}
    assert set(dumped["by_severity"]) == {s.value for s in Severity}


def test_empty_report_has_zero_summary() -> None:
    parsed = ParsedTransactions(
        sha256=hashlib.sha256(b"x").hexdigest(),
        transactions=(txn(1, "5.00", "DEPOSIT", dt.date(2026, 3, 1)),),
    )
    report = build_review_report(parsed, [], [], [], CONFIG, report_id="r", generated_at=NOW)
    assert report.findings == ()
    assert report.summary.total == 0
    assert report.summary.by_type.missing_document == 0
    assert report.summary.by_severity.high == 0


def test_input_order_does_not_change_the_report() -> None:
    expected = Inputs().build()
    for seed in range(8):
        assert Inputs().build(seed=seed) == expected


def test_report_id_and_time_are_the_only_run_specific_fields() -> None:
    first = Inputs().build(report_id="a", generated_at=NOW)
    second = Inputs().build(report_id="b", generated_at=NOW + dt.timedelta(hours=1))
    assert first != second
    assert first.model_dump(exclude={"report_id", "generated_at"}) == second.model_dump(
        exclude={"report_id", "generated_at"}
    )


def test_locale_changes_only_rendered_text() -> None:
    english = Inputs().build(locale=Locale.EN)
    hebrew = Inputs().build(locale=Locale.HE)
    assert hebrew.locale is Locale.HE
    assert hebrew.direction == "rtl"
    assert english.direction == "ltr"
    assert [f.id for f in english.findings] == [f.id for f in hebrew.findings]
    for left, right in zip(english.findings, hebrew.findings, strict=True):
        assert (left.type, left.severity, left.message, left.params, left.hints) == (
            right.type,
            right.severity,
            right.message,
            right.params,
            right.hints,
        )
        assert left.next_action is right.next_action
        assert left.rule == right.rule
        assert left.transaction_ids == right.transaction_ids
        assert left.document_ids == right.document_ids
        assert [
            (e.provenance, e.field, e.value if e.code is None else e.code, e.source_ref)
            for e in left.evidence
        ] == [
            (e.provenance, e.field, e.value if e.code is None else e.code, e.source_ref)
            for e in right.evidence
        ]
    assert english.summary == hebrew.summary
    assert english.matches == hebrew.matches
    assert english.documents == hebrew.documents
    assert english.inputs == hebrew.inputs


def test_hebrew_description_is_preserved_and_json_is_unescaped() -> None:
    report = Inputs().build()
    missing = next(f for f in report.findings if f.type is FindingType.MISSING_DOCUMENT)
    values = [e.value for e in missing.evidence]
    assert HEBREW_DESCRIPTION in values
    text = report.model_dump_json()
    assert HEBREW_DESCRIPTION in text
    assert "\\u05" not in text
    assert ReviewReport.model_validate_json(text) == report
    for finding in report.findings:
        assert HEBREW_DESCRIPTION not in finding.title + finding.explanation
        assert HEBREW_DESCRIPTION not in "".join(finding.params.values())


@pytest.mark.parametrize(
    "moment",
    [
        dt.datetime(2026, 4, 1, 12, 0),  # noqa: DTZ001
        dt.datetime(2026, 4, 1, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=2))),
    ],
)
def test_generated_at_must_be_utc(moment: dt.datetime) -> None:
    with pytest.raises(ValidationError, match="UTC"):
        Inputs().build(generated_at=moment)


def test_mismatched_id_sets_raise() -> None:
    inputs = Inputs()
    inputs.documents = inputs.documents[:-1]  # "broken" has an extraction but no source
    with pytest.raises(ValueError, match="source document"):
        inputs.build()


def test_extraction_missing_for_a_source_raises() -> None:
    inputs = Inputs()
    inputs.extractions = inputs.extractions[:-1]
    with pytest.raises(ValueError, match="same documents"):
        inputs.build()


def test_date_order_dmy_is_not_supported_yet() -> None:
    config = ReviewConfig(regional=RegionalFormat(date_order=DateOrder.DMY))
    with pytest.raises(NotImplementedError):
        Inputs().build(config=config)


def test_ils_account_report_uses_ils_params() -> None:
    config = ReviewConfig(
        account=AccountProfile(currency="ILS"),
        missing_document_threshold=Decimal("250.00"),
        high_severity_delta=Decimal("180.00"),
    )
    inputs = Inputs()
    inputs.extractions = [
        extraction("coffee", "Sample Coffee Co.", "12.40", currency=None),
        extraction("acme", "Acme Hardware", "40.00", currency=None),
        extraction("extra", "Lonely Shop", "5.55", date="2026-01-01", currency=None),
        failed("broken"),
    ]
    report = inputs.build(config=config)
    assert report.config.account.currency == "ILS"
    missing = [f for f in report.findings if f.type is FindingType.MISSING_DOCUMENT]
    assert len(missing) == 1
    assert missing[0].params["currency"] == "ILS"
    assert missing[0].params["threshold"] == "250.00"
    assert all("$" not in f.explanation for f in report.findings)


def test_report_is_independent_of_the_callers_decimal_context() -> None:
    expected = Inputs().build()
    with localcontext(Context(prec=3, rounding=ROUND_DOWN)):
        assert Inputs().build() == expected
