import datetime as dt
import hashlib
import json
import random
from decimal import ROUND_DOWN, Context, Decimal, localcontext

import pytest

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.schema import (
    DocumentExtraction,
    ExtractedField,
    ExtractionErrorCode,
    ExtractionResult,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import DuplicateUpload
from bookkeeping_assistant.matching import (
    DocumentExclusion,
    ExcludedDocument,
    MatchingOutcome,
    match_transactions,
)
from bookkeeping_assistant.messages import Locale, render
from bookkeeping_assistant.models import (
    FINDING_MESSAGE_PARAMS,
    AmbiguityReason,
    BankTransaction,
    DocumentType,
    EvidenceField,
    Finding,
    FindingHint,
    FindingMessage,
    FindingType,
    MatchAssumption,
    MatchCandidate,
    MatchResult,
    MatchStatus,
    MediaType,
    NextAction,
    NormalizationIssue,
    NormalizedDocument,
    Provenance,
    ScoreBreakdown,
    Severity,
    SourceDocument,
)
from bookkeeping_assistant.normalization import normalize_vendor
from bookkeeping_assistant.profiles import AccountProfile
from bookkeeping_assistant.validation import (
    EXCLUSION_FIELDS,
    ISSUE_HANDLING,
    RULE_VERSION,
    RULES,
    IssueHandling,
    RuleContext,
    ambiguous_match,
    amount_mismatch,
    arithmetic_difference,
    duplicate_document_exact,
    duplicate_document_probable,
    finding_id,
    incomplete_document,
    missing_document,
    run_rules,
    unmatched_document,
)

CONFIG = ReviewConfig()
DAY = dt.date(2026, 3, 10)
HEBREW_VENDOR = "קפה שחר"
HEBREW_DESCRIPTION = "קפה שחר תל אביב"


# ----------------------------------------------------------------------------- builders


def did(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()[:16]


def source(label: str, filename: str | None = None) -> SourceDocument:
    digest = hashlib.sha256(label.encode()).hexdigest()
    return SourceDocument(
        id=digest[:16],
        filename=filename or f"{label}.pdf",
        media_type=MediaType.PDF,
        size_bytes=10,
        sha256=digest,
    )


def txn(
    number: int,
    amount: str = "-12.40",
    description: str = "SQ *SAMPLE COFFEE",
    posted: dt.date = DAY,
) -> BankTransaction:
    return BankTransaction(
        id=f"t{number}",
        row_number=number + 1,
        posted_date=posted,
        description=description,
        amount=Decimal(amount),
        raw={"date": posted.isoformat(), "description": description, "amount": amount},
    )


def doc(
    label: str,
    total: str | None = "12.40",
    vendor: str | None = "Sample Coffee Co.",
    on: dt.date | None = DAY,
    document_type: DocumentType = DocumentType.RECEIPT,
    currency: str | None = "USD",
    issues: tuple[NormalizationIssue, ...] = (),
    number: str | None = None,
    subtotal: str | None = None,
    tax: str | None = None,
    tip: str | None = None,
) -> NormalizedDocument:
    return NormalizedDocument(
        document_id=did(label),
        document_type=document_type,
        vendor=vendor,
        vendor_normalized=(normalize_vendor(vendor) or None) if vendor else None,
        document_date=on,
        total=None if total is None else Decimal(total),
        subtotal=None if subtotal is None else Decimal(subtotal),
        tax=None if tax is None else Decimal(tax),
        tip=None if tip is None else Decimal(tip),
        currency=currency,
        document_number=number,
        issues=issues,
    )


def field(value: str | None, quote: str | None = None) -> ExtractedField | None:
    if value is None:
        return None
    return ExtractedField(value=value, source_text=quote or value, page=1)


def extraction_for(document: NormalizedDocument, **raw: str | None) -> ExtractionResult:
    """An OK extraction whose raw strings mirror the normalized document unless overridden."""
    values: dict[str, str | None] = {
        "document_type": document.document_type.value,
        "vendor_name": document.vendor,
        "document_date": document.document_date.isoformat() if document.document_date else None,
        "total": None if document.total is None else str(document.total),
        "subtotal": None if document.subtotal is None else str(document.subtotal),
        "tax": None if document.tax is None else str(document.tax),
        "tip": None if document.tip is None else str(document.tip),
        "currency": document.currency,
        "document_number": document.document_number,
    }
    values.update(raw)
    return ExtractionResult(
        document_id=document.document_id,
        status=ExtractionStatus.OK,
        extraction=DocumentExtraction(**{k: field(v) for k, v in values.items()}),
        model="fake",
    )


def failed_extraction(label: str) -> ExtractionResult:
    return ExtractionResult(
        document_id=did(label),
        status=ExtractionStatus.FAILED,
        error_code=ExtractionErrorCode.INVALID_OUTPUT,
        model="fake",
    )


def breakdown(delta: str = "0.00", total: float = 0.9, vendor: float = 1.0) -> ScoreBreakdown:
    return ScoreBreakdown(
        amount_delta=Decimal(delta),
        amount_component=0.5,
        date_delta_days=1,
        date_component=0.2,
        vendor_similarity=vendor,
        vendor_component=0.3,
        total=total,
    )


def candidate(
    transaction_id: str,
    document: str,
    delta: str = "0.00",
    assumptions: tuple[MatchAssumption, ...] = (),
    total: float = 0.9,
) -> MatchCandidate:
    return MatchCandidate(
        transaction_id=transaction_id,
        document_id=did(document),
        breakdown=breakdown(delta, total),
        assumptions=assumptions,
    )


def matched(
    transaction_id: str,
    document: str,
    delta: str = "0.00",
    assumptions: tuple[MatchAssumption, ...] = (),
) -> MatchResult:
    return MatchResult(
        transaction_id=transaction_id,
        status=MatchStatus.MATCHED,
        document_id=did(document),
        candidates=(candidate(transaction_id, document, delta, assumptions),),
    )


def unmatched(transaction_id: str, candidates: tuple[MatchCandidate, ...] = ()) -> MatchResult:
    return MatchResult(
        transaction_id=transaction_id, status=MatchStatus.UNMATCHED, candidates=candidates
    )


def ambiguous(
    transaction_id: str,
    documents: tuple[str, ...],
    tied: tuple[str, ...] | None,
    assumptions: tuple[MatchAssumption, ...] = (),
) -> MatchResult:
    return MatchResult(
        transaction_id=transaction_id,
        status=MatchStatus.AMBIGUOUS,
        candidates=tuple(candidate(transaction_id, d, assumptions=assumptions) for d in documents),
        ambiguity_reasons=(AmbiguityReason.MULTIPLE_DOCUMENTS,),
        tied_document_ids=tuple(sorted(did(d) for d in tied)) if tied else (),
    )


def make_ctx(
    transactions: list[BankTransaction],
    documents: list[NormalizedDocument],
    *,
    results: list[MatchResult] | None = None,
    excluded: list[ExcludedDocument] | None = None,
    extractions: list[ExtractionResult] | None = None,
    duplicates: list[DuplicateUpload] | None = None,
    sources: list[SourceDocument] | None = None,
    config: ReviewConfig = CONFIG,
    locale: Locale = Locale.EN,
) -> RuleContext:
    if results is None:
        outcome = match_transactions(transactions, documents, config)
    else:
        outcome = MatchingOutcome(results=tuple(results), excluded_documents=tuple(excluded or ()))
    return RuleContext.build(
        transactions=transactions,
        sources=sources if sources is not None else [source_of(d) for d in documents],
        extractions=extractions
        if extractions is not None
        else [extraction_for(d) for d in documents],
        documents=documents,
        matching=outcome,
        duplicate_uploads=duplicates or [],
        config=config,
        locale=locale,
    )


def source_of(document: NormalizedDocument) -> SourceDocument:
    """A source whose ID matches `document`, whichever label built it."""
    digest = document.document_id * 4
    return SourceDocument(
        id=document.document_id,
        filename=f"{document.document_id}.pdf",
        media_type=MediaType.PDF,
        size_bytes=10,
        sha256=digest,
    )


def ils_config() -> ReviewConfig:
    return ReviewConfig(
        account=AccountProfile(currency="ILS"),
        missing_document_threshold=Decimal("250.00"),
        high_severity_delta=Decimal("180.00"),
    )


def the(findings: tuple[Finding, ...]) -> Finding:
    assert len(findings) == 1
    return findings[0]


def evidence_of(finding: Finding, field_: EvidenceField) -> list[str]:
    return [e.value for e in finding.evidence if e.field is field_]


# ----------------------------------------------------------------------------- missing document


class TestMissingDocument:
    def test_unmatched_outflow_at_threshold_is_flagged(self) -> None:
        t = txn(1, amount="-75.00")
        finding = the(missing_document(make_ctx([t], [], results=[unmatched("t1")])))
        assert finding.type is FindingType.MISSING_DOCUMENT
        assert finding.severity is Severity.MEDIUM
        assert finding.next_action is NextAction.REQUEST_DOCUMENT
        assert finding.transaction_ids == ("t1",)
        assert finding.document_ids == ()
        assert finding.params == {
            "amount": "75.00",
            "currency": "USD",
            "date": "2026-03-10",
            "threshold": "75.00",
        }
        assert finding.rule.rule_id == "missing_document"
        assert finding.rule.rule_version == RULE_VERSION
        assert finding.rule.parameters == {
            "missing_document_threshold": "75.00",
            "account_currency": "USD",
        }

    def test_below_threshold_is_not_flagged(self) -> None:
        ctx = make_ctx([txn(1, amount="-74.99")], [], results=[unmatched("t1")])
        assert missing_document(ctx) == ()

    def test_matched_and_ambiguous_are_not_flagged(self) -> None:
        docs = [doc("a", total="100.00"), doc("b", total="100.00")]
        ctx = make_ctx(
            [txn(1, "-100.00"), txn(2, "-100.00")],
            docs,
            results=[matched("t1", "a"), ambiguous("t2", ("a", "b"), ("a", "b"))],
        )
        assert missing_document(ctx) == ()

    def test_evidence_has_bank_fields_threshold_and_at_most_three_candidates(self) -> None:
        docs = [doc(name, total="100.00") for name in "abcde"]
        t = txn(1, amount="-100.00")
        result = unmatched(
            "t1", tuple(candidate("t1", n, total=0.9 - i * 0.1) for i, n in enumerate("abcde"))
        )
        finding = the(missing_document(make_ctx([t], docs, results=[result])))
        fields = [e.field for e in finding.evidence]
        assert fields[:3] == [
            EvidenceField.TRANSACTION_DATE,
            EvidenceField.TRANSACTION_DESCRIPTION,
            EvidenceField.TRANSACTION_AMOUNT,
        ]
        assert evidence_of(finding, EvidenceField.THRESHOLD) == ["75.00"]
        shown = evidence_of(finding, EvidenceField.CANDIDATE_DOCUMENT)
        assert shown == [did("a"), did("b"), did("c")]
        assert finding.document_ids == ()
        amount = next(e for e in finding.evidence if e.field is EvidenceField.TRANSACTION_AMOUNT)
        assert amount.value == "-100.00"
        assert amount.currency == "USD"
        assert "$" not in "".join(e.value for e in finding.evidence)

    def test_inflow_is_never_flagged(self) -> None:
        ctx = make_ctx([txn(1, amount="500.00")], [])
        assert missing_document(ctx) == ()

    def test_ils_account_uses_ils_currency_and_thresholds(self) -> None:
        config = ils_config()
        t = txn(1, amount="-250.00", description="Cafe")
        finding = the(missing_document(make_ctx([t], [], results=[unmatched("t1")], config=config)))
        assert finding.params["currency"] == "ILS"
        assert finding.params["threshold"] == "250.00"
        assert finding.rule.parameters["account_currency"] == "ILS"
        assert finding.rule.parameters["missing_document_threshold"] == "250.00"
        below = make_ctx([txn(1, amount="-249.99")], [], results=[unmatched("t1")], config=config)
        assert missing_document(below) == ()
        amounts = [e for e in finding.evidence if e.currency]
        assert amounts
        assert {e.currency for e in amounts} == {"ILS"}


# ----------------------------------------------------------------------------- amount mismatch


def mismatch_finding(total: str, delta: str, **kwargs: object) -> Finding:
    amount = Decimal(total) + Decimal(delta)
    docs = [doc("a", total=total)]
    ctx = make_ctx(
        [txn(1, amount=str(-amount))],
        docs,
        results=[matched("t1", "a", delta, **kwargs)],  # type: ignore[arg-type]
    )
    return the(amount_mismatch(ctx))


class TestAmountMismatch:
    def test_exact_match_has_no_finding(self) -> None:
        ctx = make_ctx([txn(1)], [doc("a")], results=[matched("t1", "a")])
        assert amount_mismatch(ctx) == ()

    def test_basic_finding(self) -> None:
        finding = mismatch_finding("100.00", "5.00")
        assert finding.severity is Severity.MEDIUM
        assert finding.next_action is NextAction.CONFIRM_AMOUNT_DIFFERENCE
        assert finding.params == {
            "bank_amount": "105.00",
            "document_total": "100.00",
            "difference": "5.00",
            "currency": "USD",
        }
        assert finding.transaction_ids == ("t1",)
        assert finding.document_ids == (did("a"),)
        assert finding.rule.rule_id == "amount_mismatch"
        assert set(finding.rule.parameters) == {
            "high_severity_delta",
            "high_severity_ratio",
            "tip_hint_ratio",
            "account_currency",
        }
        provenances = [e.provenance for e in finding.evidence]
        assert provenances == sorted(
            provenances,
            key=[
                Provenance.BANK_EXPORT,
                Provenance.UPLOAD,
                Provenance.AI_EXTRACTION,
                Provenance.COMPUTED,
            ].index,
        )

    @pytest.mark.parametrize(
        ("total", "delta", "severity"),
        [
            ("1000.00", "50.00", Severity.MEDIUM),  # equal to delta threshold: not above
            ("1000.00", "50.01", Severity.HIGH),
            ("100.00", "10.00", Severity.MEDIUM),  # equal to ratio threshold: not above
            ("100.00", "10.01", Severity.HIGH),
            ("1000.00", "-50.00", Severity.MEDIUM),
            ("1000.00", "-50.01", Severity.HIGH),
            ("100.00", "-10.01", Severity.HIGH),
        ],
    )
    def test_severity_boundaries_are_strict(
        self, total: str, delta: str, severity: Severity
    ) -> None:
        assert mismatch_finding(total, delta).severity is severity

    @pytest.mark.parametrize(
        ("delta", "hints"),
        [
            ("1.00", [FindingHint.TIP_POSSIBLE]),
            ("20.00", [FindingHint.TIP_POSSIBLE]),  # at the ratio: included
            ("20.01", []),
            ("-3.00", [FindingHint.LOWER_BANK_AMOUNT]),
        ],
    )
    def test_tip_and_lower_hints(self, delta: str, hints: list[FindingHint]) -> None:
        assert list(mismatch_finding("100.00", delta).hints) == hints

    def test_assumptions_become_hints_in_declaration_order(self) -> None:
        finding = mismatch_finding(
            "100.00",
            "-3.00",
            assumptions=(
                MatchAssumption.VENDOR_NOT_COMPARABLE,
                MatchAssumption.DATE_AMBIGUOUS,
                MatchAssumption.CURRENCY_UNCONFIRMED,
            ),
        )
        assert list(finding.hints) == [
            FindingHint.LOWER_BANK_AMOUNT,
            FindingHint.CURRENCY_UNCONFIRMED,
            FindingHint.DATE_AMBIGUOUS,
            FindingHint.VENDOR_NOT_COMPARABLE,
        ]

    def test_ai_evidence_carries_quote_page_model_and_raw_value(self) -> None:
        document = doc("a", total="100.00")
        extraction = extraction_for(document, total="$100.00")
        t = txn(1, amount="-105.00")
        ctx = make_ctx(
            [t], [document], results=[matched("t1", "a", "5.00")], extractions=[extraction]
        )
        finding = the(amount_mismatch(ctx))
        total = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_TOTAL)
        assert total.provenance is Provenance.AI_EXTRACTION
        assert (total.value, total.raw_value, total.currency) == ("100.00", "$100.00", "USD")
        assert total.quote == "$100.00"
        assert total.page == 1
        assert total.model == "fake"
        assert total.source_ref == f"doc:{did('a')}:total"
        for item in finding.evidence:
            if item.provenance is not Provenance.AI_EXTRACTION:
                assert item.quote is None
                assert item.page is None
                assert item.model is None

    def test_ils_account_params(self) -> None:
        config = ils_config()
        document = doc("a", total="400.00", currency="ILS")
        ctx = make_ctx(
            [txn(1, amount="-420.00")],
            [document],
            results=[matched("t1", "a", "20.00")],
            config=config,
        )
        finding = the(amount_mismatch(ctx))
        assert finding.params["currency"] == "ILS"
        assert finding.rule.parameters["high_severity_delta"] == "180.00"
        assert finding.rule.parameters["account_currency"] == "ILS"
        assert "$" not in finding.explanation


# ----------------------------------------------------------------------------- exact duplicates


class TestExactDuplicates:
    def make(self, uploads: list[tuple[str, int, str]]) -> tuple[Finding, ...]:
        labels = sorted({label for label, _, _ in uploads})
        docs = [doc(label) for label in labels]
        dups = [
            DuplicateUpload(document_id=did(label), upload_index=index, filename=name)
            for label, index, name in uploads
        ]
        return duplicate_document_exact(make_ctx([], docs, results=[], duplicates=dups))

    def test_no_duplicates_no_findings(self) -> None:
        assert self.make([]) == ()

    def test_one_finding_per_document_with_total_copies(self) -> None:
        findings = self.make([("a", 3, "a2.pdf"), ("a", 5, "a3.pdf"), ("b", 4, "b2.pdf")])
        assert len(findings) == 2
        by_doc = {f.document_ids[0]: f for f in findings}
        assert by_doc[did("a")].params == {"copies": "3"}
        assert by_doc[did("b")].params == {"copies": "2"}
        first = by_doc[did("a")]
        assert first.severity is Severity.HIGH
        assert first.next_action is NextAction.CONFIRM_DUPLICATE
        assert first.message is FindingMessage.DUPLICATE_DOCUMENT_EXACT
        assert first.rule.rule_id == "duplicate_document.exact"
        assert evidence_of(first, EvidenceField.UPLOAD_INDEX) == ["3", "5"]
        names = evidence_of(first, EvidenceField.UPLOAD_FILENAME)
        assert names[1:] == ["a2.pdf", "a3.pdf"]
        assert evidence_of(first, EvidenceField.UPLOAD_SHA256) == [source_of(doc("a")).sha256]
        assert all(e.provenance is Provenance.UPLOAD for e in first.evidence)


# ----------------------------------------------------------------------------- probable duplicates


def probable(documents: list[NormalizedDocument]) -> tuple[Finding, ...]:
    return duplicate_document_probable(make_ctx([], documents, results=[]))


class TestProbableDuplicates:
    def test_same_vendor_total_date_is_flagged(self) -> None:
        finding = the(probable([doc("a"), doc("b")]))
        assert finding.severity is Severity.MEDIUM
        assert finding.params == {"count": "2"}
        assert finding.document_ids == tuple(sorted((did("a"), did("b"))))
        assert finding.transaction_ids == ()
        assert finding.next_action is NextAction.CONFIRM_DUPLICATE
        assert evidence_of(finding, EvidenceField.VENDOR_MATCH_KEY) == ["SAMPLE COFFEE"]
        assert evidence_of(finding, EvidenceField.NORMALIZED_VALUE) == ["12.40", "2026-03-10"]
        keyed = [e for e in finding.evidence if e.source_ref == "computed:duplicate_key"]
        assert len(keyed) == 3
        assert [e.currency for e in keyed] == [None, "USD", None]

    @pytest.mark.parametrize(
        ("other", "flagged"),
        [
            ({"total": "12.41"}, False),
            ({"on": dt.date(2026, 3, 11)}, False),
            ({"vendor": "Other Cafe"}, False),
            ({"currency": "EUR"}, False),
            ({"currency": None}, True),
            ({"number": "A-2"}, False),
            ({"number": "a 1"}, True),  # same number after casefold + punctuation removal
            ({"number": None}, True),
        ],
    )
    def test_conflicts(self, other: dict[str, object], flagged: bool) -> None:
        first = doc("a", number="A-1")
        second = doc("b", **other)  # type: ignore[arg-type]
        assert bool(probable([first, second])) is flagged

    def test_unreadable_and_incomplete_documents_are_skipped(self) -> None:
        docs = [
            doc("a"),
            doc("b", document_type=DocumentType.UNREADABLE),
            doc("c", vendor=None),
            doc("d", total=None),
            doc("e", on=None),
        ]
        assert probable(docs) == ()

    def test_clusters_split_on_conflict_and_are_order_independent(self) -> None:
        docs = [
            doc("a", number="1"),
            doc("b", number="2"),
            doc("c", number="1"),
            doc("d", number="2"),
            doc("e"),
        ]
        results = []
        for seed in range(6):
            shuffled = docs[:]
            random.Random(seed).shuffle(shuffled)
            results.append(probable(shuffled))
        assert all(r == results[0] for r in results)
        clusters = sorted(f.document_ids for f in results[0])
        # e has no number, so it joins the first cluster (lowest-ID first-come)
        members = sorted(sorted(c) for c in clusters)
        all_ids = {i for c in clusters for i in c}
        assert all_ids == {did(x) for x in "abcde"}
        assert len(clusters) == 2
        assert members[0] != members[1]

    def test_single_documents_are_not_a_cluster(self) -> None:
        assert probable([doc("a"), doc("b", total="99.00")]) == ()


# ----------------------------------------------------------------------------- ambiguous


class TestAmbiguousMatch:
    def test_uses_tied_set_when_present(self) -> None:
        docs = [doc(n) for n in "abc"]
        result = ambiguous("t1", ("a", "b", "c"), ("a", "b"))
        finding = the(ambiguous_match(make_ctx([txn(1)], docs, results=[result])))
        assert finding.document_ids == tuple(sorted((did("a"), did("b"))))
        assert finding.params == {"count": "2"}
        assert finding.severity is Severity.MEDIUM
        assert finding.next_action is NextAction.CHOOSE_MATCHING_DOCUMENT
        assert finding.rule.parameters["account_currency"] == "USD"

    def test_falls_back_to_candidates_when_tied_set_is_empty(self) -> None:
        docs = [doc(n) for n in "ab"]
        result = ambiguous("t1", ("a", "b"), None)
        finding = the(ambiguous_match(make_ctx([txn(1)], docs, results=[result])))
        assert finding.document_ids == tuple(sorted((did("a"), did("b"))))
        assert finding.params == {"count": "2"}

    def test_hints_come_from_tied_candidates(self) -> None:
        docs = [doc(n) for n in "ab"]
        result = ambiguous(
            "t1", ("a", "b"), ("a", "b"), assumptions=(MatchAssumption.DATE_AMBIGUOUS,)
        )
        finding = the(ambiguous_match(make_ctx([txn(1)], docs, results=[result])))
        assert list(finding.hints) == [FindingHint.DATE_AMBIGUOUS]

    def test_only_ambiguous_results_count(self) -> None:
        ctx = make_ctx([txn(1)], [doc("a")], results=[matched("t1", "a")])
        assert ambiguous_match(ctx) == ()


# ----------------------------------------------------------------------------- incomplete


class TestIssueTable:
    def test_covers_every_normalization_issue(self) -> None:
        assert set(ISSUE_HANDLING) == set(NormalizationIssue)

    def test_every_exclusion_has_a_field(self) -> None:
        assert set(EXCLUSION_FIELDS) == set(DocumentExclusion)

    def test_special_cases(self) -> None:
        assert ISSUE_HANDLING[NormalizationIssue.DATE_AMBIGUOUS].handling is IssueHandling.HINT_ONLY
        assert (
            ISSUE_HANDLING[NormalizationIssue.CURRENCY_UNSUPPORTED].handling
            is IssueHandling.IGNORED
        )
        reasons = {i for i, r in ISSUE_HANDLING.items() if r.handling is IssueHandling.REASON}
        assert reasons == set(NormalizationIssue) - {
            NormalizationIssue.DATE_AMBIGUOUS,
            NormalizationIssue.CURRENCY_UNSUPPORTED,
        }

    @pytest.mark.parametrize("issue", list(NormalizationIssue))
    def test_each_issue_in_isolation(self, issue: NormalizationIssue) -> None:
        document = doc("a", issues=(issue,))
        findings = incomplete_document(make_ctx([], [document], results=[]))
        if ISSUE_HANDLING[issue].handling is IssueHandling.REASON:
            finding = the(findings)
            assert finding.params == {"count": "1"}
            coded = [e for e in finding.evidence if e.field is EvidenceField.NORMALIZATION_ISSUE]
            assert [e.code for e in coded] == [issue.value]
            assert coded[0].value == render(f"issue.{issue.value}")
        else:
            assert findings == ()


class TestIncompleteDocument:
    def run(
        self,
        document: NormalizedDocument,
        excluded: tuple[DocumentExclusion, ...] = (),
        extraction: ExtractionResult | None = None,
        config: ReviewConfig = CONFIG,
    ) -> tuple[Finding, ...]:
        excluded_docs = (
            [ExcludedDocument(document_id=document.document_id, reasons=excluded)]
            if excluded
            else []
        )
        ctx = make_ctx(
            [],
            [document],
            results=[],
            excluded=excluded_docs,
            extractions=[extraction or extraction_for(document)],
            config=config,
        )
        return incomplete_document(ctx)

    def test_complete_document_has_no_finding(self) -> None:
        assert self.run(doc("a")) == ()

    def test_date_ambiguous_alone_creates_no_finding(self) -> None:
        assert self.run(doc("a", issues=(NormalizationIssue.DATE_AMBIGUOUS,))) == ()

    def test_low_severity_for_plain_issue(self) -> None:
        finding = the(
            self.run(doc("a", issues=(NormalizationIssue.CURRENCY_MISSING,), currency=None))
        )
        assert finding.severity is Severity.LOW
        assert finding.next_action is NextAction.CHECK_DOCUMENT_FIELDS
        assert finding.document_ids == (did("a"),)
        assert finding.rule.parameters == {
            "arithmetic_tolerance": "0.01",
            "account_currency": "USD",
        }

    def test_excluded_document_is_medium(self) -> None:
        document = doc("a", on=None, issues=(NormalizationIssue.DATE_MISSING,))
        finding = the(self.run(document, excluded=(DocumentExclusion.DATE_UNAVAILABLE,)))
        assert finding.severity is Severity.MEDIUM
        assert finding.params == {"count": "1"}  # the exclusion is a consequence of the issue
        codes = {e.code for e in finding.evidence if e.code}
        assert codes == {"date_missing", "date_unavailable"}
        reason = next(e for e in finding.evidence if e.field is EvidenceField.EXCLUSION_REASON)
        assert reason.value == render("exclusion.date_unavailable")

    def test_currency_mismatch_is_reported_never_converted(self) -> None:
        document = doc("a", currency="EUR")
        finding = the(self.run(document, excluded=(DocumentExclusion.CURRENCY_MISMATCH,)))
        assert finding.severity is Severity.MEDIUM
        assert finding.params == {"count": "1"}
        currency = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_CURRENCY)
        assert currency.value == "EUR"

    @pytest.mark.parametrize(
        "issue", [NormalizationIssue.EXTRACTION_FAILED, NormalizationIssue.DOCUMENT_UNREADABLE]
    )
    def test_failed_or_unreadable_is_high(self, issue: NormalizationIssue) -> None:
        document = doc("a", document_type=DocumentType.UNREADABLE, issues=(issue,))
        finding = the(self.run(document, excluded=(DocumentExclusion.UNREADABLE,)))
        assert finding.severity is Severity.HIGH
        assert finding.next_action is NextAction.UPLOAD_CLEARER_COPY

    def test_failed_extraction_has_upload_evidence(self) -> None:
        document = NormalizedDocument(
            document_id=did("a"),
            document_type=DocumentType.UNREADABLE,
            issues=(NormalizationIssue.EXTRACTION_FAILED,),
        )
        finding = the(self.run(document, extraction=failed_extraction("a")))
        assert finding.severity is Severity.HIGH
        assert evidence_of(finding, EvidenceField.UPLOAD_FILENAME)
        assert evidence_of(finding, EvidenceField.UPLOAD_SHA256) == [source_of(document).sha256]
        assert not [e for e in finding.evidence if e.provenance is Provenance.AI_EXTRACTION]

    def test_raw_ai_value_and_quote_are_evidence_for_the_offending_field(self) -> None:
        document = doc("a", total=None, issues=(NormalizationIssue.TOTAL_INVALID,))
        extraction = extraction_for(document, total="twelve")
        finding = the(self.run(document, extraction=extraction))
        total = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_TOTAL)
        assert total.value == "twelve"
        assert total.quote == "twelve"
        assert total.currency is None

    @pytest.mark.parametrize(
        ("subtotal", "tax", "tip", "total", "flagged"),
        [
            ("10.00", "1.00", "2.00", "13.00", False),
            ("10.00", "1.00", "2.00", "13.01", False),  # within the tolerance
            ("10.00", "1.00", "2.00", "13.02", True),
            ("10.00", "1.00", "2.00", "12.98", True),
            ("10.00", "1.00", "2.00", "12.99", False),
            ("10.00", None, None, "10.00", False),  # missing tax and tip count as zero
            ("10.00", None, None, "11.00", True),
            (None, "1.00", "2.00", "99.00", False),  # needs a subtotal
        ],
    )
    def test_arithmetic(
        self, subtotal: str | None, tax: str | None, tip: str | None, total: str, flagged: bool
    ) -> None:
        document = doc("a", total=total, subtotal=subtotal, tax=tax, tip=tip)
        findings = self.run(document)
        assert bool(findings) is flagged
        if flagged:
            finding = the(findings)
            assert finding.severity is Severity.LOW
            assert evidence_of(finding, EvidenceField.ARITHMETIC_DIFFERENCE)

    def test_arithmetic_skipped_when_an_amount_is_invalid(self) -> None:
        document = doc(
            "a", subtotal="10.00", total="50.00", issues=(NormalizationIssue.TAX_INVALID,)
        )
        assert arithmetic_difference(document) is None
        finding = the(self.run(document))
        assert finding.params == {"count": "1"}

    def test_reasons_are_combined_into_one_finding(self) -> None:
        document = doc(
            "a",
            subtotal="10.00",
            total="50.00",
            issues=(NormalizationIssue.VENDOR_MISSING, NormalizationIssue.DATE_AMBIGUOUS),
            vendor=None,
        )
        finding = the(self.run(document))
        assert finding.params == {"count": "2"}  # vendor_missing + arithmetic; date hint-only

    def test_arithmetic_tolerance_is_configurable_and_context_independent(self) -> None:
        document = doc("a", subtotal="10.00", total="10.50")
        config = ReviewConfig(arithmetic_tolerance=Decimal("0.50"))
        assert self.run(document, config=config) == ()
        with localcontext(Context(prec=2, rounding=ROUND_DOWN)):
            assert arithmetic_difference(doc("b", subtotal="1000.01", total="1000.00")) == Decimal(
                "0.01"
            )


# ----------------------------------------------------------------------------- unmatched document


class TestUnmatchedDocument:
    def test_unused_document_is_info(self) -> None:
        finding = the(unmatched_document(make_ctx([], [doc("a")], results=[])))
        assert finding.severity is Severity.INFO
        assert finding.params == {}
        assert finding.next_action is NextAction.CHECK_OTHER_ACCOUNT_OR_PERIOD
        assert finding.document_ids == (did("a"),)
        assert finding.transaction_ids == ()
        assert finding.rule.rule_id == "unmatched_document"

    def test_assigned_excluded_and_tied_documents_are_skipped(self) -> None:
        docs = [doc(n) for n in "abcde"]
        results = [
            matched("t1", "a"),
            ambiguous("t2", ("b", "c"), ("b", "c")),
        ]
        excluded = [ExcludedDocument(document_id=did("d"), reasons=(DocumentExclusion.UNREADABLE,))]
        ctx = make_ctx([txn(1), txn(2)], docs, results=results, excluded=excluded)
        finding = the(unmatched_document(ctx))
        assert finding.document_ids == (did("e"),)

    def test_candidate_appearances_are_evidence(self) -> None:
        docs = [doc("a"), doc("b")]
        results = [
            matched("t1", "a"),
            unmatched("t2", (candidate("t2", "a"),)),
        ]
        ctx = make_ctx([txn(1), txn(2)], docs, results=results)
        finding = the(unmatched_document(ctx))
        assert finding.document_ids == (did("b"),)
        assert evidence_of(finding, EvidenceField.CANDIDATE_DOCUMENT) == []

        results = [matched("t1", "a"), unmatched("t2", (candidate("t2", "b"),))]
        finding = the(unmatched_document(make_ctx([txn(1), txn(2)], docs, results=results)))
        assert evidence_of(finding, EvidenceField.TRANSACTION_ID) == ["t2"]
        assert evidence_of(finding, EvidenceField.CANDIDATE_DOCUMENT) == []
        assert len(evidence_of(finding, EvidenceField.MATCH_SCORE)) == 1
        refs = {e.source_ref for e in finding.evidence if e.field is EvidenceField.TRANSACTION_ID}
        assert refs == {f"match:t2:{did('b')}"}


# ----------------------------------------------------------------------------- run_rules


def rich_context(locale: Locale = Locale.EN) -> RuleContext:
    """One scenario in which every rule fires."""
    docs = [
        doc("match", total="100.00", vendor="Sample Coffee Co."),
        doc("tie1", total="40.00", vendor="DEAL"),
        doc("tie2", total="40.00", vendor="DEAL"),
        doc("dup1", total="9.99", vendor=HEBREW_VENDOR),
        doc("dup2", total="9.99", vendor=HEBREW_VENDOR),
        doc("lonely", total="5.55", vendor="Lonely Shop", on=dt.date(2026, 1, 1)),
        NormalizedDocument(
            document_id=did("broken"),
            document_type=DocumentType.UNREADABLE,
            issues=(NormalizationIssue.EXTRACTION_FAILED,),
        ),
    ]
    extractions = [extraction_for(d) for d in docs[:-1]] + [failed_extraction("broken")]
    transactions = [
        txn(1, "-105.00", "SQ *SAMPLE COFFEE"),
        txn(2, "-40.00", "DEAL"),
        txn(3, "-300.00", HEBREW_DESCRIPTION),
    ]
    results = [
        matched("t1", "match", "5.00"),
        ambiguous("t2", ("tie1", "tie2"), ("tie1", "tie2")),
        unmatched("t3"),
    ]
    excluded = [
        ExcludedDocument(document_id=did("broken"), reasons=(DocumentExclusion.UNREADABLE,))
    ]
    dups = [DuplicateUpload(document_id=did("match"), upload_index=9, filename="copy.pdf")]
    return make_ctx(
        transactions,
        docs,
        results=results,
        excluded=excluded,
        extractions=extractions,
        duplicates=dups,
        locale=locale,
    )


class TestRunRules:
    def test_rule_ids_and_registry(self) -> None:
        assert len(RULES) == 7
        findings = run_rules(rich_context())
        assert {f.rule.rule_id for f in findings} == {
            "missing_document",
            "amount_mismatch",
            "duplicate_document.exact",
            "duplicate_document.probable",
            "ambiguous_match",
            "incomplete_document",
            "unmatched_document",
        }
        assert {f.type for f in findings} == set(FindingType)

    def test_every_finding_has_evidence_rule_and_catalog_text(self) -> None:
        for finding in run_rules(rich_context()):
            assert finding.evidence
            assert finding.rule.rule_version == RULE_VERSION
            assert "account_currency" in finding.rule.parameters or finding.rule.rule_id.startswith(
                "duplicate_document.exact"
            )
            assert set(finding.params) == FINDING_MESSAGE_PARAMS[finding.message]
            assert finding.title == render(f"finding.{finding.message.value}.title", finding.params)
            assert finding.next_action

    def test_order_severity_type_row_documents_id(self) -> None:
        findings = run_rules(rich_context())
        severities = [f.severity for f in findings]
        order = [Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO]
        assert severities == sorted(severities, key=order.index)
        medium = [f for f in findings if f.severity is Severity.MEDIUM]
        types = [f.type for f in medium]
        declared = list(FindingType)
        assert types == sorted(types, key=declared.index)
        for finding_type in FindingType:
            rows = [
                f.transaction_ids[0] for f in medium if f.type is finding_type and f.transaction_ids
            ]
            assert rows == sorted(rows)

    def test_ids_are_deterministic_and_independent_of_text(self) -> None:
        expected = finding_id("missing_document", ["t3"], [])
        assert (
            expected
            == "F-"
            + hashlib.sha256(
                json.dumps(
                    ["missing_document", ["t3"], []], ensure_ascii=True, separators=(",", ":")
                ).encode()
            ).hexdigest()[:16]
        )
        ids = {f.id for f in run_rules(rich_context())}
        assert expected in ids
        assert finding_id("x", ["b", "a"], ["z", "y"]) == finding_id("x", ["a", "b"], ["y", "z"])
        assert {f.id for f in run_rules(rich_context(Locale.HE))} == ids

    def test_shuffled_inputs_give_identical_findings(self) -> None:
        base = rich_context()
        expected = run_rules(base)
        for seed in range(5):
            rng = random.Random(seed)

            def shuffled[T](items: tuple[T, ...], rng: random.Random = rng) -> list[T]:
                copy = list(items)
                rng.shuffle(copy)
                return copy

            ctx = RuleContext.build(
                transactions=shuffled(base.transactions),
                sources=shuffled(base.sources),
                extractions=shuffled(base.extractions),
                documents=shuffled(base.documents),
                matching=MatchingOutcome(
                    results=base.matching.results,
                    excluded_documents=tuple(shuffled(base.matching.excluded_documents)),
                ),
                duplicate_uploads=shuffled(base.duplicate_uploads),
                config=base.config,
            )
            assert run_rules(ctx) == expected

    def test_collision_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import bookkeeping_assistant.validation as validation

        monkeypatch.setattr(validation, "RULES", (unmatched_document, unmatched_document))
        with pytest.raises(ValueError, match="collision"):
            run_rules(make_ctx([], [doc("a")], results=[]))

    def test_no_free_text_in_params_title_or_explanation(self) -> None:
        ctx = rich_context()
        secrets = [
            HEBREW_VENDOR,
            HEBREW_DESCRIPTION,
            "DEAL",
            "SAMPLE COFFEE",
            "Sample Coffee",
            "Lonely Shop",
            "copy.pdf",
            "קפה",
        ]
        for locale in Locale:
            for finding in run_rules(rich_context(locale)):
                text = " ".join([finding.title, finding.explanation, *finding.params.values()])
                for secret in secrets:
                    assert secret not in text
        del ctx

    def test_hebrew_text_survives_in_evidence_and_json(self) -> None:
        findings = run_rules(rich_context())
        missing = next(f for f in findings if f.type is FindingType.MISSING_DOCUMENT)
        description = next(
            e for e in missing.evidence if e.field is EvidenceField.TRANSACTION_DESCRIPTION
        )
        assert description.value == HEBREW_DESCRIPTION
        assert [ord(c) for c in description.value] == [ord(c) for c in HEBREW_DESCRIPTION]
        dup = next(
            f
            for f in findings
            if f.message is FindingMessage.UNMATCHED_DOCUMENT and did("dup1") in f.document_ids
        )
        vendors = evidence_of(dup, EvidenceField.DOCUMENT_VENDOR)
        assert vendors == [HEBREW_VENDOR]
        dumped = missing.model_dump_json() + dup.model_dump_json()
        assert HEBREW_DESCRIPTION in dumped
        assert HEBREW_VENDOR in dumped
        assert "\\u05" not in dumped

    def test_no_currency_symbol_in_money_values(self) -> None:
        for finding in run_rules(rich_context()):
            for item in finding.evidence:
                if item.currency:
                    assert item.value.lstrip("-").replace(".", "", 1).isdigit()
            assert "$" not in finding.explanation

    def test_locale_changes_only_rendered_text(self) -> None:
        english = run_rules(rich_context(Locale.EN))
        hebrew = run_rules(rich_context(Locale.HE))
        assert len(english) == len(hebrew)
        for left, right in zip(english, hebrew, strict=True):
            assert left.id == right.id
            assert left.params == right.params
            assert left.hints == right.hints
            assert left.rule == right.rule
            assert left.message is right.message
            assert [(e.provenance, e.field, e.source_ref, e.code) for e in left.evidence] == [
                (e.provenance, e.field, e.source_ref, e.code) for e in right.evidence
            ]


# ----------------------------------------------------------------------------- context


class TestRuleContextBuild:
    def test_source_missing_for_a_document(self) -> None:
        document = doc("a")
        with pytest.raises(ValueError, match="source document"):
            make_ctx([], [document], results=[], sources=[])

    def test_extraction_missing_for_a_document(self) -> None:
        with pytest.raises(ValueError, match="same documents"):
            make_ctx([], [doc("a")], results=[], extractions=[])

    def test_extraction_without_document(self) -> None:
        document = doc("a")
        with pytest.raises(ValueError, match="same documents"):
            make_ctx(
                [],
                [],
                results=[],
                extractions=[extraction_for(document)],
                sources=[source_of(document)],
            )

    def test_result_for_unknown_transaction(self) -> None:
        with pytest.raises(ValueError, match="unknown transaction"):
            make_ctx([], [], results=[unmatched("t9")])

    def test_candidate_for_unknown_document(self) -> None:
        with pytest.raises(ValueError, match="not normalized"):
            make_ctx([txn(1)], [], results=[unmatched("t1", (candidate("t1", "zzz"),))])

    def test_duplicate_of_unknown_source(self) -> None:
        dup = DuplicateUpload(document_id=did("nope"), upload_index=1, filename="x.pdf")
        with pytest.raises(ValueError, match="duplicate upload"):
            make_ctx([], [], results=[], duplicates=[dup])

    def test_duplicate_ids(self) -> None:
        with pytest.raises(ValueError, match="duplicate transaction"):
            make_ctx([txn(1), txn(1)], [], results=[])


# ----------------------------------------------------------------------------- review fixes


LOW_PRECISION = Context(prec=2, rounding=ROUND_DOWN)


class TestDecimalContextIndependence:
    def test_missing_threshold_boundary_under_low_precision(self) -> None:
        config = ReviewConfig(missing_document_threshold=Decimal("123.00"))
        results = {}
        for amount in ("-123.45", "-123.00", "-122.99"):
            ctx = make_ctx([txn(1, amount=amount)], [], results=[unmatched("t1")], config=config)
            with localcontext(LOW_PRECISION):
                results[amount] = missing_document(ctx)
            assert results[amount] == missing_document(ctx)
        assert len(results["-123.45"]) == 1
        assert len(results["-123.00"]) == 1
        assert results["-122.99"] == ()

    def test_arithmetic_tolerance_boundary_under_low_precision(self) -> None:
        for total, flagged in (("1000.02", True), ("1000.01", False), ("999.98", True)):
            document = doc("a", subtotal="1000.00", total=total)
            ctx = make_ctx([], [document], results=[])
            with localcontext(LOW_PRECISION):
                assert bool(incomplete_document(ctx)) is flagged

    def test_amount_mismatch_boundaries_under_low_precision(self) -> None:
        ctx = make_ctx(
            [txn(1, amount="-1050.01")],
            [doc("a", total="1000.00")],
            results=[matched("t1", "a", "50.01")],
        )
        with localcontext(LOW_PRECISION):
            finding = the(amount_mismatch(ctx))
        assert finding.severity is Severity.HIGH
        assert finding.params["difference"] == "50.01"
        assert run_rules(ctx) == run_rules_low(ctx)


def run_rules_low(ctx: RuleContext) -> tuple[Finding, ...]:
    with localcontext(LOW_PRECISION):
        return run_rules(ctx)


class TestDateAmbiguousHint:
    AMBIGUOUS = (NormalizationIssue.DATE_AMBIGUOUS,)

    def test_amount_mismatch(self) -> None:
        ctx = make_ctx(
            [txn(1, amount="-105.00")],
            [doc("a", total="100.00", issues=self.AMBIGUOUS)],
            results=[matched("t1", "a", "5.00")],
        )
        assert FindingHint.DATE_AMBIGUOUS in the(amount_mismatch(ctx)).hints

    def test_probable_duplicate_unmatched_and_exact(self) -> None:
        docs = [doc("a", issues=self.AMBIGUOUS), doc("b")]
        ctx = make_ctx([], docs, results=[])
        assert FindingHint.DATE_AMBIGUOUS in the(duplicate_document_probable(ctx)).hints
        unmatched_findings = unmatched_document(ctx)
        by_doc = {f.document_ids[0]: f for f in unmatched_findings}
        assert FindingHint.DATE_AMBIGUOUS in by_doc[did("a")].hints
        assert FindingHint.DATE_AMBIGUOUS not in by_doc[did("b")].hints
        dup = DuplicateUpload(document_id=did("a"), upload_index=5, filename="x.pdf")
        exact = the(duplicate_document_exact(make_ctx([], docs, results=[], duplicates=[dup])))
        assert FindingHint.DATE_AMBIGUOUS in exact.hints

    def test_ambiguous_match_and_no_hint_otherwise(self) -> None:
        docs = [doc("a", issues=self.AMBIGUOUS), doc("b")]
        result = ambiguous("t1", ("a", "b"), ("a", "b"))
        finding = the(ambiguous_match(make_ctx([txn(1)], docs, results=[result])))
        assert list(finding.hints) == [FindingHint.DATE_AMBIGUOUS]
        plain = make_ctx([], [doc("a")], results=[])
        assert the(unmatched_document(plain)).hints == ()

    def test_hint_not_duplicated_with_matcher_assumption(self) -> None:
        docs = [doc("a", total="100.00", issues=self.AMBIGUOUS)]
        ctx = make_ctx(
            [txn(1, amount="-105.00")],
            docs,
            results=[matched("t1", "a", "5.00", (MatchAssumption.DATE_AMBIGUOUS,))],
        )
        hints = the(amount_mismatch(ctx)).hints
        assert hints.count(FindingHint.DATE_AMBIGUOUS) == 1

    def test_date_ambiguous_alone_still_no_incomplete_finding(self) -> None:
        ctx = make_ctx([], [doc("a", issues=self.AMBIGUOUS)], results=[])
        assert incomplete_document(ctx) == ()


class TestSharedDocumentAmbiguity:
    def shared(self) -> Finding:
        competitor = candidate("t2", "a", total=0.8)
        own = MatchResult(
            transaction_id="t1",
            status=MatchStatus.AMBIGUOUS,
            candidates=(candidate("t1", "a"),),
            ambiguity_reasons=(AmbiguityReason.SHARED_DOCUMENT,),
            competing_candidates=(competitor,),
            tied_document_ids=(did("a"),),
        )
        other = MatchResult(
            transaction_id="t2",
            status=MatchStatus.AMBIGUOUS,
            candidates=(competitor,),
            ambiguity_reasons=(AmbiguityReason.SHARED_DOCUMENT,),
            competing_candidates=(candidate("t1", "a"),),
            tied_document_ids=(did("a"),),
        )
        ctx = make_ctx([txn(1), txn(2)], [doc("a")], results=[own, other])
        return next(f for f in ambiguous_match(ctx) if f.transaction_ids == ("t1",))

    def test_competitors_are_evidence_and_counted(self) -> None:
        finding = self.shared()
        assert finding.params == {"count": "2"}  # one tied document + one competing transaction
        assert evidence_of(finding, EvidenceField.TRANSACTION_ID) == ["t2"]
        refs = {e.source_ref for e in finding.evidence if e.field is EvidenceField.TRANSACTION_ID}
        assert refs == {f"match:t2:{did('a')}"}
        scores = [
            e.value
            for e in finding.evidence
            if e.field is EvidenceField.MATCH_SCORE and e.source_ref == f"match:t2:{did('a')}"
        ]
        assert scores == ["0.8000"]
        assert finding.transaction_ids == ("t1",)

    def test_count_without_competitors_is_tied_documents(self) -> None:
        docs = [doc("a"), doc("b")]
        result = ambiguous("t1", ("a", "b"), ("a", "b"))
        finding = the(ambiguous_match(make_ctx([txn(1)], docs, results=[result])))
        assert finding.params == {"count": "2"}


class TestIncompleteCountsCauses:
    def run(
        self, document: NormalizedDocument, exclusions: tuple[DocumentExclusion, ...]
    ) -> Finding:
        excluded = [ExcludedDocument(document_id=document.document_id, reasons=exclusions)]
        ctx = make_ctx([], [document], results=[], excluded=excluded)
        return the(incomplete_document(ctx))

    @pytest.mark.parametrize(
        ("issue", "exclusion"),
        [
            (NormalizationIssue.EXTRACTION_FAILED, DocumentExclusion.UNREADABLE),
            (NormalizationIssue.DOCUMENT_UNREADABLE, DocumentExclusion.UNREADABLE),
            (NormalizationIssue.TOTAL_MISSING, DocumentExclusion.TOTAL_UNAVAILABLE),
            (NormalizationIssue.TOTAL_INVALID, DocumentExclusion.TOTAL_UNAVAILABLE),
            (NormalizationIssue.DATE_MISSING, DocumentExclusion.DATE_UNAVAILABLE),
            (NormalizationIssue.DATE_INVALID, DocumentExclusion.DATE_UNAVAILABLE),
            (NormalizationIssue.TOTAL_NOT_POSITIVE, DocumentExclusion.TOTAL_NOT_POSITIVE),
        ],
    )
    def test_explained_exclusion_is_one_cause(
        self, issue: NormalizationIssue, exclusion: DocumentExclusion
    ) -> None:
        finding = self.run(doc("a", issues=(issue,)), (exclusion,))
        assert finding.params == {"count": "1"}
        codes = {e.code for e in finding.evidence if e.code}
        assert codes == {issue.value, exclusion.value}  # both lines are still shown

    def test_currency_mismatch_counts_on_its_own(self) -> None:
        document = doc("a", currency="EUR", issues=(NormalizationIssue.TOTAL_MISSING,))
        finding = self.run(
            document, (DocumentExclusion.TOTAL_UNAVAILABLE, DocumentExclusion.CURRENCY_MISMATCH)
        )
        assert finding.params == {"count": "2"}

    def test_unexplained_exclusion_counts(self) -> None:
        finding = self.run(doc("a"), (DocumentExclusion.DATE_UNAVAILABLE,))
        assert finding.params == {"count": "1"}

    def test_every_exclusion_has_an_explanation_entry(self) -> None:
        from bookkeeping_assistant.validation import _EXCLUSION_EXPLAINED_BY

        assert set(_EXCLUSION_EXPLAINED_BY) == set(DocumentExclusion)


class TestContextConstruction:
    def test_every_source_needs_an_extraction_and_document(self) -> None:
        document = doc("a")
        extra = source("zzz")
        with pytest.raises(ValueError, match="every source document needs"):
            make_ctx([], [document], results=[], sources=[source_of(document), extra])

    def test_every_outflow_needs_exactly_one_result(self) -> None:
        with pytest.raises(ValueError, match="every outflow"):
            make_ctx([txn(1)], [], results=[])

    def test_inflow_must_have_no_result(self) -> None:
        with pytest.raises(ValueError, match="every outflow"):
            make_ctx([txn(1, amount="10.00")], [], results=[unmatched("t1")])

    def test_direct_construction_is_checked_and_sorted(self) -> None:
        documents = [doc("b"), doc("a")]
        ctx = RuleContext(
            transactions=(),
            sources=tuple(source_of(d) for d in documents),
            extractions=tuple(extraction_for(d) for d in documents),
            documents=tuple(documents),
            matching=MatchingOutcome(results=(), excluded_documents=()),
            duplicate_uploads=(),
            config=CONFIG,
        )
        ids = [d.document_id for d in ctx.documents]
        assert ids == sorted(ids)
        with pytest.raises(ValueError, match="same documents"):
            RuleContext(
                transactions=(),
                sources=(),
                extractions=(),
                documents=tuple(documents),
                matching=MatchingOutcome(results=(), excluded_documents=()),
                duplicate_uploads=(),
                config=CONFIG,
            )

    def test_probable_clusters_independent_of_construction_order(self) -> None:
        documents = [doc(n, number=num) for n, num in (("a", "1"), ("b", "2"), ("c", None))]
        outcomes = []
        for ordering in (documents, documents[::-1]):
            ctx = RuleContext(
                transactions=(),
                sources=tuple(source_of(d) for d in ordering),
                extractions=tuple(extraction_for(d) for d in ordering),
                documents=tuple(ordering),
                matching=MatchingOutcome(results=(), excluded_documents=()),
                duplicate_uploads=(),
                config=CONFIG,
            )
            outcomes.append(duplicate_document_probable(ctx))
        assert outcomes[0] == outcomes[1]


class TestCurrencyEvidence:
    def evidence_for(self, document: NormalizedDocument, raw: str) -> list[object]:
        extraction = extraction_for(document, currency=raw)
        ctx = make_ctx(
            [txn(1, amount="-105.00")],
            [document],
            results=[matched("t1", "a", "5.00")],
            extractions=[extraction],
        )
        from bookkeeping_assistant.validation import _View

        item = _View(ctx).ai(document.document_id, EvidenceField.DOCUMENT_CURRENCY)
        assert item is not None
        return [item.value, item.raw_value, item.currency]

    def test_resolved_code_is_the_value(self) -> None:
        assert self.evidence_for(doc("a", currency="USD"), "US$") == ["USD", "US$", None]

    def test_unresolved_currency_keeps_verbatim_text(self) -> None:
        document = doc("a", currency=None, issues=(NormalizationIssue.CURRENCY_AMBIGUOUS,))
        assert self.evidence_for(document, "$") == ["$", None, None]

    def test_unparsed_total_keeps_text_without_currency(self) -> None:
        document = doc("a", total=None, issues=(NormalizationIssue.TOTAL_INVALID,))
        extraction = extraction_for(document, total="twelve")
        ctx = make_ctx([], [document], results=[], extractions=[extraction])
        finding = the(incomplete_document(ctx))
        total = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_TOTAL)
        assert (total.value, total.currency) == ("twelve", None)


def test_currency_mismatch_quotes_total_in_document_currency() -> None:
    document = doc("a", total="250.00", currency="ILS")
    extraction = extraction_for(document, total="\u20aa250.00", currency="ILS")
    excluded = [
        ExcludedDocument(
            document_id=document.document_id, reasons=(DocumentExclusion.CURRENCY_MISMATCH,)
        )
    ]
    ctx = make_ctx([], [document], results=[], excluded=excluded, extractions=[extraction])
    finding = the(incomplete_document(ctx))
    assert finding.severity is Severity.MEDIUM
    total = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_TOTAL)
    assert total.provenance is Provenance.AI_EXTRACTION
    assert (total.value, total.raw_value, total.currency) == ("250.00", "\u20aa250.00", "ILS")
    assert (total.quote, total.page, total.model) == ("\u20aa250.00", 1, "fake")
    currency = next(e for e in finding.evidence if e.field is EvidenceField.DOCUMENT_CURRENCY)
    assert currency.value == "ILS"
    assert evidence_of(finding, EvidenceField.AMOUNT_DIFFERENCE) == []
    assert all("250.00" not in v for v in finding.params.values())
    assert {e.currency for e in finding.evidence if e.currency} == {"ILS"}
