"""Phase 5 assembly: the review report.

`build_review_report` is pure. It normalizes the extractions, matches transactions to documents,
runs the validation rules and packages everything with the inputs' fingerprints. The same inputs
in any order give the same report, apart from `report_id` and `generated_at`. The locale changes
rendered text only (titles, explanations, labels, coded values, the disclaimer, the direction).
"""

import datetime as dt
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import Field, field_validator

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.schema import ExtractionResult
from bookkeeping_assistant.ingestion import DuplicateUpload, ParsedTransactions
from bookkeeping_assistant.matching import ExcludedDocument, match_transactions
from bookkeeping_assistant.messages import Locale, TextDirection, render, text_direction
from bookkeeping_assistant.models import (
    DomainModel,
    Finding,
    FindingType,
    MatchResult,
    NonEmptyStr,
    NormalizedDocument,
    Severity,
    SourceDocument,
)
from bookkeeping_assistant.normalization import normalize_extraction
from bookkeeping_assistant.validation import RuleContext, run_rules

REPORT_SCHEMA_VERSION: Final = "1"


class ReportInputs(DomainModel):
    """Fingerprints of what the report was built from."""

    csv_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_count: int = Field(ge=0)
    documents: tuple[SourceDocument, ...] = Field(description="Sorted by ID.")
    duplicate_uploads: tuple[DuplicateUpload, ...] = Field(description="Sorted by upload index.")


class FindingTypeCounts(DomainModel):
    """Findings per type. Every type is listed, zeros included."""

    missing_document: int = Field(ge=0)
    amount_mismatch: int = Field(ge=0)
    duplicate_document: int = Field(ge=0)
    ambiguous_match: int = Field(ge=0)
    incomplete_document: int = Field(ge=0)
    unmatched_document: int = Field(ge=0)


class SeverityCounts(DomainModel):
    """Findings per severity. Every severity is listed, zeros included."""

    high: int = Field(ge=0)
    medium: int = Field(ge=0)
    low: int = Field(ge=0)
    info: int = Field(ge=0)


class ReportSummary(DomainModel):
    total: int = Field(ge=0)
    by_type: FindingTypeCounts
    by_severity: SeverityCounts


class ReviewReport(DomainModel):
    schema_version: Literal["1"] = REPORT_SCHEMA_VERSION
    report_id: NonEmptyStr
    generated_at: dt.datetime = Field(description="Timezone-aware, UTC.")
    locale: Locale
    direction: TextDirection
    disclaimer: NonEmptyStr
    config: ReviewConfig
    inputs: ReportInputs
    extractions: tuple[ExtractionResult, ...] = Field(description="Sorted by document ID.")
    documents: tuple[NormalizedDocument, ...] = Field(description="Sorted by document ID.")
    matches: tuple[MatchResult, ...] = Field(description="One per outflow, in CSV row order.")
    excluded_documents: tuple[ExcludedDocument, ...]
    findings: tuple[Finding, ...]
    summary: ReportSummary

    @field_validator("generated_at")
    @classmethod
    def _require_utc(cls, value: dt.datetime) -> dt.datetime:
        if value.utcoffset() != dt.timedelta(0):
            raise ValueError("generated_at must be timezone-aware and in UTC")
        return value


def summarize(findings: Sequence[Finding]) -> ReportSummary:
    by_type = dict.fromkeys(FindingType, 0)
    by_severity = dict.fromkeys(Severity, 0)
    for finding in findings:
        by_type[finding.type] += 1
        by_severity[finding.severity] += 1
    return ReportSummary(
        total=len(findings),
        by_type=FindingTypeCounts(**{t.value: n for t, n in by_type.items()}),
        by_severity=SeverityCounts(**{s.value: n for s, n in by_severity.items()}),
    )


def build_review_report(
    transactions: ParsedTransactions,
    documents: Sequence[SourceDocument],
    duplicate_uploads: Sequence[DuplicateUpload],
    extractions: Sequence[ExtractionResult],
    config: ReviewConfig,
    *,
    report_id: str,
    generated_at: dt.datetime,
    locale: Locale = Locale.EN,
) -> ReviewReport:
    """Build the review report.

    Raises:
        ValueError: the ID sets of the inputs disagree (see `RuleContext.build`), or
            `generated_at` is not timezone-aware UTC.
    """
    if {d.id for d in documents} != {e.document_id for e in extractions}:
        raise ValueError("extractions and source documents must cover the same documents")
    normalized = [
        normalize_extraction(result, date_order=config.regional.date_order)
        for result in extractions
    ]
    ordered = sorted(transactions.transactions, key=lambda t: (t.row_number, t.id))
    outcome = match_transactions(ordered, normalized, config)
    ctx = RuleContext.build(
        transactions=ordered,
        sources=documents,
        extractions=extractions,
        documents=normalized,
        matching=outcome,
        duplicate_uploads=duplicate_uploads,
        config=config,
        locale=locale,
    )
    findings = run_rules(ctx)
    return ReviewReport(
        report_id=report_id,
        generated_at=generated_at,
        locale=locale,
        direction=text_direction(locale),
        disclaimer=render("report.disclaimer", locale=locale),
        config=config,
        inputs=ReportInputs(
            csv_sha256=transactions.sha256,
            transaction_count=len(ordered),
            documents=ctx.sources,
            duplicate_uploads=ctx.duplicate_uploads,
        ),
        extractions=ctx.extractions,
        documents=ctx.documents,
        matches=outcome.results,
        excluded_documents=outcome.excluded_documents,
        findings=findings,
        summary=summarize(findings),
    )
