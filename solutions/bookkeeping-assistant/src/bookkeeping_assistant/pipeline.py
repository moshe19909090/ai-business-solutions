"""End-to-end review: CSV + documents -> extraction -> matching and rules -> `ReviewReport`.

Everything deterministic lives in `review.build_review_report`. This module only validates the
uploads, runs the (async, bounded-concurrency) extraction and hands the results over.
"""

import asyncio
import datetime as dt
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.base import Extractor, ExtractorConfigurationError
from bookkeeping_assistant.extraction.schema import ExtractionResult
from bookkeeping_assistant.ingestion import (
    IngestedDocuments,
    ParsedTransactions,
    UploadedFile,
    ingest_documents,
    parse_transactions_csv,
)
from bookkeeping_assistant.messages import Locale
from bookkeeping_assistant.review import ReviewReport, build_review_report


@dataclass(frozen=True, slots=True)
class PreparedReview:
    """Validated inputs, ready for extraction. Building one raises `IngestionError` on bad input."""

    transactions: ParsedTransactions
    documents: IngestedDocuments
    config: ReviewConfig
    locale: Locale


@dataclass(frozen=True, slots=True)
class ReviewOutput:
    report: ReviewReport
    transactions: ParsedTransactions


def prepare_review(
    csv_bytes: bytes,
    uploads: Sequence[UploadedFile],
    config: ReviewConfig,
    locale: Locale = Locale.EN,
) -> PreparedReview:
    """Validate the CSV and the documents using the declared regional format.

    Raises:
        IngestionError: the CSV or a document is malformed, unsupported or over a limit.
    """
    transactions = parse_transactions_csv(
        csv_bytes, date_order=config.regional.date_order, encoding=config.regional.csv_encoding
    )
    return PreparedReview(
        transactions=transactions,
        documents=ingest_documents(uploads),
        config=config,
        locale=locale,
    )


async def run_review(
    prepared: PreparedReview,
    extractor: Extractor,
    *,
    concurrency: int = 4,
    on_extracted: Callable[[int, int], None] | None = None,
) -> ReviewOutput:
    """Extract every unique document, then build the report.

    `on_extracted(done, total)` is called after each document. A per-document extraction
    failure is kept in the report; `ExtractorConfigurationError` aborts the review.
    """
    documents = prepared.documents.documents
    gate = asyncio.Semaphore(concurrency)
    done = 0

    async def extract(index: int) -> tuple[int, ExtractionResult]:
        nonlocal done
        async with gate:
            result = await extractor.extract(documents[index])
        done += 1
        if on_extracted is not None:
            on_extracted(done, len(documents))
        return index, result

    try:
        # A TaskGroup cancels the remaining extractions as soon as one fails, so a rejected API
        # key does not keep costing money for every other document.
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(extract(i)) for i in range(len(documents))]
    except* ExtractorConfigurationError as problem:
        raise problem.exceptions[0] from None
    results = [task.result()[1] for task in tasks]

    report = build_review_report(
        prepared.transactions,
        [d.metadata for d in documents],
        prepared.documents.duplicates,
        results,
        prepared.config,
        report_id=f"R-{uuid.uuid4().hex[:12]}",
        generated_at=dt.datetime.now(dt.UTC),
        locale=prepared.locale,
    )
    return ReviewOutput(report=report, transactions=prepared.transactions)
