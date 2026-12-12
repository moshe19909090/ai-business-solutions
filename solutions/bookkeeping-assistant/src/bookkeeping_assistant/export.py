"""Report exports: JSON (the report itself) and a flat CSV for spreadsheets.

The CSV is UTF-8 with a BOM so Excel detects Hebrew, keeps English headers, and neutralizes
spreadsheet formulas in text cells (see `docs/rtl-ui-requirements.md`).
"""

import csv
import io
from collections.abc import Mapping
from typing import Final

from bookkeeping_assistant.ingestion import ParsedTransactions
from bookkeeping_assistant.messages import render
from bookkeeping_assistant.models import BankTransaction, Evidence
from bookkeeping_assistant.review import ReviewReport

CSV_BOM: Final = "﻿"
CSV_COLUMNS: Final = (
    "finding_id",
    "severity",
    "type",
    "title",
    "explanation",
    "next_step",
    "caveats",
    "transaction_ids",
    "transaction_dates",
    "transaction_descriptions",
    "transaction_amounts",
    "account_currency",
    "documents",
    "evidence",
)
_NUMERIC_COLUMNS: Final = frozenset({"transaction_amounts", "transaction_dates"})
_FORMULA_STARTS: Final = ("=", "+", "-", "@", "\t", "\r")
_SEPARATOR: Final = " | "


def neutralize_formula(value: str) -> str:
    """Prefix an apostrophe so a spreadsheet shows the text instead of evaluating it."""
    return f"'{value}" if value.startswith(_FORMULA_STARTS) else value


def report_to_csv(report: ReviewReport, transactions: ParsedTransactions) -> str:
    by_id: Mapping[str, BankTransaction] = {t.id: t for t in transactions.transactions}
    filenames = {d.id: d.filename for d in report.inputs.documents}
    locale = report.locale
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for finding in report.findings:
        txs = [by_id[i] for i in finding.transaction_ids if i in by_id]
        row = {
            "finding_id": finding.id,
            "severity": render(f"severity.{finding.severity.value}", locale=locale),
            "type": finding.type.value,
            "title": finding.title,
            "explanation": finding.explanation,
            "next_step": render(f"next_action.{finding.next_action.value}", locale=locale),
            "caveats": _SEPARATOR.join(
                render(f"hint.{hint.value}", locale=locale) for hint in finding.hints
            ),
            "transaction_ids": _SEPARATOR.join(finding.transaction_ids),
            "transaction_dates": _SEPARATOR.join(t.posted_date.isoformat() for t in txs),
            "transaction_descriptions": _SEPARATOR.join(t.description for t in txs),
            "transaction_amounts": _SEPARATOR.join(str(t.amount) for t in txs),
            "account_currency": report.config.account.currency,
            "documents": _SEPARATOR.join(filenames.get(d, d) for d in finding.document_ids),
            "evidence": _SEPARATOR.join(_evidence_line(e) for e in finding.evidence),
        }
        writer.writerow(
            [
                value if column in _NUMERIC_COLUMNS else neutralize_formula(value)
                for column, value in row.items()
            ]
        )
    return CSV_BOM + buffer.getvalue()


def _evidence_line(evidence: Evidence) -> str:
    unit = f" {evidence.currency}" if evidence.currency else ""
    return f"{evidence.label}: {evidence.value}{unit} [{evidence.provenance.value}]"
