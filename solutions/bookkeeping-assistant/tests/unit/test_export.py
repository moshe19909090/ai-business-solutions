import csv
import datetime as dt
import io

import pytest

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.export import CSV_BOM, CSV_COLUMNS, neutralize_formula, report_to_csv
from bookkeeping_assistant.ingestion import parse_transactions_csv
from bookkeeping_assistant.messages import Locale
from bookkeeping_assistant.review import build_review_report


@pytest.mark.parametrize("value", ["=1+1", "+1", "-1", "@SUM(A1)", "\tx", "\rx"])
def test_formula_starts_are_neutralized(value: str) -> None:
    assert neutralize_formula(value) == "'" + value


@pytest.mark.parametrize("value", ["", "plain", "Café", "סופר", "a=b"])
def test_ordinary_text_is_untouched(value: str) -> None:
    assert neutralize_formula(value) == value


def build(csv_text: str, locale: Locale = Locale.EN) -> str:
    parsed = parse_transactions_csv(csv_text.encode())
    report = build_review_report(
        parsed,
        [],
        [],
        [],
        ReviewConfig(),
        report_id="R-T",
        generated_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        locale=locale,
    )
    return report_to_csv(report, parsed)


def rows(text: str) -> list[dict[str, str]]:
    assert text.startswith(CSV_BOM)
    return list(csv.DictReader(io.StringIO(text.removeprefix(CSV_BOM))))


def test_csv_has_bom_english_headers_and_one_row_per_finding() -> None:
    text = build("date,description,amount\n2026-03-01,ACME,-120.00\n2026-03-02,Bakery,-5.00\n")
    parsed = rows(text)
    assert tuple(parsed[0]) == CSV_COLUMNS
    assert len(parsed) == 1  # the $5 outflow is under the threshold
    assert parsed[0]["type"] == "missing_document"
    assert parsed[0]["transaction_amounts"] == "-120.00"  # numeric: never prefixed
    assert parsed[0]["account_currency"] == "USD"


def test_a_hostile_bank_description_is_neutralized_in_the_csv() -> None:
    text = build('date,description,amount\n2026-03-01,"=HYPERLINK(""http://x"")",-120.00\n')
    assert rows(text)[0]["transaction_descriptions"].startswith("'=")


def test_hebrew_report_exports_hebrew_wording() -> None:
    text = build("date,description,amount\n2026-03-01,סופר,-120.00\n", Locale.HE)
    row = rows(text)[0]
    assert row["transaction_descriptions"] == "סופר"
    assert row["type"] == "missing_document"
    assert any("א" <= c <= "ת" for c in row["title"])
