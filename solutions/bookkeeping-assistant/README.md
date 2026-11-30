# Bookkeeping Exception Assistant

> **Status: Phase 5 of 7 (review rules and report).** Not yet runnable
> as a service, and there is no OpenAI integration yet.

A local tool for independent US bookkeeping firms. You give it one client's bank-transaction
export plus supporting documents (receipts, invoices). It returns a list of transactions and
documents that **need human review**:

- possibly missing receipts
- amount mismatches between a transaction and its document
- possible duplicate documents
- ambiguous transaction-to-document matches
- missing or incomplete document information

## What it is not

- **Not an accounting, audit, tax, or legal authority.** Every finding is a suggestion for a
  human to review.
- **It never modifies accounting records.** Nothing is written back to any accounting system.
- Thresholds such as the $75 missing-receipt default are configurable heuristics, not tax
  guidance.

## Design principles

- **LLM extracts, code decides.** An LLM reads documents into raw text fields (Phase 6). All
  money parsing, matching, and rule checks are deterministic Python.
- **Money is `Decimal`, never `float`.** Amounts serialize to JSON as strings (`"12.30"`).
  Ambiguous formats such as `1.234,56` are rejected, never guessed.
- **Every finding carries evidence**, labelled by provenance: bank export, AI extraction, or
  computed.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
cd solutions/bookkeeping-assistant
uv sync                       # create .venv and install dependencies

uv run pytest                 # tests
uv run ruff check .           # lint
uv run ruff format --check .  # formatting
uv run mypy src tests         # type check (strict mode, configured in pyproject.toml)
```

## Layout (current)

```
src/bookkeeping_assistant/
  money.py    strict amount parsing (parse_amount) and the Money type
  models.py   domain models and enums (transactions, documents, matches, findings, evidence)
  config.py   ReviewConfig: thresholds, date windows, scoring weights
  ingestion.py  transactions CSV parsing, upload validation (signatures, limits), hashing
  extraction/
    schema.py   strict extraction contract (raw strings + quotes) and ExtractionResult
    base.py     Extractor protocol and FakeExtractor (offline, fixtures keyed by SHA-256)
  normalization.py  deterministic parsing of extracted fields into NormalizedDocument
  matching.py   deterministic scoring and conservative one-to-one assignment
  profiles.py   account profile (currency) and declared regional format
  messages.py   message catalog loading and rendering (English and Hebrew)
  locales/      en.json, he.json: reviewer-facing wording per report language
  text.py       language-agnostic text handling (Unicode normalization, scripts)
  validation.py review rules that produce findings
  review.py     builds the ReviewReport
docs/         contracts, report contract, RTL UI requirements
tests/unit/   unit tests for the above
tests/fixtures/  synthetic test data only
```

## Language and locale support

Three things are kept separate:

- **Account currency**: `USD` or `ILS`. Every transaction is in this currency. Nothing is ever
  converted; documents in another currency are not matched. An ILS account requires explicit
  money thresholds (there are no ILS defaults).
- **Regional format**, declared by the user and never guessed: date order (`mdy` or `dmy`),
  CSV encoding (`utf-8`, `utf-16` or `windows-1255`) and number format (`1,234.56`). CSV
  column names must be in English.
- **Report locale**: `en` or `he`. It changes the wording of the report only, never parsing,
  matching or findings.

Support levels:

- **Hebrew and English: supported**, meaning the acceptance suite in `tests/acceptance/` passes: all supported Hebrew
  scenarios pass, there are zero false matches on the negative controls, the golden scenarios
  pass (including shuffled and NFD variants), and there is no English regression.
- **Arabic, Russian, Chinese and other scripts: preservation only.** Text is preserved end to
  end. There is no claim about match quality.

Document amounts: labels on documents may use `₪`, `ILS`, `NIS` or `ש"ח`. A `$` on an amount
that conflicts with the stated currency is flagged as `currency_ambiguous`. Vendor keys made
only of digits are kept.

Known limitations:

- Hebrew and Latin names are not transliterated or matched. Names in different scripts are
  "not comparable" and are never matched automatically.
- Partial-name rule: for non-Latin names, a document word missing from the bank text caps the
  similarity below the match threshold.
- English (Latin) vendor keys keep the earlier character-ratio behaviour.
- Arabic, Chinese and Russian text is preserved only.
- Filenames are still folded to ASCII.

Not supported yet: Hebrew CSV column headers, other currencies and currency conversion, decimal-comma
number formats, non-English month names, and a right-to-left UI (the report JSON is ready for
one; see `docs/rtl-ui-requirements.md`). See also `docs/report-contract.md`.

## Transactions CSV format

Encoded as declared in the regional format (`utf-8` by default, a BOM is fine; `utf-16` or `windows-1255`), with a header row. A UTF-16 BOM is detected automatically. A file declared as `windows-1255` that is really UTF-8 is rejected, not guessed. Column names are case-insensitive; order does not matter.

| Column | Required | Format |
|---|---|---|
| `date` | yes | `YYYY-MM-DD`, or `MM/DD/YYYY` / `DD/MM/YYYY` according to the declared date order (`mdy` by default) |
| `description` | yes | non-empty text |
| `amount` | yes | US format; negative = money out. `$`, `1,234.56`, and `(12.00)` accepted; U+2212 minus and trailing minus (`45.90-`) are accepted; `$` is the only currency symbol accepted in CSV amounts (`₪` and others are rejected) |
| `transaction_id` | no | 1-64 chars: letters, digits, `. _ : -`. Must be unique. If blank, an ID is derived from the line number |

Extra columns are kept as evidence but otherwise ignored. Limits: 5 MB, 2,000 rows. Documents: PDF, PNG, or JPEG (detected by file signature), up to 25 files of 10 MB each. Byte-identical uploads are processed once and reported as duplicates.

## Data handling

Use **synthetic data only** in this repository. Never commit real client exports, receipts, or
reports. `local-data/` is git-ignored for local experiments.
