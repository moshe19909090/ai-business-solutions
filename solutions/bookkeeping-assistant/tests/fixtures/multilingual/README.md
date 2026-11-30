# Multilingual acceptance scenarios

`scenarios.toml` is the manifest behind `tests/acceptance/test_multilingual_acceptance.py`. Each
`[[scenario]]` is one test, named by its ID (`ML-01` ... `ML-30`, plus `ML-26b`). All data is
synthetic (fictional merchants such as סופר דוגמה and SAMPLE COFFEE).

## Scenario fields

| Field | Meaning |
|---|---|
| `layer` | `ingestion`, `normalization`, `matching` or `report` |
| `support_level` | `supported` (Hebrew, a quality claim), `preservation_only` (text survives, no match-quality claim), `contract` (language-independent behaviour) |
| `status` | `pass`, `known_gap` (strict xfail), `pending_phase5` (strict xfail, needs `review.py`) |
| `fix_owner` | Who owns the defect while the status is not `pass` (`B` = i18n core, `A` = rules and report, `none`) |

A strict xfail that starts passing turns the run red (XPASS). Then flip the status to `pass`.
Never edit an expectation to make a scenario pass: a failing scenario is a defect for its owner.

## Cases (`[[scenario.cases]]`, all must hold)

- `op = "csv"`: `csv` (text), `codec` (default utf-8), `declared` (default utf-8),
  `date_order`, `outcome` (`ok`/`error`), `rows` (date, description, amount, `raw_<column>`),
  `no_bidi_in_description`, `error_column`, `error_message_contains_any`.
- `op = "normalize"`: `fields` (extraction values over a clean base receipt), `null_fields`,
  `date_order`, expectations `vendor`, `vendor_key_nonempty`, `vendor_is_nfc_of_field`,
  `vendor_keeps_niqqud`, `currency` (`""` = unknown), `total`, `document_date`,
  `document_type`, `issues_exact`, `issues_include`, `issues_exclude`.
- `op = "vendor_keys"`: `values`, `relation` (`equal`/`distinct`), `nfd_indexes`.
- `op = "match"`: `transactions`, `documents` (label, vendor, date, total, currency, type),
  `config` (`account_currency`, thresholds), `expect` (`status`, `status_not`, `status_in`,
  `document`), `candidate_assumptions`, `excluded`.
- `op = "report"`: `csv`, `documents`, `expect_findings` (exact, ordered), `json_contains`,
  `evidence_contains`, `hygiene_strings`. Calls `review.build_review_report`.

Invisible characters and NFD strings are written as `\uXXXX` escapes (a fixture test rejects raw
format characters). Documents are built in memory from ASCII placeholder bytes.

## Expectations that go beyond docs/contracts.md (taken from the approved plan)

- ML-21 also expects `קבלה` to be a receipt (plan gap G9).
- ML-10 expects `02.03.2026` to be rejected under MDY and accepted under DMY.
- ML-24 accepts `unmatched` or `ambiguous`, but requires the `vendor_not_comparable`
  assumption on the candidate.
