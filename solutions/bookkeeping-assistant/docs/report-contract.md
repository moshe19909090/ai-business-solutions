# ReviewReport: what the JSON means

This page explains the review report for the people who read it or build on it. The exact
field list is in `contracts.md`; this page explains how to read it. The report lists items that
**may need a bookkeeper's review**. It is not an accounting, audit, tax or legal conclusion, and
it never changes any records.

## Top-level fields

| Field | Meaning |
|---|---|
| `schema_version`, `report_id`, `generated_at` | Report identity. Two reports from the same inputs are identical except `report_id` and `generated_at`. |
| `locale`, `direction` | Language of the rendered text (`en`, `he`) and its writing direction (`ltr`, `rtl`). |
| `disclaimer` | The standard limits statement, in the report language. Show it with the report. |
| `config` | Thresholds, date windows and weights used, plus `account` and `regional`. |
| `inputs` | SHA-256 of the CSV, transaction count, source documents and duplicate uploads. |
| `extractions`, `documents`, `matches`, `excluded_documents` | What was read from each document, how it was matched, and which documents were not used for matching and why. |
| `findings` | The review list. |
| `summary` | Counts per finding type and per severity, zeros included. |

## Three different "languages": do not mix them up

| Concept | Where | What it controls |
|---|---|---|
| **Account** | `config.account` | The currency of every bank transaction: `USD` or `ILS`. |
| **Regional format** | `config.regional` | How the *inputs* are read: date order (`mdy`/`dmy`), CSV encoding (`utf-8`, `utf-16`, `windows-1255`), number format (`1,234.56`). The user declares it; it is never guessed. |
| **Report locale** | `locale` | Only the wording of the output (`title`, `explanation`, evidence `label`, coded evidence `value`, `disclaimer`). |

The report locale never changes parsing, matching, findings, IDs or order. Hebrew text in a
document does not imply ILS or day-first dates.

## Currency: nothing is converted

Every transaction is in the account currency. For each document:

- same currency as the account: eligible for matching;
- currency unknown: eligible, flagged with the `currency_unconfirmed` hint (it was compared as
  the account currency);
- a different currency: not used for matching, and an incomplete-document finding is raised.

Amounts are never converted. In text, money is always written as an amount plus an ISO code,
for example `-120.00 ILS`, never with a symbol. Thresholds (`missing_document_threshold`,
`high_severity_delta`) are in the account currency; an ILS account must set them explicitly.

## Findings

Each finding has:

| Field | Meaning |
|---|---|
| `id` | Stable ID (`F-` plus a hash of the rule and the items involved). |
| `type` | `missing_document`, `amount_mismatch`, `duplicate_document`, `ambiguous_match`, `incomplete_document` or `unmatched_document`. |
| `message`, `params` | The wording key and its locale-neutral parameters (amounts, ISO codes, ISO dates, counts). A parameter is never free text. |
| `title`, `explanation` | The wording, rendered from `message` and `params` in the report locale. |
| `severity` | A **review priority**, not a risk level: `high` = "Review first", `medium` = "Review", `low` = "Low priority", `info` = "For information". |
| `hints` | Caveats and possible explanations (see below). |
| `next_action` | One suggested step for the reviewer. |
| `rule` | `rule_id`, `rule_version` and `parameters`: the configuration values the rule read, as strings. |
| `transaction_ids`, `document_ids`, `evidence` | What the finding is about, and the facts behind it. |

Hints:

| Hint | Meaning |
|---|---|
| `tip_possible` | The bank amount is above the total by a tip-sized amount. |
| `lower_bank_amount` | The bank amount is below the total: possibly a partial payment, discount or credit. |
| `currency_unconfirmed` | The document's currency could not be confirmed. |
| `date_ambiguous` | A date can be read more than one way. It was read with the declared date order. |
| `vendor_not_comparable` | The vendor names use different writing systems and could not be compared. |

**Ambiguous dates** never create a finding of their own. Look for the `date_ambiguous` hint on
findings that use that date. Check the date before relying on a date-based match.

**Vendor names are not comparable across scripts.** A bank description in Latin letters and a
vendor written in Hebrew cannot be compared by the tool (there is no transliteration). Such a
match relies on amount and date only; it is never assigned automatically, and the finding
carries `vendor_not_comparable`.

## Evidence

Evidence is the proof behind a finding. Every item says where it came from.

| Field | Meaning |
|---|---|
| `provenance` | `bank_export`, `upload`, `ai_extraction` or `computed`. |
| `field`, `label` | What the value is. The label is wording in the report language. |
| `value` | The display form, in its original script (NFC, bidirectional controls removed). Money is a plain decimal string with `currency` set. |
| `raw_value` | The verbatim cell or extracted text, present only when it differs from `value`. |
| `code` | Present when the value is a code (a problem found, an exclusion reason, an extraction status). `value` is then the rendered wording of that code. |
| `currency` | ISO code for money values. |
| `quote`, `page`, `model` | Only for `ai_extraction` values: the text the AI quoted, the page, and the model. These values are **AI-read** and may be inaccurate. Check them against the document. |
| `source_ref` | A pointer such as `csv:row:7` or `doc:<id>:total`. |

Vendor names, descriptions, filenames and quotes appear **only in evidence**, never in
`params`. Explanations are written to make sense without a vendor name.

## Scores are heuristic

Match scores and similarity values are heuristics that rank candidates. They are **not
probabilities** and are not a confidence percentage. Do not read 0.9 as "90% likely".

## Wording guide

- Say: possible, may, could not confirm, needs review, AI-read, not found among the uploaded
  documents.
- Do not say: error, wrong, incorrect, fraud, suspicious, violation, invalid, failed,
  confidence %, "the receipt says".
- Severity is a review priority. Never describe it as risk.
- Hebrew wording follows the same rules (for example "ייתכן", "לבדיקה", "קריאת AI"), uses
  bookkeeping vocabulary (תנועה, מסמך, סך הכול, זיכוי) and contains no bidirectional
  control characters; the renderer isolates parameter values.

## Worked example

A Hebrew report (`locale: "he"`) for an ILS account. A bank outflow had no document. One
uploaded invoice whose AI-read vendor is in Latin letters was close but not chosen; it appears
as evidence only, because `missing_document` findings keep such candidates in evidence and not
in `document_ids`. This is a trimmed example. Isolates around parameter values are shown as the
JSON escapes `\u2066` and `\u2069`.

```json
{
  "schema_version": "1",
  "locale": "he",
  "direction": "rtl",
  "config": {
    "account": {"currency": "ILS"},
    "regional": {"date_order": "dmy", "csv_encoding": "utf-8", "number_format": "1,234.56"}
  },
  "findings": [
    {
      "id": "F-0123456789abcdef",
      "type": "missing_document",
      "message": "missing_document",
      "params": {"amount": "-420.00", "currency": "ILS", "date": "2026-03-05", "threshold": "250.00"},
      "title": "ייתכן שחסר מסמך",
      "explanation": "בין המסמכים שהועלו לא נמצא מסמך שמתאים לתשלום יוצא זה על סך \u2066-420.00\u2069 \u2066ILS\u2069 בתאריך \u20662026-03-05\u2069. תשלומים יוצאים של \u2066250.00\u2069 \u2066ILS\u2069 ומעלה ללא מסמך מוצגים לבדיקה.",
      "severity": "medium",
      "hints": ["vendor_not_comparable"],
      "next_action": "request_document",
      "rule": {
        "rule_id": "missing_document",
        "rule_version": "1",
        "parameters": {"missing_document_threshold": "250.00"}
      },
      "transaction_ids": ["T-7"],
      "document_ids": [],
      "evidence": [
        {
          "provenance": "bank_export",
          "field": "transaction.description",
          "label": "תיאור בבנק",
          "value": "חשמל ושירותים בע״מ",
          "source_ref": "csv:row:7:col:description"
        },
        {
          "provenance": "bank_export",
          "field": "transaction.amount",
          "label": "סכום בבנק",
          "value": "-420.00",
          "raw_value": "(420.00)",
          "currency": "ILS",
          "source_ref": "csv:row:7:col:amount"
        },
        {
          "provenance": "ai_extraction",
          "field": "document.vendor",
          "label": "ספק (קריאת AI)",
          "value": "Electra Supplies Ltd",
          "quote": "Electra Supplies Ltd",
          "page": 1,
          "model": "model-name",
          "source_ref": "doc:D-1:vendor"
        }
      ]
    }
  ]
}
```

Reading the example: the vendor names are in different scripts (Hebrew in the bank text, Latin
in the AI-read value), so the report carries `vendor_not_comparable`. The names appear only in
evidence. The explanation uses amounts and an ISO code only.
