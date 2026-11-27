# Requirements for a right-to-left (RTL) UI

A future UI will show the review report to Hebrew-reading bookkeepers (and may later add other
RTL languages). The RTL frontend itself is **out of scope** for this project today. This page
fixes what the data already guarantees and what a UI must do.

## Contract now (guaranteed by the JSON)

- `locale` and `direction` tell the UI the report language and writing direction. They come from
  the message catalog (`en`/`ltr`, `he`/`rtl`).
- Rendered text (`title`, `explanation`, evidence `label`, coded `value`, `disclaimer`) is in
  the report locale and contains no bidirectional control characters of its own.
- In an RTL catalog, every substituted parameter value is wrapped in a left-to-right isolate
  (U+2066 ... U+2069), so `-120.00` and `ILS` keep their order inside a Hebrew sentence.
- Stored text values (`value`) are NFC, in their original script, with bidirectional controls
  removed. `raw_value` keeps the original text when it differs.
- Money is a plain decimal string with an ISO `currency`; there is no symbol and no localized
  digits in the data. Dates are ISO (`2026-03-05`).
- Parameters in `params` are locale-neutral tokens. Free text (vendor, description, filename,
  quote) appears only in evidence.
- Finding IDs, order and counts do not depend on the locale.

## UI later (requirements for the frontend)

### Document and direction

- Set `<html lang>` and `<html dir>` from the report `locale` and `direction`.
- Every field that shows user content (vendor, description, filename, quote, raw values) gets
  `dir="auto"` or is wrapped in `<bdi>`, because its language can differ from the interface
  language.
- Show a mixed Hebrew/English name (for example a Hebrew business name with a Latin brand) as
  one unit. Never split it across lines or elements, and never reorder it.

### Numbers, dates and IDs

- Show amounts, IDs, dates and hashes in a left-to-right isolate (`<bdi dir="ltr">` or
  `unicode-bidi: isolate` with `direction: ltr`), with tabular numerals
  (`font-variant-numeric: tabular-nums`) so columns align.
- Keep the ISO currency code next to the amount (`-120.00 ILS`).
- Format numbers and dates by the **UI locale**, never by the document's language. A Hebrew
  receipt does not mean ILS or a day-first date; the declared account and regional format
  decide how inputs were read.
- Arabic-Indic or other native digits may be shown only through a locale formatter applied at
  display time. Never store them or send them back.

### Layout

- Use CSS logical properties (`margin-inline-start`, `padding-inline-end`, `inset-inline-*`,
  `text-align: start`, `border-inline-*`), not `left`/`right`.
- Mirror direction-bearing UI: navigation, back/forward arrows, progress and step indicators,
  sidebars, table column order for the primary reading flow.
- Do not mirror: numbers and their order, charts' time axes, play or media controls, logos,
  and icons that depict real objects (a clock, a phone).
- Keep truncation and ellipsis working in both directions (`text-overflow: ellipsis` with
  `dir="auto"` content).

### Fonts and type

- Use a Hebrew-capable stack with fallbacks, for example `"Noto Sans Hebrew"`, then a system
  Hebrew font. Add `"Noto Sans Arabic"` for Arabic text preserved from documents.
- Do not use italics for Hebrew (or Arabic); use weight or color for emphasis instead.
- Do not apply letter-spacing to Hebrew or Arabic text. Avoid all-caps transforms for them.

### Copy and export

- Copy-to-clipboard strips directional isolates (U+2066 to U+2069) and other bidi controls
  that the renderer added, so pasted amounts and sentences are clean.
- CSV export is UTF-8 **with a BOM** so spreadsheet apps detect Hebrew correctly. Keep the
  column headers in English.
- CSV export must guard against formula injection: a cell that starts with `=`, `+`, `-`,
  `@`, tab or carriage return is prefixed with an apostrophe (or otherwise neutralized).
  Take care that negative amounts, which are numeric, are not broken by the guard: apply it
  to text columns only.

### Accessibility and testing

- Screen readers need correct `lang` on spans whose language differs from the page.
- Test with real Hebrew and mixed Hebrew/English/Latin-digit strings, negative amounts, long
  names, and NFD-form input.
