# Golden end-to-end sets

`english/` (15 transactions, 14 documents, 15 uploads incl. one byte-identical copy) and `hebrew/`
(16 transactions, 16 documents, 17 uploads). USD account, default thresholds, MDY dates, English
CSV headers plus a `transaction_id` column (so IDs survive shuffling). Documents are ASCII
placeholders; `extractions/<sha256>.json` is what `FakeExtractor` returns (a document with no file
there is a failed extraction on purpose). An upload's label is its filename up to the first `-`.

`expected_findings.json` is hand-written from docs/contracts.md, in contract order. Optional
`hints_may_include` lists hints the contract does not clearly require or forbid.

Contract-silent choices the rules owner (A) must confirm:
- A document excluded from matching or failed/unreadable gets INCOMPLETE but no UNMATCHED finding.
- Both documents of a probable duplicate with no transaction also get UNMATCHED (info).
- An outflow exactly at the threshold (75.00) is MISSING ("at or above").
- A date-ambiguous document gets no finding of its own; only a `date_ambiguous` hint.
- Hebrew `hebrew/transactions.csv` row H16 starts with a raw U+202E on purpose.
- HD09 (transliterated pair) is expected UNMATCHED, not ambiguous (a single candidate cannot be ambiguous).
