# Before a real customer pilot

Must do
1. **Run the live path.** `RUN_LIVE_TESTS=1 ... pytest tests/live`, then the demo with `EXTRACTOR=openai`. This has not been run yet (no API key was available during development).
2. **Measure accuracy on real documents** (with the customer's consent): total, date, vendor and currency hit rates; tune the prompt and pick the model by cost.
3. **Decide the `$` policy.** Today a bare `$` is never assumed USD, so US receipts without "USD" get a low "currency not confirmed" note each. Options: accept, or let a USD account treat `$` as USD (a financial-rule change that needs sign-off).
4. **Data handling.** Customer documents go to OpenAI. Agree terms, retention (we send with `store=false`), and where the app runs. Add authentication, HTTPS, per-client isolation and persistence/deletion before any non-synthetic data.
5. **Real CSV formats.** Test the customer's bank/card exports (column names, date order, encodings). Today: English headers `date, description, amount`.
6. **Limits.** 25 documents, 10 MB each, 2,000 rows per review. Multi-page and large batches need testing.

Should do
- Persist reviews; let reviewers mark findings resolved; per-finding export to the customer's accounting tool.
- Tune thresholds with the customer (the $75 and ILS thresholds are heuristics).
- Monitoring and cost cap per review.
