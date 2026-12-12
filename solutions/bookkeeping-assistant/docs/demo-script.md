# 5-minute demo script

Setup: see the README quick start. For a live demo set `EXTRACTOR=openai`; otherwise the banner
will say "Demo mode" (recorded readings). Say which one you are showing.

## 1. The problem (0:00-0:45)
"At month end your team matches every card and bank line to a receipt. Missing receipts, duplicate
uploads, and amounts that do not quite match eat hours, and they are found late."

## 2. Upload (0:45-1:45)
Choose **USD account, English documents**, click **Load demo set**. Point out: one bank CSV, 11
files (PDF, PNG, JPEG), one deliberately blurry photo, one receipt uploaded twice. Click **Run Review**.

## 3. AI reading (1:45-2:30)
Watch "Reading documents... n of 10". "The AI only reads what is printed. Matching and every rule
are plain, testable code. Nothing is converted or guessed." Open the **Documents** tab: vendor, date,
total as read.

## 4. The exception report (2:30-4:15), tab **Exceptions**
- **Possibly missing document** x3 (Riverside Hardware 240.00, Acme Cloud 75.00, Westside Laundry 88.00).
- **Possible amount difference**: Blue Heron Diner, bank 52.50 vs receipt 48.30, "could be a tip".
- **More than one possible match**: Green Leaf Market has two same-price receipts one day apart, so
  nothing is auto-picked. Same for the book store receipt that exists twice.
- **Same file uploaded more than once** and **Possible duplicate documents**.
- **Document needs checking**: the blurry photo ("upload a clearer copy") and the euro receipt on a
  dollar account (never converted).
- Open **Show evidence** on one finding: bank row, uploaded file, AI-read values with the quote, and
  computed differences, each labelled by source.
- **Transactions** tab: only 3 are confirmed matches; the rest are visibly not.

## 5. Hebrew and shekels (4:15-4:45)
Load **ILS account, Hebrew documents**, Run Review: RTL report in Hebrew, same rules, shekel thresholds.

## 6. Take it away (4:45-5:00)
Click **Download CSV** (opens in Excel with Hebrew intact). "Everything is a suggestion for your
bookkeeper; nothing is written to your books."

## Expected results (also asserted in tests/integration/test_api_demo.py)
USD/English: 12 findings (2 review first, 8 review, 1 low, 1 info), 3 confirmed matches.
ILS/Hebrew: 6 findings (1 review first, 4 review, 1 info), 5 confirmed matches.
