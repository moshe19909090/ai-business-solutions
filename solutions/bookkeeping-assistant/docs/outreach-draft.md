# Outreach draft (not sent)

**Subject:** Faster month-end receipt matching for your bookkeeping team?

Hi [Name],

Many bookkeeping firms lose hours each month matching bank lines to receipts and chasing the gaps. I built a small tool that takes one client's bank export plus their receipts and invoices (PDF, JPG, PNG) and returns a short list of what needs a human look:

- bank transactions with no receipt among the uploads
- amounts that differ between the bank and the document
- duplicate uploads and possible duplicate receipts
- matches that are ambiguous (it flags them rather than guessing)
- unreadable or incomplete documents

Each item shows its evidence (bank row, the file, what the AI read from it, and the computed difference), and you can download the list as CSV. It also works in Hebrew with ILS accounts. It only makes suggestions; nothing is written to your books.

**Pilot offer:** I would like to run it with you on a few past months of one client's data, free of charge, in exchange for 30 minutes of feedback. We start with data you are comfortable sharing, and I will explain exactly how documents are processed before anything is uploaded.

It is an early version, and I have not yet measured accuracy on real client documents, which is what the pilot is for. Would a 20-minute demo this week or next be useful?

[Your name]
