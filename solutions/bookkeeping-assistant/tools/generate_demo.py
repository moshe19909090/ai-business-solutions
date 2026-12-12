"""Generate the synthetic demo datasets in `demo/` (documents, CSVs, recorded extractions).

Run only to regenerate; the outputs are committed, so a normal setup does not need this.

    uv run --group demo python tools/generate_demo.py

Everything here is invented: no real business, person or transaction. Each document is drawn
as a plausible receipt or invoice (PDF with real text, or a PNG/JPEG picture). Next to each
document the script records what a correct extraction looks like, as `extractions/<sha256>.json`.
That recording is used only by the offline `EXTRACTOR=fake` mode. With `EXTRACTOR=openai` the
documents are read live and nothing recorded is used.
"""

import datetime as dt
import hashlib
import io
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import matplotlib
from bidi import get_display
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT: Final = Path(__file__).resolve().parents[1] / "demo"
FONT_DIR: Final = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
REGULAR: Final = FONT_DIR / "DejaVuSans.ttf"
BOLD: Final = FONT_DIR / "DejaVuSans-Bold.ttf"
FIXED_DATE: Final = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
WIDTH, MARGIN, LINE = 560, 36, 34


@dataclass(frozen=True)
class Receipt:
    """One printed document. Strings are exactly what is printed (logical order)."""

    file: str  # file name, extension picks the format: .pdf .png .jpg
    kind: str  # printed document type, e.g. "Receipt" or "קבלה"
    vendor: str
    date: str  # as printed
    total: str  # amount as printed, with symbol/code, e.g. "$12.40"
    currency: str | None  # symbol or code as printed next to the amount
    rtl: bool = False
    number: str | None = None
    items: tuple[tuple[str, str], ...] = ()
    subtotal: str | None = None
    tax: str | None = None
    tip: str | None = None
    labels: tuple[str, str, str, str, str, str] = (
        "Date",
        "No.",
        "Subtotal",
        "Tax",
        "Tip",
        "TOTAL",
    )
    currency_note: str | None = (
        None  # printed footer naming the currency, e.g. "All amounts in USD"
    )
    blur: float = 0.0  # >0 draws a deliberately illegible photo
    unreadable: bool = False
    extra: tuple[str, ...] = field(default=())


EN_LABELS = ("Date", "No.", "Subtotal", "Tax", "Tip", "TOTAL")
HE_LABELS = ("תאריך", "מס'", "סכום ביניים", 'מע"מ', "טיפ", 'סה"כ')


def rows(r: Receipt) -> list[tuple[str, str, bool]]:
    """(label, value, bold) rows below the header, in reading order."""
    date_l, no_l, sub_l, tax_l, tip_l, tot_l = r.labels
    out: list[tuple[str, str, bool]] = [(date_l, r.date, False)]
    if r.number:
        out.append((no_l, r.number, False))
    out.extend((name, price, False) for name, price in r.items)
    if r.subtotal:
        out.append((sub_l, r.subtotal, False))
    if r.tax:
        out.append((tax_l, r.tax, False))
    if r.tip:
        out.append((tip_l, r.tip, False))
    out.append((tot_l, r.total, True))
    return out


def quote(label: str, value: str) -> str:
    return f"{label} {value}"


def extraction(r: Receipt) -> dict[str, object]:
    def f(value: str | None, source: str | None = None) -> dict[str, object] | None:
        if value is None:
            return None
        return {"value": value, "source_text": source or value, "page": 1}

    if r.unreadable:
        return {
            **dict.fromkeys(
                (
                    "vendor_name",
                    "document_date",
                    "total",
                    "subtotal",
                    "tax",
                    "tip",
                    "currency",
                    "document_number",
                )
            ),
            "document_type": f("unreadable", "unreadable"),
        }
    date_l, no_l, sub_l, tax_l, tip_l, tot_l = r.labels
    return {
        "document_type": f(r.kind),
        "vendor_name": f(r.vendor),
        "document_date": f(r.date, quote(date_l, r.date)),
        "total": f(r.total, quote(tot_l, r.total)),
        "subtotal": f(r.subtotal, quote(sub_l, r.subtotal)) if r.subtotal else None,
        "tax": f(r.tax, quote(tax_l, r.tax)) if r.tax else None,
        "tip": f(r.tip, quote(tip_l, r.tip)) if r.tip else None,
        "currency": f(r.currency, r.currency_note or quote(tot_l, r.total)) if r.currency else None,
        "document_number": f(r.number, quote(no_l, r.number)) if r.number else None,
    }


# ----------------------------------------------------------------------------- rendering


def shape(text: str, rtl: bool) -> str:
    """Visual order for a drawing library that has no bidi support."""
    return str(get_display(text, base_dir="R")) if rtl else text


def render_image(r: Receipt) -> Image.Image:
    lines = rows(r)
    extra = (*r.extra, *([r.currency_note] if r.currency_note else []))
    height = 150 + LINE * (len(lines) + len(extra)) + 60
    image = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(str(BOLD), 30)
    body = ImageFont.truetype(str(REGULAR), 21)
    bold = ImageFont.truetype(str(BOLD), 24)
    draw.text((WIDTH / 2, 44), shape(r.vendor, r.rtl), font=title, fill="black", anchor="mm")
    draw.text((WIDTH / 2, 84), shape(r.kind, r.rtl), font=body, fill="#444", anchor="mm")
    draw.line((MARGIN, 112, WIDTH - MARGIN, 112), fill="#999", width=2)
    y = 140
    for label, value, strong in lines:
        font = bold if strong else body
        left, right = (value, label) if r.rtl else (label, value)
        draw.text((MARGIN, y), shape(left, r.rtl), font=font, fill="black", anchor="lm")
        draw.text((WIDTH - MARGIN, y), shape(right, r.rtl), font=font, fill="black", anchor="rm")
        y += LINE
    for text in extra:
        draw.text((WIDTH / 2, y), shape(text, r.rtl), font=body, fill="#555", anchor="mm")
        y += LINE
    if r.blur:
        image = image.filter(ImageFilter.GaussianBlur(r.blur)).resize((WIDTH // 3, height // 3))
        image = image.resize((WIDTH, height))
    return image


def render_pdf(r: Receipt) -> bytes:
    pdf = FPDF(unit="mm", format=(90, 48 + 7 * len(rows(r))))
    pdf.set_creation_date(FIXED_DATE)
    pdf.set_producer("bookkeeping-assistant demo generator")
    pdf.add_font("DejaVu", "", str(REGULAR))
    pdf.add_font("DejaVu", "B", str(BOLD))
    pdf.set_margins(8, 8, 8)
    pdf.add_page()
    pdf.set_auto_page_break(False)
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 9, shape(r.vendor, r.rtl), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 6, shape(r.kind, r.rtl), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for label, value, strong in rows(r):
        pdf.set_font("DejaVu", "B" if strong else "", 11 if strong else 10)
        left, right = (value, label) if r.rtl else (label, value)
        pdf.cell(37, 7, shape(left, r.rtl), align="L")
        pdf.cell(0, 7, shape(right, r.rtl), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 8)
    for text in (*r.extra, *([r.currency_note] if r.currency_note else [])):
        pdf.cell(0, 6, shape(text, r.rtl), align="C", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def render(r: Receipt) -> bytes:
    if r.file.endswith(".pdf"):
        return render_pdf(r)
    buffer = io.BytesIO()
    image = render_image(r)
    if r.file.endswith(".png"):
        image.save(buffer, "PNG", optimize=False)
    else:
        image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


# ----------------------------------------------------------------------------- datasets


@dataclass(frozen=True)
class Dataset:
    name: str
    label: dict[str, str]
    profile: dict[str, object]
    csv: str
    receipts: tuple[Receipt, ...]
    copies: tuple[tuple[str, str], ...] = ()  # (new file name, existing file): byte-identical


USD_CSV = """date,description,amount,transaction_id
03/02/2026,SQ *SAMPLE COFFEE #0412,-12.40,T01
03/03/2026,OFFICE SUPPLY DEPOT,-182.50,T02
03/04/2026,BLUE HERON DINER,-52.50,T03
03/06/2026,RIVERSIDE HARDWARE,-240.00,T04
03/09/2026,ACME CLOUD HOSTING,-75.00,T05
03/09/2026,PAYROLL DEPOSIT,2500.00,T06
03/12/2026,GREEN LEAF MARKET,-58.00,T07
03/13/2026,LAKESIDE BOOKS,-23.75,T08
03/16/2026,WESTSIDE LAUNDRY,-88.00,T09
03/17/2026,EURO CAFE,-19.99,T10
"""

USD = Dataset(
    name="usd-en",
    label={"en": "USD account, English documents", "he": "חשבון דולרי, מסמכים באנגלית"},
    profile={
        "account_currency": "USD",
        "date_order": "mdy",
        "csv_encoding": "utf-8",
        "locale": "en",
    },
    csv=USD_CSV,
    receipts=(
        Receipt(
            "sample-coffee.pdf",
            "Receipt",
            "Sample Coffee Co.",
            "Mar 2, 2026",
            "$12.40",
            "$",
            number="4471",
            items=(("Latte", "$4.60"), ("Croissant x2", "$7.80")),
            labels=EN_LABELS,
        ),
        Receipt(
            "office-supply-invoice.pdf",
            "Invoice",
            "Office Supply Depot",
            "March 3, 2026",
            "$182.50",
            "USD",
            number="INV-20418",
            items=(("Paper, 10 reams", "$120.00"), ("Toner", "$55.00")),
            subtotal="$175.00",
            tax="$7.50",
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "blue-heron-diner.png",
            "Receipt",
            "Blue Heron Diner",
            "March 4, 2026",
            "$48.30",
            "USD",
            number="9023",
            items=(("Team lunch", "$44.50"),),
            subtotal="$44.50",
            tax="$3.80",
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "green-leaf-market-a.pdf",
            "Receipt",
            "Green Leaf Market",
            "March 12, 2026",
            "$58.00",
            "USD",
            number="1180",
            items=(("Groceries", "$58.00"),),
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "green-leaf-market-b.pdf",
            "Receipt",
            "Green Leaf Market",
            "March 11, 2026",
            "$58.00",
            "USD",
            number="1163",
            items=(("Groceries", "$58.00"),),
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "lakeside-books.pdf",
            "Receipt",
            "Lakeside Books",
            "March 13, 2026",
            "$23.75",
            "USD",
            number="5520",
            items=(("Paperback", "$23.75"),),
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "lakeside-books-scan.png",
            "Receipt",
            "Lakeside Books",
            "March 13, 2026",
            "$23.75",
            "USD",
            number="5520",
            items=(("Paperback", "$23.75"),),
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "euro-cafe.jpg",
            "Receipt",
            "Euro Cafe",
            "March 17, 2026",
            "18.50 EUR",
            "EUR",
            number="77",
            items=(("Coffee and cake", "18.50 EUR"),),
            labels=EN_LABELS,
        ),
        Receipt(
            "harbor-taxi.pdf",
            "Receipt",
            "Harbor Taxi",
            "March 30, 2026",
            "$19.00",
            "USD",
            number="3302",
            items=(("Ride", "$19.00"),),
            currency_note="All amounts in USD",
            labels=EN_LABELS,
        ),
        Receipt(
            "blurry-photo.jpg",
            "Receipt",
            "Unknown",
            "",
            "",
            None,
            blur=9.0,
            unreadable=True,
            items=(("Item", "$00.00"),),
            labels=EN_LABELS,
        ),
    ),
    copies=(("lakeside-books-copy.pdf", "lakeside-books.pdf"),),
)

ILS_CSV = """date,description,amount,transaction_id
02/03/2026,סופר השכונה,-184.30,H01
03/03/2026,בית מרקחת הדר,-96.50,H02
05/03/2026,קפה הגינה,-41.00,H03
08/03/2026,חשמל ומחשבים בע"מ,"-1,250.00",H04
10/03/2026,דלק ושירות,-320.00,H05
12/03/2026,מאפיית הקרן,-64.00,H06
15/03/2026,משכורת,"9,500.00",H07
18/03/2026,CLOUD HOSTING LTD,-410.00,H08
20/03/2026,תוכנה בע"מ,-110.00,H09
"""

HE = HE_LABELS
ILS = Dataset(
    name="ils-he",
    label={"en": "ILS account, Hebrew documents", "he": "חשבון שקלי, מסמכים בעברית"},
    profile={
        "account_currency": "ILS",
        "date_order": "dmy",
        "csv_encoding": "utf-8",
        "locale": "he",
        "missing_document_threshold": "250.00",
        "high_severity_delta": "200.00",
    },
    csv=ILS_CSV,
    receipts=(
        Receipt(
            "supermarket-receipt.pdf",
            "קבלה",
            "סופר השכונה",
            "02/03/2026",
            "₪184.30",
            "₪",
            rtl=True,
            number="30211",
            items=(("ירקות ופירות", "₪62.10"), ("מוצרי חלב", "₪48.20"), ("לחם ומאפים", "₪74.00")),
            labels=HE,
        ),
        Receipt(
            "pharmacy-receipt.png",
            "קבלה",
            "בית מרקחת הדר",
            "03/03/2026",
            "₪96.50",
            "₪",
            rtl=True,
            number="8814",
            items=(("תרופות ללא מרשם", "₪96.50"),),
            labels=HE,
        ),
        Receipt(
            "garden-cafe-receipt.pdf",
            "קבלה",
            "קפה הגינה",
            "05/03/2026",
            "₪38.00",
            "₪",
            rtl=True,
            number="612",
            items=(("קפה ומאפה", "₪38.00"),),
            labels=HE,
        ),
        Receipt(
            "computers-invoice.pdf",
            "חשבונית מס",
            'חשמל ומחשבים בע"מ',
            "08/03/2026",
            "₪1,250.00",
            "₪",
            rtl=True,
            number="2026-0431",
            items=(("מקלדת ועכבר", "₪1,068.38"),),
            subtotal="₪1,068.38",
            tax="₪181.62",
            labels=HE,
        ),
        Receipt(
            "bakery-receipt-a.pdf",
            "קבלה",
            "מאפיית הקרן",
            "12/03/2026",
            "₪64.00",
            "₪",
            rtl=True,
            number="4410",
            items=(("מאפים", "₪64.00"),),
            labels=HE,
        ),
        Receipt(
            "bakery-receipt-b.pdf",
            "קבלה",
            "מאפיית הקרן",
            "11/03/2026",
            "₪64.00",
            "₪",
            rtl=True,
            number="4397",
            items=(("מאפים", "₪64.00"),),
            labels=HE,
        ),
        Receipt(
            "cloud-hosting-invoice.pdf",
            "Invoice",
            "Cloud Hosting Ltd",
            "18/03/2026",
            "ILS 410.00",
            "ILS",
            number="CH-9921",
            items=(("Hosting, March", "ILS 410.00"),),
            labels=EN_LABELS,
        ),
        Receipt(
            "software-invoice-usd.pdf",
            "חשבונית",
            'תוכנה בע"מ',
            "20/03/2026",
            "30.00 USD",
            "USD",
            rtl=True,
            number="778",
            items=(("מנוי חודשי", "30.00 USD"),),
            labels=HE,
        ),
        Receipt(
            "greengrocer-receipt.pdf",
            "קבלה",
            "גן ירק",
            "25/03/2026",
            "₪72.00",
            "₪",
            rtl=True,
            number="190",
            items=(("ירקות", "₪72.00"),),
            labels=HE,
        ),
    ),
    copies=(("pharmacy-receipt-copy.png", "pharmacy-receipt.png"),),
)


def write(dataset: Dataset) -> None:
    folder = ROOT / dataset.name
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "documents").mkdir(parents=True)
    (folder / "extractions").mkdir()
    contents: dict[str, bytes] = {}
    for receipt in dataset.receipts:
        data = render(receipt)
        contents[receipt.file] = data
        (folder / "documents" / receipt.file).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        (folder / "extractions" / f"{digest}.json").write_text(
            json.dumps(extraction(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    for new, existing in dataset.copies:
        (folder / "documents" / new).write_bytes(contents[existing])
    (folder / "transactions.csv").write_text(dataset.csv, encoding="utf-8")
    order: list[str] = []
    for receipt in dataset.receipts:
        order.append(receipt.file)
        order.extend(new for new, existing in dataset.copies if existing == receipt.file)
    profile = {"label": dataset.label, **dataset.profile, "documents": order}
    (folder / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    for demo in (USD, ILS):
        write(demo)
        print(f"wrote {demo.name}")
