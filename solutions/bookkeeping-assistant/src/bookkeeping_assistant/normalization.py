"""Stage 3: deterministic normalization of extracted (untrusted) document fields.

`normalize_extraction` turns an `ExtractionResult` into a `NormalizedDocument`. It never raises
for bad content: every missing, invalid, unsupported, or ambiguous field becomes a
`NormalizationIssue`, so nothing is silently dropped.

Extractor output is untrusted. Text is cleaned of control and formatting characters (which
includes bidirectional overrides), and every value goes through strict, bounded parsers. Text
that looks like instructions ("ignore previous instructions...") is just data that fails to
parse.

Normalization records facts only. It reads a document's currency but never compares it with
the account currency; matching and validation do that (`ReviewConfig.account`). Text in any
script is kept: Hebrew text says nothing about the currency or the date order.

`normalize_vendor` is also used for bank descriptions during matching (Phase 4), so both sides
are normalized the same way.
"""

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Final

from bookkeeping_assistant.extraction.schema import (
    DocumentExtraction,
    ExtractedField,
    ExtractionResult,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import parse_csv_date, read_numeric_date
from bookkeeping_assistant.models import DocumentType, NormalizationIssue, NormalizedDocument
from bookkeeping_assistant.money import AmountParseError, parse_amount
from bookkeeping_assistant.profiles import DateOrder
from bookkeeping_assistant.text import (
    APOSTROPHE_LIKE,
    BIDI_CONTROLS,
    normalize_for_display,
    normalize_for_matching,
)

MAX_DATE_TEXT_LENGTH: Final = 40
MAX_DOCUMENT_NUMBER_LENGTH: Final = 64

# Keys are case-folded, with whitespace collapsed and spaces around "/" removed. Hebrew:
# receipt; invoice; tax invoice; tax invoice-receipt (with a space or a slash).
_DOCUMENT_TYPES: Final = {
    "receipt": DocumentType.RECEIPT,
    "sales receipt": DocumentType.RECEIPT,
    "invoice": DocumentType.INVOICE,
    "bill": DocumentType.INVOICE,
    "other": DocumentType.OTHER,
    "unreadable": DocumentType.UNREADABLE,
    "\u05e7\u05d1\u05dc\u05d4": DocumentType.RECEIPT,
    "\u05d7\u05e9\u05d1\u05d5\u05e0\u05d9\u05ea": DocumentType.INVOICE,
    "\u05d7\u05e9\u05d1\u05d5\u05e0\u05d9\u05ea \u05de\u05e1": DocumentType.INVOICE,
    "\u05d7\u05e9\u05d1\u05d5\u05e0\u05d9\u05ea \u05de\u05e1 \u05e7\u05d1\u05dc\u05d4": (
        DocumentType.INVOICE
    ),
    "\u05d7\u05e9\u05d1\u05d5\u05e0\u05d9\u05ea \u05de\u05e1/\u05e7\u05d1\u05dc\u05d4": (
        DocumentType.INVOICE
    ),
}
_SPACED_SLASH: Final = re.compile(r"\s*/\s*")

SHEKEL_SIGN: Final = "\u20aa"

# Unambiguous labels only. "$" (and "dollar") is shared by USD, CAD, AUD, MXN, ... so it is
# reported as ambiguous instead of being assumed to mean US dollars. Keys are in the form
# `_currency_key` produces: NFKC, quote marks dropped, case-folded, whitespace collapsed. So
# the Hebrew abbreviation for shekel matches with an ASCII quote, a gershayim or none.
_CURRENCY_ALIASES: Final = {
    "usd": "USD",
    "us$": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "\u20ac": "EUR",  # euro sign
    "euro": "EUR",
    "euros": "EUR",
    "\u00a3": "GBP",  # pound sign
    "c$": "CAD",
    "ca$": "CAD",
    "a$": "AUD",
    "au$": "AUD",
    "mx$": "MXN",
    SHEKEL_SIGN: "ILS",
    "nis": "ILS",  # common abbreviation, not an ISO code: never returned as one
    "\u05e9\u05d7": "ILS",  # Hebrew abbreviation of "new shekel", quotes dropped
    "\u05e9\u05e7\u05dc": "ILS",  # shekel
    "\u05e9\u05e7\u05dc\u05d9\u05dd": "ILS",  # shekels
}
_AMBIGUOUS_CURRENCIES: Final = frozenset({"$", "dollar", "dollars"})
_ISO_CURRENCY_SHAPE: Final = re.compile(r"[a-z]{3}", re.ASCII)

# "SQ *JOES COFFEE", "TST* BISTRO", "PAYPAL *STORE". The "*" is required, so "SPORTS" is safe.
_PROCESSOR_PREFIX: Final = re.compile(r"^(?:SQU?|TST|PAYPAL|PP|SP|PY|IN|IC)\s*\*\s*", re.ASCII)
# Numbers removed from vendor names only when clearly metadata: a complete "#" store number at
# the very end ("JOES COFFEE #0412", but not "THE #1 NAILS" or "STUDIO #54B"), and US phone
# numbers with separators. Phone numbers are removed first, so "... #0412 800-555-0100" works.
_STORE_NUMBER: Final = re.compile(r"(?<=\S)\s*+#\s*+[0-9]++\s*+$", re.ASCII)
_PHONE_NUMBER: Final = re.compile(
    r"(?<![0-9A-Z])(?:\+?1[-. ])?"
    r"(?:\([0-9]{3}\) ?|[0-9]{3}[-. ])[0-9]{3}[-. ][0-9]{4}"
    r"(?![0-9A-Z])",
    re.ASCII,
)
# Trailing legal forms, compared after `normalize_for_matching` (quotes dropped, so the Hebrew
# abbreviations match however their quote mark is written): English forms, then Hebrew "Ltd."
# (be'am), registered association (ayin-resh) and public-benefit company (chalatz).
_LEGAL_SUFFIXES: Final = frozenset(
    {
        "LLC",
        "INC",
        "CORP",
        "CORPORATION",
        "CO",
        "COMPANY",
        "LTD",
        "\u05d1\u05e2\u05de",
        "\u05e2\u05e8",
        "\u05d7\u05dc\u05e6",
    }
)

# The Hebrew abbreviation of "new shekel" (shin, quote mark, het), with an ASCII double or
# single quote, a gershayim or geresh, a typographic quote or none, as the currency field allows.
_SHEKEL_ABBREVIATION: Final = r"\u05e9(?:\"|'|\u05f3|\u05f4|\u2019|\u201d)?\u05d7"
# Letters that may not touch a label, so a label inside a word ("USDX", Hebrew words) is not one.
_NOT_LETTER_BEFORE: Final = r"(?<![A-Z\u05d0-\u05ea])"
_NOT_LETTER_AFTER: Final = r"(?![A-Z\u05d0-\u05ea])"

# An explicit marker of a supported account currency on an amount ("USD 12.40", "US$12.40",
# "12.40 USD", "\u20aa45.90", "-\u20aa45.90", "(\u20aa45.90)", "45.90 NIS", "45.90" followed
# by the Hebrew abbreviation). Removed before parsing, keeping a leading "-" or "(" and a
# trailing ")", so the sign reads as it would with "$". Other currencies' labels are not
# removed, so those amounts stay invalid; their label is still recorded as currency evidence.
_PREFIX_MARKER: Final = re.compile(
    rf"^(?P<lead>[-(]?)\s*+(?:USD|US\$|ILS|NIS|\u20aa|{_SHEKEL_ABBREVIATION}){_NOT_LETTER_AFTER}"
    r"\s*+",
    re.ASCII | re.IGNORECASE,
)
_SUFFIX_MARKER: Final = re.compile(
    rf"{_NOT_LETTER_BEFORE}\s*+(?:USD|ILS|NIS|\u20aa|{_SHEKEL_ABBREVIATION})\s*+(?P<close>\)?)$",
    re.ASCII | re.IGNORECASE,
)
# A "$" that is not part of a label ("US$", "C$", ...). It names no particular dollar, but it
# does say the amount is in some dollar currency, so it contradicts a non-dollar currency.
_BARE_DOLLAR: Final = re.compile(r"(?<![A-Za-z])\$", re.ASCII)

# Currency labels recognized on amounts, whether or not the amount parses. Conservative: only
# these unambiguous codes and symbols, and only at the very start or end of the amount text,
# allowing one leading "-" or "(" before a prefix label and one closing ")" after a suffix
# label ("-C$0.95", "(C$0.95)", "0.95 C$", "(0.95 C$)"). Labels inside words ("USDX", "XC$")
# do not count, and a bare "$" is never a label.
_AMOUNT_LABELS: Final = {
    "USD": "USD",
    "US$": "USD",
    "CAD": "CAD",
    "CA$": "CAD",
    "C$": "CAD",
    "AUD": "AUD",
    "AU$": "AUD",
    "A$": "AUD",
    "MXN": "MXN",
    "MX$": "MXN",
    "EUR": "EUR",
    "€": "EUR",
    "GBP": "GBP",
    "£": "GBP",
    "ILS": "ILS",
    "NIS": "ILS",
    SHEKEL_SIGN: "ILS",
}
_LABEL_ALTERNATIVES: Final = (
    r"USD|US\$|CAD|CA\$|C\$|AUD|AU\$|A\$|MXN|MX\$|EUR|GBP|ILS|NIS|€|£|\u20aa|"
    + _SHEKEL_ABBREVIATION
)
# Every quantifier is possessive or bounded, so malformed input is scanned in linear time.
_AMOUNT_LABEL: Final = re.compile(
    rf"^[-(]?\s*+({_LABEL_ALTERNATIVES}){_NOT_LETTER_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}({_LABEL_ALTERNATIVES})\s*+\)?$",
    re.ASCII | re.IGNORECASE,
)
# Currencies written with a "$" sign, so consistent with a bare "$" in the currency field.
_DOLLAR_CURRENCIES: Final = frozenset({"USD", "CAD", "AUD", "MXN"})

# One separator ("T", a space, or a comma), then H:MM or H:MM:SS and an optional AM/PM.
# Ranges are checked in code. Inputs are capped at MAX_DATE_TEXT_LENGTH before searching.
_TIME_SUFFIX: Final = re.compile(
    r"(T| |, ?)([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?(?: ?([AP])\.?M\.?)?$",
    re.ASCII | re.IGNORECASE,
)
_ISO_DATE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_NUMERIC_DATE: Final = re.compile(r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4}|[0-9]{2})", re.ASCII)
_DOTTED_DATE: Final = re.compile(r"([0-9]{1,2})\.([0-9]{1,2})\.([0-9]{4}|[0-9]{2})", re.ASCII)
_MONTH_FIRST_DATE: Final = re.compile(r"([A-Za-z]{3,9})\.? ([0-9]{1,2}),? ([0-9]{4})", re.ASCII)
_DAY_FIRST_DATE: Final = re.compile(r"([0-9]{1,2})[ -]([A-Za-z]{3,9})\.?[ ,-]+([0-9]{4})", re.ASCII)
_MONTHS: Final = {
    name: number
    for number, names in enumerate(
        (
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}


# ----------------------------------------------------------------------------- text


def clean_text(value: str | None) -> str | None:
    """Display form of a text value; None if nothing visible remains.

    A thin wrapper over `text.normalize_for_display`: NFC; control characters (Cc: tabs,
    newlines, NUL) become spaces; format characters (Cf: zero-width space, bidirectional
    overrides) are removed except ZWJ/ZWNJ; private-use, surrogate and unassigned code points
    are removed; whitespace is collapsed. The original script is kept.
    """
    return normalize_for_display(value)


def normalize_vendor(text: str) -> str:
    """Canonical vendor key for matching, in any script. Returns "" if nothing meaningful remains.

    Every writing system is kept (Hebrew, Arabic, Cyrillic, CJK, ...); nothing is transliterated.
    Strips a leading payment-processor prefix (``SQ *``, ``TST*``, ``PAYPAL *``, ...). Removes
    numbers only when they are clearly metadata: a complete ``#`` store number at the end of the
    name, and US phone numbers written with separators. Other numbers are part of the name and
    are kept (``STUDIO 54``, ``THE #1 NAILS``, ``STUDIO #54B``, ``76``). Then builds the
    `text.normalize_for_matching` form (accents and vowel points removed, quote marks dropped,
    other punctuation turned into spaces, case folded, Hebrew final letters folded) and drops
    trailing legal forms (LLC, INC, CO, ... and the Hebrew company abbreviations, however their
    quote mark is written).

    A key with no letters is kept only if it has digits (``76`` is a business name); a key with
    neither is "".

    Examples: ``"SQ *JOE'S COFFEE #0412"`` → ``"JOES COFFEE"``;
    ``"Office Supply Depot, Inc."`` → ``"OFFICE SUPPLY DEPOT"``; ``"Caf\u00e9"`` → ``"CAFE"``;
    ``"Stra\u00dfe"`` → ``"STRASSE"``.
    """
    display = normalize_for_display(text)
    if display is None:
        return ""
    folded = unicodedata.normalize("NFKC", display).upper()
    folded = _PROCESSOR_PREFIX.sub("", folded, count=1)
    folded = _STORE_NUMBER.sub(" ", _PHONE_NUMBER.sub(" ", folded))
    tokens = normalize_for_matching(folded).split()
    while len(tokens) > 1 and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


# ----------------------------------------------------------------------------- dates


@dataclass(frozen=True, slots=True)
class ParsedDate:
    value: date
    ambiguous: bool
    """True when an assumption was needed: the declared day/month order for a numeric date
    that also reads as a different real date the other way (``05/03/2026``), or a two-digit
    year (assumed 20YY)."""


def parse_document_date(text: str, date_order: DateOrder = DateOrder.MDY) -> ParsedDate:
    """Parse a date as printed on a receipt or invoice. Raises `ValueError` if not possible.

    Accepted:
    - ``YYYY-MM-DD`` (never ambiguous)
    - numeric dates in the declared `date_order`: ``M/D/YYYY`` for month-first; ``D/M/YYYY``
      or ``D.M.YYYY`` for day-first. A date that is impossible in the declared order
      (``13/03/2026`` month-first) is rejected, never flipped. One that reads as a different
      real date the other way (``05/03/2026``) is read in the declared order and marked
      ambiguous; equal day and month (``03/03/2026``) are not ambiguous.
    - the same with a two-digit year (``M/D/YY``): the year is assumed to be 20YY and the
      result is always marked ambiguous
    - ``Mar 4, 2026``, ``March 4 2026``, ``4 Mar 2026``, ``04-Mar-2026``

    An optional trailing time is validated, then ignored: ``08:14``, ``8:14:55``, ``8:14 PM``
    after a space or comma, or ``T08:14:55`` after an ISO date (24-hour only). Hours, minutes,
    and seconds must be in range (1-12 with AM/PM, otherwise 0-23), so a malformed timestamp
    rejects the whole date instead of being discarded.

    Month names are matched in English without using the system locale, so results do not
    depend on the machine's settings. The language of the document never changes the order.
    """
    collapsed = " ".join(text.split())
    if not collapsed or len(collapsed) > MAX_DATE_TEXT_LENGTH:
        raise ValueError("invalid date: empty or too long")
    cleaned = _strip_time(collapsed)

    if _ISO_DATE.fullmatch(cleaned):
        return ParsedDate(parse_csv_date(cleaned), ambiguous=False)
    match = _NUMERIC_DATE.fullmatch(cleaned)
    if match is None and date_order is DateOrder.DMY:
        match = _DOTTED_DATE.fullmatch(cleaned)
    if match is not None:
        first, second, year_text = match.groups()
        year = int(year_text) + (2000 if len(year_text) == 2 else 0)
        value, ambiguous = read_numeric_date(int(first), int(second), year, date_order)
        return ParsedDate(value, ambiguous=ambiguous or len(year_text) == 2)
    if match := _MONTH_FIRST_DATE.fullmatch(cleaned):
        month_text, day_text, year_text = match.groups()
        value = _calendar_date(int(year_text), _month(month_text), int(day_text))
        return ParsedDate(value, ambiguous=False)
    if match := _DAY_FIRST_DATE.fullmatch(cleaned):
        day_text, month_text, year_text = match.groups()
        value = _calendar_date(int(year_text), _month(month_text), int(day_text))
        return ParsedDate(value, ambiguous=False)
    raise ValueError("invalid date: unrecognized format")


def _strip_time(text: str) -> str:
    """Return the date part of ``text`` after validating any trailing time."""
    match = _TIME_SUFFIX.search(text)
    if match is None:
        return text
    separator, hour_text, minute_text, second_text, meridiem = match.groups()
    date_part = text[: match.start()]
    hour, minute = int(hour_text), int(minute_text)
    second = int(second_text) if second_text is not None else 0
    doubled_separator = date_part.endswith((" ", ","))  # "2026-03-02 ,08:14"
    is_t = separator in ("T", "t")  # the pattern is case-insensitive, so check both cases
    misplaced_t = is_t and (meridiem is not None or not _ISO_DATE.fullmatch(date_part))
    if doubled_separator or misplaced_t:
        raise ValueError("invalid date: malformed time")
    hour_ok = 1 <= hour <= 12 if meridiem is not None else 0 <= hour <= 23
    if not (hour_ok and minute <= 59 and second <= 59):
        raise ValueError("invalid date: time out of range")
    return date_part


def _month(name: str) -> int:
    number = _MONTHS.get(name.lower())
    if number is None:
        raise ValueError("invalid date: unrecognized month name")
    return number


def _calendar_date(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError as exc:
        raise ValueError("invalid date: not a real calendar date") from exc


# ----------------------------------------------------------------------------- currency


class AmbiguousCurrencyError(ValueError):
    """The text names a symbol shared by several currencies, such as ``$``."""


def normalize_currency(text: str) -> str:
    """Map a printed currency to an ISO-4217-style code. Raises `ValueError` if unrecognized.

    Unambiguous aliases and symbols are mapped (``US$`` → USD, ``C$`` → CAD, ``€`` → EUR,
    the shekel sign, ``NIS`` and the Hebrew names and abbreviation of the shekel → ILS, ...).
    Matching ignores case, compatibility forms, bidi marks and quote marks. A bare ``$`` or
    "dollars" raises `AmbiguousCurrencyError` (a `ValueError`): it is never assumed to mean
    USD. Any other three-letter code is returned uppercased. It is shape-checked only, not
    against the full ISO list. ``NIS`` is an alias and is never returned as a code.
    """
    key = _currency_key(text)
    if key in _AMBIGUOUS_CURRENCIES:
        raise AmbiguousCurrencyError("ambiguous currency: symbol shared by several currencies")
    if key in _CURRENCY_ALIASES:
        return _CURRENCY_ALIASES[key]
    if _ISO_CURRENCY_SHAPE.fullmatch(key):
        return key.upper()
    raise ValueError("invalid currency: unrecognized")


def _currency_key(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text)
    kept = "".join(c for c in folded if c not in APOSTROPHE_LIKE and c not in BIDI_CONTROLS)
    return " ".join(kept.casefold().split())


# ----------------------------------------------------------------------------- documents


def normalize_extraction(
    result: ExtractionResult, *, date_order: DateOrder = DateOrder.MDY
) -> NormalizedDocument:
    """Normalize one extraction result. Never raises for bad extracted content.

    `date_order` is the declared order for numeric dates (``RegionalFormat.date_order``). It is
    never inferred from the document's language.
    """
    if result.status is not ExtractionStatus.OK or result.extraction is None:
        return NormalizedDocument(
            document_id=result.document_id,
            document_type=DocumentType.UNREADABLE,
            issues=(NormalizationIssue.EXTRACTION_FAILED,),
        )
    return _Normalizer(result.extraction, date_order).build(result.document_id)


class _Normalizer:
    """Collects issues while normalizing each field of one extraction (single use)."""

    def __init__(self, extraction: DocumentExtraction, date_order: DateOrder) -> None:
        self._extraction = extraction
        self._date_order = date_order
        self._issues: list[NormalizationIssue] = []
        self._amount_currencies: set[str] = set()  # labels seen on amounts, parsed or not
        self._dollar_sign = False  # a bare "$" seen on an amount

    def build(self, document_id: str) -> NormalizedDocument:
        extraction = self._extraction
        document_type = self._document_type(extraction.document_type)
        vendor, vendor_normalized = self._vendor(extraction.vendor_name)
        document_date = self._date(extraction.document_date)
        total = self._money(
            extraction.total, NormalizationIssue.TOTAL_INVALID, NormalizationIssue.TOTAL_MISSING
        )
        if total is not None and total <= 0:
            self._issue(NormalizationIssue.TOTAL_NOT_POSITIVE)
        subtotal = self._money(extraction.subtotal, NormalizationIssue.SUBTOTAL_INVALID)
        tax = self._money(extraction.tax, NormalizationIssue.TAX_INVALID)
        tip = self._money(extraction.tip, NormalizationIssue.TIP_INVALID)
        return NormalizedDocument(
            document_id=document_id,
            document_type=document_type,
            vendor=vendor,
            vendor_normalized=vendor_normalized,
            document_date=document_date,
            total=total,
            subtotal=subtotal,
            tax=tax,
            tip=tip,
            currency=self._currency(extraction.currency),
            document_number=self._document_number(extraction.document_number),
            issues=tuple(self._issues),
        )

    def _issue(self, issue: NormalizationIssue) -> None:
        if issue not in self._issues:
            self._issues.append(issue)

    def _document_type(self, field: ExtractedField | None) -> DocumentType:
        text = _value(field)
        if text is None:
            self._issue(NormalizationIssue.DOCUMENT_TYPE_MISSING)
            return DocumentType.OTHER
        document_type = _DOCUMENT_TYPES.get(_SPACED_SLASH.sub("/", text.casefold()))
        if document_type is None:
            self._issue(NormalizationIssue.DOCUMENT_TYPE_UNRECOGNIZED)
            return DocumentType.OTHER
        if document_type is DocumentType.UNREADABLE:
            self._issue(NormalizationIssue.DOCUMENT_UNREADABLE)
        return document_type

    def _vendor(self, field: ExtractedField | None) -> tuple[str | None, str | None]:
        vendor = _value(field)
        if vendor is None:
            self._issue(NormalizationIssue.VENDOR_MISSING)
            return None, None
        normalized = normalize_vendor(vendor)
        if not normalized:
            self._issue(NormalizationIssue.VENDOR_INVALID)
            return vendor, None
        return vendor, normalized

    def _date(self, field: ExtractedField | None) -> date | None:
        text = _value(field)
        if text is None:
            self._issue(NormalizationIssue.DATE_MISSING)
            return None
        try:
            parsed = parse_document_date(text, self._date_order)
        except ValueError:
            self._issue(NormalizationIssue.DATE_INVALID)
            return None
        if parsed.ambiguous:
            self._issue(NormalizationIssue.DATE_AMBIGUOUS)
        return parsed.value

    def _money(
        self,
        field: ExtractedField | None,
        invalid: NormalizationIssue,
        missing: NormalizationIssue | None = None,
    ) -> Decimal | None:
        text = _value(field)
        if text is None:
            if missing is not None:
                self._issue(missing)
            return None
        # Currency evidence is recorded before parsing, so a label on an amount that fails to
        # parse ("C$0.95") still counts. A bare "$" says nothing about which dollar it is, but
        # it rules out every non-dollar currency.
        self._amount_currencies.update(
            _label_currency(match.group(1) or match.group(2))
            for match in _AMOUNT_LABEL.finditer(text)
        )
        if _BARE_DOLLAR.search(text):
            self._dollar_sign = True
        unlabelled = _SUFFIX_MARKER.sub(r"\g<close>", _PREFIX_MARKER.sub(r"\g<lead>", text))
        try:
            return parse_amount(unlabelled)
        except AmountParseError:
            self._issue(invalid)
            return None

    def _currency(self, field: ExtractedField | None) -> str | None:
        """Resolve the currency from the currency field and the currency marks on amounts.

        Must run after the amounts. A missing or "$"-only currency field is resolved only by a
        single consistent label; any disagreement leaves the currency unset as ambiguous. That
        includes a bare "$" on an amount when the result is not a dollar currency (a dollar
        receipt whose currency field says shekels is never compared as shekels).
        """
        currency = self._resolve_currency(field)
        if currency is not None and self._dollar_sign and currency not in _DOLLAR_CURRENCIES:
            self._issue(NormalizationIssue.CURRENCY_AMBIGUOUS)
            return None
        return currency

    def _resolve_currency(self, field: ExtractedField | None) -> str | None:
        labels = self._amount_currencies
        text = _value(field)
        if text is None:
            if not labels:
                self._issue(NormalizationIssue.CURRENCY_MISSING)
                return None
            return self._single_label(labels)
        try:
            currency = normalize_currency(text)
        except AmbiguousCurrencyError:
            # A "$" is resolved only by a single dollar-sign label; "€" contradicts it.
            if len(labels) == 1 and labels <= _DOLLAR_CURRENCIES:
                return self._single_label(labels)
            self._issue(NormalizationIssue.CURRENCY_AMBIGUOUS)
            return None
        except ValueError:
            self._issue(NormalizationIssue.CURRENCY_INVALID)
            return None
        return self._single_label(labels | {currency})

    def _single_label(self, currencies: set[str]) -> str | None:
        """The one currency all evidence agrees on; otherwise unset and flagged ambiguous.

        Whether it is the account's currency is not decided here (see `matching`).
        """
        if len(currencies) != 1:
            self._issue(NormalizationIssue.CURRENCY_AMBIGUOUS)
            return None
        (currency,) = currencies
        return currency

    def _document_number(self, field: ExtractedField | None) -> str | None:
        text = _value(field)
        if text is None:
            return None  # optional: most receipts have no number worth comparing
        if len(text) > MAX_DOCUMENT_NUMBER_LENGTH:
            self._issue(NormalizationIssue.DOCUMENT_NUMBER_INVALID)
            return None
        return text


def _label_currency(label: str) -> str:
    """The currency of a label matched by `_AMOUNT_LABEL`."""
    if label.startswith("\u05e9"):  # the Hebrew abbreviation, however it is quoted
        return "ILS"
    return _AMOUNT_LABELS[label.upper()]


def _value(field: ExtractedField | None) -> str | None:
    """The cleaned field value. A null field, null value, or blank text all count as missing."""
    return clean_text(field.value) if field is not None else None
