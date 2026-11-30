"""Language-agnostic text handling: display cleanup, match keys and script detection.

Nothing here knows about a particular language. Characters are classified by their Unicode
general category and scripts by code-point ranges, so Hebrew, Arabic, Cyrillic, CJK and any
other writing system pass through without being dropped or transliterated.

Two normal forms are kept apart:

- **Display** (`normalize_for_display`): what a reviewer reads. NFC, invisible controls removed
  (including bidirectional overrides, which can make text read differently from how it is
  stored), ZWJ/ZWNJ kept because Arabic, Persian and Indic scripts need them, whitespace
  collapsed. The original script, letters and marks are preserved.
- **Matching** (`normalize_for_matching`): a comparison key. Compatibility forms, accents and
  vowel points, quotes and punctuation are folded away, case is folded, and Hebrew final
  letters are folded to their regular forms. It is never shown as if it were the original.

Script detection is used only to decide whether two names can be compared at all. It never
implies a language, currency or date format.
"""

import unicodedata
from bisect import bisect_right
from enum import StrEnum
from typing import Final

BIDI_CONTROLS: Final = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
"""Arabic letter mark, LRM/RLM, the embeddings and overrides (U+202A-U+202E) and the isolates
(U+2066-U+2069)."""

ZERO_WIDTH_JOINERS: Final = frozenset("\u200c\u200d")
"""ZWNJ and ZWJ: format characters that change how letters join, so display keeps them."""

APOSTROPHE_LIKE: Final = frozenset("'`\"\u2018\u2019\u201c\u201d\u02bc\u05f3\u05f4")
"""Quote marks dropped (not turned into spaces) in match keys, so ``JOE'S`` is ``JOES`` and the
Hebrew abbreviation marks geresh and gershayim fold with their ASCII look-alikes, so the
abbreviation for "Ltd." gives one key however its quote mark is written."""

_HEBREW_FINAL_LETTERS: Final = str.maketrans(
    "\u05da\u05dd\u05df\u05e3\u05e5",  # final kaf, mem, nun, pe, tsadi
    "\u05db\u05de\u05e0\u05e4\u05e6",  # their regular forms
)


class Script(StrEnum):
    """Writing systems told apart for name comparison. Everything else is `OTHER`."""

    LATIN = "latin"
    HEBREW = "hebrew"
    ARABIC = "arabic"
    CYRILLIC = "cyrillic"
    GREEK = "greek"
    HAN = "han"
    KANA = "kana"
    HANGUL = "hangul"
    OTHER = "other"


# (first, last) code points, inclusive, sorted and non-overlapping.
_SCRIPT_RANGES: Final[tuple[tuple[int, int, Script], ...]] = (
    (0x0041, 0x005A, Script.LATIN),
    (0x0061, 0x007A, Script.LATIN),
    (0x00AA, 0x00AA, Script.LATIN),
    (0x00BA, 0x00BA, Script.LATIN),
    (0x00C0, 0x024F, Script.LATIN),
    (0x0250, 0x02AF, Script.LATIN),  # IPA extensions
    (0x0370, 0x03FF, Script.GREEK),
    (0x0400, 0x052F, Script.CYRILLIC),
    (0x0590, 0x05FF, Script.HEBREW),
    (0x0600, 0x06FF, Script.ARABIC),
    (0x0750, 0x077F, Script.ARABIC),
    (0x0870, 0x08FF, Script.ARABIC),
    (0x1100, 0x11FF, Script.HANGUL),
    (0x1C80, 0x1C8F, Script.CYRILLIC),
    (0x1D00, 0x1D7F, Script.LATIN),  # phonetic extensions
    (0x1E00, 0x1EFF, Script.LATIN),
    (0x1F00, 0x1FFF, Script.GREEK),
    (0x2C60, 0x2C7F, Script.LATIN),
    (0x2DE0, 0x2DFF, Script.CYRILLIC),
    (0x2E80, 0x2FDF, Script.HAN),  # radicals
    (0x3005, 0x3007, Script.HAN),  # iteration mark, closing mark, ideographic zero
    (0x3021, 0x3029, Script.HAN),
    (0x3038, 0x303B, Script.HAN),
    (0x3040, 0x30FF, Script.KANA),  # hiragana and katakana
    (0x3130, 0x318F, Script.HANGUL),
    (0x31F0, 0x31FF, Script.KANA),
    (0x3400, 0x4DBF, Script.HAN),
    (0x4E00, 0x9FFF, Script.HAN),
    (0xA640, 0xA69F, Script.CYRILLIC),
    (0xA720, 0xA7FF, Script.LATIN),
    (0xA960, 0xA97F, Script.HANGUL),
    (0xAB30, 0xAB6F, Script.LATIN),
    (0xAC00, 0xD7FF, Script.HANGUL),
    (0xF900, 0xFAFF, Script.HAN),
    (0xFB00, 0xFB06, Script.LATIN),  # ligatures
    (0xFB1D, 0xFB4F, Script.HEBREW),  # presentation forms
    (0xFB50, 0xFDFF, Script.ARABIC),
    (0xFE70, 0xFEFF, Script.ARABIC),
    (0xFF21, 0xFF3A, Script.LATIN),  # full-width
    (0xFF41, 0xFF5A, Script.LATIN),
    (0xFF66, 0xFF9F, Script.KANA),  # half-width katakana
    (0xFFA0, 0xFFDC, Script.HANGUL),
    (0x1B000, 0x1B16F, Script.KANA),
    (0x20000, 0x3134F, Script.HAN),
)
_RANGE_STARTS: Final = tuple(start for start, _, _ in _SCRIPT_RANGES)


def script_of(char: str) -> Script:
    """The script of one character, by code point. Use it for letters; others are `OTHER`."""
    code = ord(char)
    index = bisect_right(_RANGE_STARTS, code) - 1
    if index >= 0:
        start, end, script = _SCRIPT_RANGES[index]
        if start <= code <= end:
            return script
    return Script.OTHER


def strip_bidi_controls(text: str) -> str:
    """Remove bidirectional control characters (`BIDI_CONTROLS`). Nothing else changes."""
    return "".join(char for char in text if char not in BIDI_CONTROLS)


def normalize_for_display(text: str | None) -> str | None:
    """Clean text for display. Returns None when nothing visible remains.

    - Control characters (Cc: tabs, newlines, NUL) become spaces.
    - Format characters (Cf: bidi controls, zero-width space, BOM) are removed, except ZWJ and
      ZWNJ, which change how letters join.
    - Private-use, surrogate and unassigned code points (Co, Cs, Cn) are removed.
    - The result is NFC and its whitespace is collapsed to single spaces.

    Letters, combining marks (vowel points, accents) and the original script are kept.
    """
    if text is None:
        return None
    kept: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Cc":
            kept.append(" ")
        elif category == "Cf":
            if char in ZERO_WIDTH_JOINERS:
                kept.append(char)
        elif category not in ("Co", "Cs", "Cn"):
            kept.append(char)
    collapsed = " ".join(unicodedata.normalize("NFC", "".join(kept)).split())
    return collapsed or None


def normalize_for_matching(text: str) -> str:
    """Build the comparison form of a name. Returns "" if no letter or digit remains.

    Steps: NFKC (compatibility forms such as full-width letters and ligatures) → NFD → drop
    combining marks (Mn, Me: accents, Hebrew vowel points and cantillation) → drop quote marks
    (`APOSTROPHE_LIKE`) and other format characters → keep letters, digits and spacing marks
    (Mc, which some scripts need inside words); every other character (punctuation, symbols,
    the Hebrew maqaf, hyphens) becomes a space → NFC → case fold, then uppercase → fold Hebrew
    final letters to their regular forms → collapse whitespace.

    Examples: ``"Joe's Café"`` → ``"JOES CAFE"``; Hebrew with vowel points, a maqaf and a final
    letter gives the same key as the plain spelling with a hyphen.
    """
    decomposed = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    kept: list[str] = []
    for char in decomposed:
        if char in APOSTROPHE_LIKE:
            continue
        category = unicodedata.category(char)
        if category in ("Mn", "Me", "Cf"):
            continue
        if category[0] in ("L", "N") or category == "Mc":
            kept.append(char)
        else:
            kept.append(" ")
    folded = unicodedata.normalize("NFC", "".join(kept)).casefold().upper()
    return " ".join(folded.translate(_HEBREW_FINAL_LETTERS).split())


def has_letter(text: str) -> bool:
    """True if `text` contains a letter (category L*) of any script."""
    return any(unicodedata.category(char).startswith("L") for char in text)


def scripts(text: str) -> frozenset[Script]:
    """The scripts of the letters in `text`. Digits, punctuation and marks are ignored."""
    return frozenset(script_of(char) for char in text if unicodedata.category(char).startswith("L"))


def scripts_overlap(a: str, b: str) -> bool:
    """True if the two texts have letters of a common script. False if either has no letters.

    All scripts without their own `Script` value count as `OTHER`, so two such scripts (for
    example Thai and Devanagari) are treated as overlapping.
    """
    return bool(scripts(a) & scripts(b))
