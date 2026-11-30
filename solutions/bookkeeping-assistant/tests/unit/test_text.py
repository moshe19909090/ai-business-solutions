import unicodedata

import pytest

from bookkeeping_assistant.text import (
    BIDI_CONTROLS,
    Script,
    has_letter,
    normalize_for_display,
    normalize_for_matching,
    script_of,
    scripts,
    scripts_overlap,
    strip_bidi_controls,
)

RLM, LRM, RLO, PDF_, ALM = "\u200f", "\u200e", "\u202e", "\u202c", "\u061c"
LRI, PDI = "\u2066", "\u2069"
ZWJ, ZWNJ, ZWSP, BOM = "\u200d", "\u200c", "\u200b", "\ufeff"


# ============================================================================= bidi controls


def test_bidi_controls_are_exactly_the_documented_set() -> None:
    expected = {0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}

    assert {ord(char) for char in BIDI_CONTROLS} == expected
    assert all(unicodedata.category(char) == "Cf" for char in BIDI_CONTROLS)


def test_strip_bidi_controls_removes_only_bidi_controls() -> None:
    text = f"{RLM}קפה{LRM} {RLO}abc{PDF_}{ALM}{LRI}1{PDI} {ZWJ}{ZWSP}"

    assert strip_bidi_controls(text) == f"קפה abc1 {ZWJ}{ZWSP}"


# ============================================================================= display


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("  \n\t ", None),
        (f"{RLM}{LRM}{ZWSP}", None),
        ("  a \n b\t", "a b"),
        ("a\x00b", "a b"),  # Cc becomes a space
        (f"ab{ZWSP}c", "abc"),  # other Cf removed
        (f"{BOM}abc", "abc"),
        (f"abc{RLO}def{PDF_}", "abcdef"),  # display-spoofing override removed
        (f"{RLM}קפה תל־אביב{LRM}", "קפה תל־אביב"),  # maqaf kept for display
        ("\ue000a\U000f0000", "a"),  # private use removed
        ("a\u0378b", "ab"),  # unassigned removed
        ("a\u00a0\u2003b\u2028c", "a b c"),  # Unicode whitespace collapsed
    ],
)
def test_normalize_for_display(raw: str | None, expected: str | None) -> None:
    assert normalize_for_display(raw) == expected


def test_display_keeps_zwj_and_zwnj() -> None:
    persian = f"می{ZWNJ}خواهم"
    emoji = f"\U0001f469{ZWJ}\U0001f4bb"

    assert normalize_for_display(persian) == persian
    assert normalize_for_display(emoji) == emoji


def test_display_is_nfc_and_keeps_marks() -> None:
    decomposed = "Cafe\u0301 קָפֶה"

    result = normalize_for_display(decomposed)

    assert result == unicodedata.normalize("NFC", decomposed)
    assert result is not None
    assert "\u05b8" in result  # Hebrew vowel point (qamats) kept for display
    assert "é" in result


def test_display_composes_across_removed_controls() -> None:
    assert normalize_for_display(f"e{RLM}\u0301") == "é"


@pytest.mark.parametrize(
    "text",
    ["مطعم الياسمين", "Кафе Пример", "咖啡店", "カフェ", "카페", "Καφέ", "कैफ़े"],
)
def test_display_preserves_every_script(text: str) -> None:
    assert normalize_for_display(text) == unicodedata.normalize("NFC", text)


# ============================================================================= matching


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Joe's Café", "JOES CAFE"),
        ("JOE’S COFFEE", "JOES COFFEE"),
        ("JOEʼS COFFEE", "JOES COFFEE"),  # modifier letter apostrophe is a letter, still dropped
        ("Straße", "STRASSE"),  # case folding, documented
        ("ＳＡＭＰＬＥ ｃｏｆｆｅｅ", "SAMPLE COFFEE"),  # full-width (NFKC)
        ("ﬁne", "FINE"),  # ligature
        ("AT&T", "AT T"),
        ("7-Eleven", "7 ELEVEN"),
        ("Ὀδυσσεύς", "ΟΔΥΣΣΕΥΣ"),  # Greek: accents dropped, final sigma folded
        ("Кафе «Пример»", "КАФЕ ПРИМЕР"),
        ("مطعم الياسمين", "مطعم الياسمين"),
        ("", ""),
        ("*** ---", ""),
    ],
)
def test_normalize_for_matching(raw: str, expected: str) -> None:
    assert normalize_for_matching(raw) == expected


@pytest.mark.parametrize(
    "variant",
    [
        "קפה תל אביב",
        "קפה תל-אביב",
        "קפה תל־אביב",  # maqaf
        "קָפֶה תֵּל אָבִיב",  # niqqud
        f"{RLM}קפה תל־אביב{LRM}",
        unicodedata.normalize("NFD", "קָפֶה תֵּל אָבִיב"),
        "  קפה\tתל   אביב ",
    ],
)
def test_hebrew_variants_share_one_key(variant: str) -> None:
    assert normalize_for_matching(variant) == "קפה תל אביב"


@pytest.mark.parametrize("variant", ['בע"מ', "בע״מ", "בעמ", "בע'מ", "בע׳מ", "בע’מ", "בע”מ"])
def test_hebrew_abbreviation_quote_marks_fold(variant: str) -> None:
    assert normalize_for_matching(variant) == "בעמ"


def test_hebrew_final_letters_fold_to_regular_forms() -> None:
    assert normalize_for_matching("ךםןףץ") == "כמנפצ"
    assert normalize_for_matching("שלום") == normalize_for_matching("שלומ")


def test_hebrew_presentation_forms_fold() -> None:
    # U+FB2C: shin with dagesh and shin dot; U+FB31: bet with dagesh.
    assert normalize_for_matching("שּׁבּ") == "שב"


def test_matching_drops_format_characters_without_splitting_words() -> None:
    assert normalize_for_matching(f"می{ZWNJ}خواهم") == "میخواهم"
    assert normalize_for_matching(f"ab{ZWSP}cd") == "ABCD"


def test_matching_keeps_digits_of_any_script() -> None:
    assert normalize_for_matching("סניף 12") == "סניפ 12"
    assert normalize_for_matching("١٢٣") == "١٢٣"  # Arabic-Indic digits are numbers


def test_matching_key_is_idempotent() -> None:
    for text in ("Joe's Café", "קָפֶה תל־אביב בע״מ", "Ὀδυσσεύς", "مطعم"):
        key = normalize_for_matching(text)
        assert normalize_for_matching(key) == key


# ============================================================================= scripts


@pytest.mark.parametrize(
    ("char", "script"),
    [
        ("A", Script.LATIN),
        ("é", Script.LATIN),
        ("ß", Script.LATIN),
        ("Ａ", Script.LATIN),
        ("א", Script.HEBREW),
        ("ם", Script.HEBREW),
        ("שּׁ", Script.HEBREW),
        ("م", Script.ARABIC),
        ("ﻡ", Script.ARABIC),  # presentation form
        ("Ж", Script.CYRILLIC),
        ("Ω", Script.GREEK),
        ("中", Script.HAN),
        ("か", Script.KANA),
        ("カ", Script.KANA),
        ("한", Script.HANGUL),
        ("ก", Script.OTHER),  # Thai
        ("क", Script.OTHER),  # Devanagari
        ("1", Script.OTHER),
    ],
)
def test_script_of(char: str, script: Script) -> None:
    assert script_of(char) is script


def test_scripts_counts_letters_only() -> None:
    assert scripts("סופר דוגמה DEAL 12 #") == {Script.HEBREW, Script.LATIN}
    assert scripts("12 34 -") == frozenset()
    assert scripts("") == frozenset()
    assert scripts("קָ") == {Script.HEBREW}  # the vowel point is not a letter


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("SUPER DUGMA", "סופר דוגמה", False),
        ("סופר דוגמה DEAL", "DEAL RENT A CAR", True),
        ("סופר", "סופר", True),
        ("مطعم", "סופר", False),
        ("76", "SAMPLE", False),  # no letters on one side
        ("", "", False),
        ("ก", "क", True),  # both OTHER: treated as overlapping (documented limitation)
    ],
)
def test_scripts_overlap(a: str, b: str, expected: bool) -> None:
    assert scripts_overlap(a, b) is expected
    assert scripts_overlap(b, a) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("abc", True), ("א", True), ("中", True), ("123", False), ("", False), ("\u05b8", False)],
)
def test_has_letter(text: str, expected: bool) -> None:
    assert has_letter(text) is expected
