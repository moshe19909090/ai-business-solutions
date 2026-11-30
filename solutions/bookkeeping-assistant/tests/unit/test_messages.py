"""Catalog completeness and wording quality. Rendering mechanics are in test_message_rendering."""

import re
import unicodedata

import pytest

from bookkeeping_assistant.messages import (
    LEFT_TO_RIGHT_ISOLATE,
    POP_DIRECTIONAL_ISOLATE,
    Locale,
    finding_explanation_key,
    finding_title_key,
    load_catalog,
    placeholders,
    render,
    render_template,
    required_keys,
)
from bookkeeping_assistant.models import FINDING_MESSAGE_PARAMS, FindingMessage

LOCALES = list(Locale)

SAMPLE_VALUE = "-12.40"

ENGLISH_FORBIDDEN = re.compile(
    r"\b(error|wrong|incorrect|fraud|suspic|suspect|violat|invalid|fail|confiden)"
    r"|the receipt says",
    re.IGNORECASE,
)
"""Word-start stems the reviewer-facing English must not use (inflections are caught too)."""

HEBREW_FORBIDDEN_STEMS = (
    "שגיאה",
    "שגיאות",
    "שגיאת",
    "טעות",
    "טעויות",
    "הונאה",
    "הונאות",
    "חשוד",
    "חשודה",
    "חשודים",
    "חשודות",
    "חשד",
    "חשדות",
    "הפרה",
    "הפרות",
    "שגוי",
    "שגויה",
    "שגויים",
    "שגויות",
    "נכשל",
    "נכשלה",
    "נכשלו",
    "כישלון",
    "לא תקין",
    "לא תקינה",
    "לא תקינים",
    "לא תקינות",
    "רמת ביטחון",
    "רמת הביטחון",
    "רמת ודאות",
    "ביטחון",
)
"""Hebrew terms to avoid. Matched with up to three prefix letters (ו, ב, כ, ל, מ, ש, ה)."""

HEBREW_LETTER = re.compile(r"[א-ת]")


def _params_for(template: str) -> dict[str, str]:
    return dict.fromkeys(placeholders(template), SAMPLE_VALUE)


def _english_hits(text: str) -> list[str]:
    return [m.group(0) for m in ENGLISH_FORBIDDEN.finditer(text)]


def _hebrew_hits(text: str) -> list[str]:
    hits = []
    for stem in HEBREW_FORBIDDEN_STEMS:
        if re.search(rf"(?<![א-ת])[ובכלמשה]{{0,3}}{re.escape(stem)}(?![א-ת])", text):
            hits.append(stem)
    return hits


@pytest.mark.parametrize("locale", LOCALES)
def test_catalog_keys_equal_required_keys(locale: Locale) -> None:
    assert set(load_catalog(locale).messages) == required_keys()


@pytest.mark.parametrize("locale", LOCALES)
def test_every_template_renders_with_sample_params(locale: Locale) -> None:
    catalog = load_catalog(locale)
    for key, template in catalog.messages.items():
        rendered = render(key, _params_for(template), locale=locale)
        assert rendered.strip(), key
        assert "{" not in rendered, key
        assert "}" not in rendered, key


@pytest.mark.parametrize("locale", LOCALES)
def test_finding_templates_use_only_contract_params(locale: Locale) -> None:
    catalog = load_catalog(locale)
    for message in FindingMessage:
        allowed = FINDING_MESSAGE_PARAMS[message]
        for key in (finding_title_key(message), finding_explanation_key(message)):
            assert placeholders(catalog.messages[key]) <= allowed, key


@pytest.mark.parametrize("message", list(FindingMessage))
def test_titles_use_no_more_than_explanations(message: FindingMessage) -> None:
    for locale in LOCALES:
        messages = load_catalog(locale).messages
        title = placeholders(messages[finding_title_key(message)])
        explanation = placeholders(messages[finding_explanation_key(message)])
        assert title <= explanation


def test_non_finding_templates_have_no_placeholders() -> None:
    for locale in LOCALES:
        for key, template in load_catalog(locale).messages.items():
            if not key.startswith("finding."):
                assert placeholders(template) == frozenset(), (locale, key)


def test_hebrew_placeholders_match_english_per_key() -> None:
    english = load_catalog(Locale.EN).messages
    hebrew = load_catalog(Locale.HE).messages
    for key, template in english.items():
        assert placeholders(hebrew[key]) == placeholders(template), key


def test_catalog_directions() -> None:
    assert load_catalog(Locale.EN).direction == "ltr"
    assert load_catalog(Locale.HE).direction == "rtl"


@pytest.mark.parametrize("locale", LOCALES)
def test_templates_have_no_format_characters(locale: Locale) -> None:
    for key, template in load_catalog(locale).messages.items():
        bad = [c for c in template if unicodedata.category(c) == "Cf"]
        assert not bad, (key, [hex(ord(c)) for c in bad])


@pytest.mark.parametrize("locale", LOCALES)
def test_templates_are_nfc_and_trimmed(locale: Locale) -> None:
    for key, template in load_catalog(locale).messages.items():
        assert unicodedata.is_normalized("NFC", template), key
        assert template == template.strip(), key
        assert "  " not in template, key


def test_hebrew_templates_contain_hebrew_letters() -> None:
    # No exceptions: even technical labels ("SHA-256") are written with Hebrew words around them.
    for key, template in load_catalog(Locale.HE).messages.items():
        assert HEBREW_LETTER.search(template), key


def test_english_has_no_hebrew_and_hebrew_has_no_untranslated_english_sentences() -> None:
    for key, template in load_catalog(Locale.EN).messages.items():
        assert not HEBREW_LETTER.search(template), key
    allowed_latin = re.compile(r"^(?:AI|SHA-256)$")
    for key, template in load_catalog(Locale.HE).messages.items():
        latin_words = re.findall(
            r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|[A-Za-z]", re.sub(r"\{[a-z_]+\}", "", template)
        )
        for word in latin_words:
            assert allowed_latin.match(word), (key, word)


def test_forbidden_vocabulary_absent() -> None:
    for key, template in load_catalog(Locale.EN).messages.items():
        assert not _english_hits(template), key
    for key, template in load_catalog(Locale.HE).messages.items():
        assert not _hebrew_hits(template), key


def test_forbidden_checkers_catch_examples() -> None:
    assert _english_hits("An Error was found") == ["Error"]
    assert _english_hits("It failed") == ["fail"]
    assert _english_hits("Suspicious item") == ["Suspic"]
    assert not _english_hits("terrorist")
    assert _hebrew_hits("הפרש סכום") == []  # similar-looking word, not a forbidden term
    assert _hebrew_hits("משגיאהו") == []  # stem inside a longer word
    assert _hebrew_hits("נמצאה שגיאה") == ["שגיאה"]
    assert _hebrew_hits("בטעות") == ["טעות"]
    assert _hebrew_hits("והשגיאה") == ["שגיאה"]
    assert "נכשלה" in _hebrew_hits("נכשלה")


@pytest.mark.parametrize("locale", LOCALES)
def test_no_currency_symbols_or_confidence_percentages(locale: Locale) -> None:
    for key, template in load_catalog(locale).messages.items():
        assert not re.search(r"[$€£₪¥]", template), key
        assert "%" not in template, key


def test_severity_labels_read_as_review_priority() -> None:
    english = load_catalog(Locale.EN).messages
    assert [english[f"severity.{s}"] for s in ("high", "medium", "low", "info")] == [
        "Review first",
        "Review",
        "Low priority",
        "For information",
    ]
    for locale in LOCALES:
        messages = load_catalog(locale).messages
        for severity in ("high", "medium", "low", "info"):
            assert not re.search(r"risk|סיכון", messages[f"severity.{severity}"], re.IGNORECASE)


def test_money_is_written_with_iso_code_placeholder() -> None:
    for locale in LOCALES:
        messages = load_catalog(locale).messages
        for message in (FindingMessage.MISSING_DOCUMENT, FindingMessage.AMOUNT_MISMATCH):
            template = messages[finding_explanation_key(message)]
            for amount in ("amount", "bank_amount", "document_total", "difference", "threshold"):
                if f"{{{amount}}}" in template:
                    assert f"{{{amount}}} {{currency}}" in template, (locale, amount)


def test_hebrew_explanation_isolates_negative_amount() -> None:
    template = load_catalog(Locale.HE).messages[
        finding_explanation_key(FindingMessage.MISSING_DOCUMENT)
    ]
    params = {"amount": "-120.00", "currency": "ILS", "date": "2026-03-05", "threshold": "250.00"}
    text = render_template(template, params, direction="rtl")

    assert f"{LEFT_TO_RIGHT_ISOLATE}-120.00{POP_DIRECTIONAL_ISOLATE}" in text
    assert f"{LEFT_TO_RIGHT_ISOLATE}ILS{POP_DIRECTIONAL_ISOLATE}" in text
    assert text == render(
        finding_explanation_key(FindingMessage.MISSING_DOCUMENT), params, locale=Locale.HE
    )


def test_hebrew_render_wraps_every_param_and_english_does_not() -> None:
    key = finding_explanation_key(FindingMessage.AMOUNT_MISMATCH)
    params = {
        "bank_amount": "-50.00",
        "document_total": "45.00",
        "difference": "5.00",
        "currency": "USD",
    }
    hebrew = render(key, params, locale=Locale.HE)
    english = render(key, params, locale=Locale.EN)

    assert hebrew.count(LEFT_TO_RIGHT_ISOLATE) == hebrew.count(POP_DIRECTIONAL_ISOLATE) == 6
    assert LEFT_TO_RIGHT_ISOLATE not in english


def test_explanations_do_not_need_a_vendor_name() -> None:
    for locale in LOCALES:
        for key, template in load_catalog(locale).messages.items():
            assert "{vendor" not in template, (locale, key)


def test_disclaimer_states_limits_in_both_languages() -> None:
    english = load_catalog(Locale.EN).messages["report.disclaimer"].lower()
    for phrase in ("not an accounting, audit, tax or legal", "ai-read", "does not change"):
        assert phrase in english
    hebrew = load_catalog(Locale.HE).messages["report.disclaimer"]
    for phrase in ("חשבונאית", "ביקורת", "מס", "משפטית", "אינו משנה", "AI"):
        assert phrase in hebrew


def test_every_english_ai_read_label_keeps_ai_in_hebrew() -> None:
    english = load_catalog(Locale.EN).messages
    hebrew = load_catalog(Locale.HE).messages
    for key, template in english.items():
        if "AI-read" in template:
            assert "AI" in hebrew[key], key
