import time
from decimal import (
    ROUND_DOWN,
    ROUND_UP,
    Context,
    Decimal,
    Inexact,
    InvalidOperation,
    Rounded,
    getcontext,
    localcontext,
)
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from bookkeeping_assistant.money import (
    _AMOUNT_PATTERN,
    MAX_AMOUNT_TEXT_LENGTH,
    MAX_INTEGER_DIGITS,
    MONEY_CONTEXT,
    AmountParseError,
    Money,
    decimal_context_guard,
    parse_amount,
)

# ----------------------------------------------------------------------------- parse_amount


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12", "12.00"),
        ("12.5", "12.50"),
        ("12.05", "12.05"),
        ("0", "0.00"),
        ("0.00", "0.00"),
        ("-0.00", "0.00"),  # negative zero collapses
        ("(0.00)", "0.00"),
        (".50", "0.50"),
        ("$.50", "0.50"),
        ("-12.00", "-12.00"),
        ("+12.00", "12.00"),
        ("$1,234.56", "1234.56"),
        ("1,234,567.89", "1234567.89"),
        ("1234567.89", "1234567.89"),
        ("(12.00)", "-12.00"),
        ("($1,234.56)", "-1234.56"),
        ("-$12.00", "-12.00"),
        ("$-12.00", "-12.00"),
        ("  $ 12.00  ", "12.00"),
        ("- 12.00", "-12.00"),
        ("( 12.00 )", "-12.00"),
        ("0012.00", "12.00"),
        ("999999999999.99", "999999999999.99"),  # MAX_INTEGER_DIGITS integer digits
    ],
)
def test_parse_amount_accepts(raw: str, expected: str) -> None:
    result = parse_amount(raw)

    assert result == Decimal(expected)
    assert str(result) == expected  # exactly two decimal places, no negative zero
    assert isinstance(result, Decimal)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "$",
        "-",
        "()",
        ".",
        "1.234,56",  # European format is ambiguous
        "1.234",  # three decimals (or a European thousands separator)
        "12.345",
        "12.",
        "1,23",  # malformed grouping
        "1,2345.00",
        ",123",
        "12 34",
        "NaN",
        "nan",
        "Infinity",
        "-Infinity",
        "inf",
        "1e3",
        "12.00 USD",
        "USD 12.00",
        "€12.00",
        "(-12.00)",  # conflicting negative notations
        "-(12.00)",
        "(12.00",
        "12.00)",
        "--12.00",
        "-$-12.00",
        "+-12.00",
        "12-",
        "abc",
        "١٢٣",  # Arabic-Indic digits
        "1" * (MAX_INTEGER_DIGITS + 1),
    ],
)
def test_parse_amount_rejects(raw: str) -> None:
    with pytest.raises(AmountParseError):
        parse_amount(raw)


def test_amount_parse_error_is_value_error() -> None:
    assert issubclass(AmountParseError, ValueError)


# ----------------------------------------------------------------------------- Money type


class _Holder(BaseModel):
    amount: Money


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Decimal("12.3"), "12.30"),
        (Decimal("12.30"), "12.30"),
        (Decimal("12.300"), "12.30"),  # trailing zeros are not extra precision
        (Decimal("-0.00"), "0.00"),
        (12, "12.00"),
        ("12.30", "12.30"),
        ("-5", "-5.00"),
    ],
)
def test_money_accepts_and_quantizes(value: object, expected: str) -> None:
    holder = _Holder.model_validate({"amount": value})

    assert str(holder.amount) == expected


@pytest.mark.parametrize(
    "value",
    [
        12.30,  # float
        0.1,
        True,  # bool is an int subclass
        Decimal("12.345"),
        "12.345",
        Decimal("NaN"),
        Decimal("Infinity"),
        "NaN",
        "$12.00",  # formatted strings must go through parse_amount
        "1,234.00",
        Decimal("1" * (MAX_INTEGER_DIGITS + 1)),
    ],
)
def test_money_rejects(value: object) -> None:
    with pytest.raises(ValidationError):
        _Holder.model_validate({"amount": value})


def test_money_serializes_to_json_string_and_round_trips() -> None:
    holder = _Holder(amount=Decimal("1234.50"))

    json_text = holder.model_dump_json()

    assert json_text == '{"amount":"1234.50"}'
    assert _Holder.model_validate_json(json_text) == holder


def test_money_rejects_json_number_float() -> None:
    with pytest.raises(ValidationError):
        _Holder.model_validate_json('{"amount": 12.5}')


# ----------------------------------------------------------------------------- Decimal context

HOSTILE_CONTEXTS = [
    pytest.param(Context(prec=1), id="prec=1"),
    pytest.param(Context(prec=3, rounding=ROUND_DOWN), id="prec=3-round-down"),
    pytest.param(Context(prec=28, traps=[Inexact, Rounded]), id="trap-inexact-rounded"),
    pytest.param(Context(prec=2, rounding=ROUND_UP, traps=[Inexact, Rounded]), id="prec=2-traps"),
]


@pytest.mark.parametrize("context", HOSTILE_CONTEXTS)
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$1,234.56", "1234.56"),
        ("(999,999,999,999.99)", "-999999999999.99"),
        ("12.5", "12.50"),
        ("-0.00", "0.00"),
    ],
)
def test_parse_amount_ignores_caller_decimal_context(
    context: Context, raw: str, expected: str
) -> None:
    with localcontext(context):
        result = parse_amount(raw)
        assert getcontext().prec == context.prec  # caller context left untouched

    assert str(result) == expected


@pytest.mark.parametrize("context", HOSTILE_CONTEXTS)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1234.56", "1234.56"),
        (Decimal("-999999999999.99"), "-999999999999.99"),
        (Decimal("12.300"), "12.30"),
        (7, "7.00"),
    ],
)
def test_money_validation_ignores_caller_decimal_context(
    context: Context, value: object, expected: str
) -> None:
    with localcontext(context):
        holder = _Holder.model_validate({"amount": value})
        json_text = holder.model_dump_json()

    assert str(holder.amount) == expected
    assert json_text == f'{{"amount":"{expected}"}}'


@pytest.mark.parametrize("context", HOSTILE_CONTEXTS)
@pytest.mark.parametrize(
    "value", ["12.345", "1E+999999", "1e-999999", Decimal("sNaN"), "sNaN", 1.5]
)
def test_money_rejections_are_validation_errors_in_any_context(
    context: Context, value: object
) -> None:
    with localcontext(context), pytest.raises(ValidationError):
        _Holder.model_validate({"amount": value})


def test_decimal_context_guard_translates_decimal_signals() -> None:
    def failing_handler(value: object) -> object:
        raise InvalidOperation("simulated")

    with pytest.raises(ValueError, match=r"invalid decimal value \(InvalidOperation\)"):
        decimal_context_guard("1", failing_handler)  # type: ignore[arg-type]


def test_decimal_context_guard_runs_handler_in_money_context() -> None:
    seen: list[int] = []

    def handler(value: object) -> object:
        seen.append(getcontext().prec)
        return value

    with localcontext(Context(prec=2)):
        decimal_context_guard("1", handler)  # type: ignore[arg-type]

    assert seen == [MONEY_CONTEXT.prec]


# ----------------------------------------------------------------------------- bounded parsing


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda n: "(" + " " * n + "x", id="paren-whitespace-junk"),
        pytest.param(lambda n: "-" + " " * n + "x", id="sign-whitespace-junk"),
        pytest.param(lambda n: "($" + " " * n + "1 x)", id="paren-dollar-whitespace"),
        pytest.param(lambda n: "(-" + " \t" * n + "$x", id="mixed-whitespace"),
        pytest.param(lambda n: "1" * n + "x", id="long-digits-junk"),
        pytest.param(lambda n: "1" + ",123" * n + ",12", id="long-grouping-junk"),
    ],
)
def test_amount_pattern_is_linear_on_pathological_input(build: Any) -> None:
    """Regression: plain `\\s*` runs made these O(n^4). The old pattern needed ~30 s at n=200.

    This tests the private pattern directly, so the regex fix itself is covered and not hidden
    behind `MAX_AMOUNT_TEXT_LENGTH`.
    """
    text = build(200)

    started = time.perf_counter()
    match = _AMOUNT_PATTERN.match(text)
    elapsed = time.perf_counter() - started

    assert match is None
    assert elapsed < 0.5


@pytest.mark.parametrize(
    "raw",
    [
        "(" + " " * 62 + "x",  # just under the length limit: the regex itself must be fast
        "-" + " " * 62 + "x",
        "($" + " " * 58 + "1 x)",
        "(" + " " * 10_000 + "x",  # over the length limit
        "1" * 100_000,
    ],
)
def test_parse_amount_rejects_pathological_input_quickly(raw: str) -> None:
    started = time.perf_counter()
    with pytest.raises(AmountParseError):
        parse_amount(raw)

    assert time.perf_counter() - started < 0.5


def test_amount_text_length_boundary() -> None:
    at_limit = "(" + " " * (MAX_AMOUNT_TEXT_LENGTH - 7) + "12.00)"
    assert len(at_limit) == MAX_AMOUNT_TEXT_LENGTH

    assert parse_amount(at_limit) == Decimal("-12.00")
    with pytest.raises(AmountParseError, match="exceeds 64 characters"):
        parse_amount("( " + at_limit[1:])


def test_amount_length_limit_ignores_surrounding_whitespace() -> None:
    assert parse_amount(" " * 1_000 + "$1,234.56" + "\t" * 1_000) == Decimal("1234.56")


# ----------------------------------------------------------------------------- minus signs


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("−12.00", "-12.00"),  # Unicode minus sign
        ("−$1,234.56", "-1234.56"),
        ("$−12.00", "-12.00"),
        ("45.90-", "-45.90"),  # bank-style trailing minus
        ("1,234.56-", "-1234.56"),
        ("$45.90-", "-45.90"),
        ("12.5-", "-12.50"),
        (".50-", "-0.50"),
        ("0.00-", "0.00"),
    ],
)
def test_parse_amount_accepts_unicode_and_trailing_minus(raw: str, expected: str) -> None:
    assert str(parse_amount(raw)) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "12-",  # a trailing minus needs decimals, so a stray dash is not a sign
        "-45.90-",
        "−45.90-",
        "(45.90)-",
        "(45.90-)",
        "45.90 -",
        "45.90--",
        "45.90+",
        "−−12.00",
        "–" + "12.00",  # en dash is not a minus sign
        "₪45.90",  # amounts carry no currency; labels are handled by the caller
    ],
)
def test_parse_amount_rejects_malformed_minus_signs(raw: str) -> None:
    with pytest.raises(AmountParseError):
        parse_amount(raw)
