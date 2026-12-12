"""OpenAIExtractor with a mocked client. No network, no API key."""

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from bookkeeping_assistant.extraction.base import ExtractorConfigurationError
from bookkeeping_assistant.extraction.openai_extractor import (
    RESPONSE_SCHEMA,
    OpenAIExtractor,
    ground_amounts,
)
from bookkeeping_assistant.extraction.schema import (
    DocumentExtraction,
    ExtractionErrorCode,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import UploadedFile, ingest_documents

PDF = b"%PDF-1.4 synthetic receipt"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def field(value: str | None, quote: str | None = None) -> dict[str, Any]:
    return {"value": value, "source_text": quote, "page": 1}


def payload(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = dict.fromkeys(
        (
            "document_type",
            "vendor_name",
            "document_date",
            "total",
            "subtotal",
            "tax",
            "tip",
            "currency",
            "document_number",
        )
    )
    data.update(
        document_type=field("receipt"),
        vendor_name=field("Sample Coffee Co.", "Sample Coffee Co."),
        document_date=field("03/02/2026", "03/02/2026"),
        total=field("$12.40", "TOTAL $12.40"),
        currency=field("$", "$12.40"),
    )
    data.update(overrides)
    return data


def message(*parts: Any, status: str = "completed") -> Any:
    item = SimpleNamespace(type="message", content=list(parts))
    return SimpleNamespace(status=status, output=[item])


def text(value: str) -> Any:
    return SimpleNamespace(type="output_text", text=value)


class FakeResponses:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def make(outcome: Any) -> tuple[OpenAIExtractor, FakeResponses]:
    responses = FakeResponses(outcome)
    client: Any = SimpleNamespace(responses=responses)
    return OpenAIExtractor(api_key="sk-test", model="test-model", client=client), responses


def run(extractor: OpenAIExtractor, content: bytes = PDF, name: str = "r.pdf") -> Any:
    doc = ingest_documents([UploadedFile(name, content)]).documents[0]
    return asyncio.run(extractor.extract(doc))


def status_error(cls: type[openai.APIStatusError], http_status: int, **body: Any) -> Exception:
    response = httpx.Response(http_status, request=REQUEST)
    return cls("boom", response=response, body=body or None)


def test_valid_output_is_validated_and_tagged_with_the_model() -> None:
    extractor, responses = make(message(text(json.dumps(payload()))))
    result = run(extractor)
    assert result.status is ExtractionStatus.OK
    assert result.model == "test-model"
    assert result.extraction is not None
    assert result.extraction.total is not None
    assert result.extraction.total.value == "$12.40"
    call = responses.calls[0]
    assert call["store"] is False
    assert call["model"] == "test-model"
    assert call["text"]["format"]["strict"] is True


def test_pdf_is_sent_as_input_file_without_the_filename() -> None:
    extractor, responses = make(message(text(json.dumps(payload()))))
    run(extractor, PDF, "secret-client-name.pdf")
    part = responses.calls[0]["input"][0]["content"][1]
    assert part["type"] == "input_file"
    assert part["filename"] == "document.pdf"
    assert base64.b64decode(part["file_data"].split(",", 1)[1]) == PDF
    assert "secret-client-name" not in json.dumps(responses.calls[0])


def test_image_is_sent_as_input_image() -> None:
    extractor, responses = make(message(text(json.dumps(payload()))))
    run(extractor, PNG, "r.png")
    part = responses.calls[0]["input"][0]["content"][1]
    assert part["type"] == "input_image"
    assert part["image_url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        (message(SimpleNamespace(type="refusal", refusal="no")), ExtractionErrorCode.REFUSAL),
        (message(text("{}"), status="incomplete"), ExtractionErrorCode.INCOMPLETE_OUTPUT),
        (message(text("not json")), ExtractionErrorCode.INVALID_OUTPUT),
        (message(text(json.dumps({**payload(), "extra": 1}))), ExtractionErrorCode.INVALID_OUTPUT),
        (message(text(json.dumps(payload(total=12.4)))), ExtractionErrorCode.INVALID_OUTPUT),
        (SimpleNamespace(status="completed", output=[]), ExtractionErrorCode.PROVIDER_ERROR),
        (SimpleNamespace(status="failed", output=[]), ExtractionErrorCode.PROVIDER_ERROR),
        (openai.APITimeoutError(request=REQUEST), ExtractionErrorCode.TIMEOUT),
        (openai.APIConnectionError(request=REQUEST), ExtractionErrorCode.TIMEOUT),
        (status_error(openai.RateLimitError, 429), ExtractionErrorCode.RATE_LIMITED),
        (status_error(openai.BadRequestError, 400), ExtractionErrorCode.PROVIDER_ERROR),
        (status_error(openai.InternalServerError, 500), ExtractionErrorCode.PROVIDER_ERROR),
    ],
)
def test_per_document_problems_are_failed_results_not_exceptions(
    outcome: Any, code: ExtractionErrorCode
) -> None:
    extractor, _ = make(outcome)
    result = run(extractor)
    assert result.status is ExtractionStatus.FAILED
    assert result.error_code is code
    assert result.extraction is None


@pytest.mark.parametrize(
    "error",
    [
        status_error(openai.AuthenticationError, 401),
        status_error(openai.PermissionDeniedError, 403),
        status_error(openai.NotFoundError, 404),
        status_error(openai.RateLimitError, 429, code="insufficient_quota"),
    ],
)
def test_setup_problems_abort_instead_of_failing_every_document(error: Exception) -> None:
    extractor, _ = make(error)
    with pytest.raises(ExtractorConfigurationError):
        run(extractor)


def test_an_unchanged_file_is_extracted_once() -> None:
    extractor, responses = make(message(text(json.dumps(payload()))))
    run(extractor)
    run(extractor, name="renamed.pdf")
    assert len(responses.calls) == 1


def test_failures_are_not_cached() -> None:
    extractor, responses = make(message(text("not json")))
    run(extractor)
    run(extractor)
    assert len(responses.calls) == 2


def test_an_amount_missing_from_its_own_quote_is_dropped_not_kept() -> None:
    data = DocumentExtraction.model_validate(payload(total=field("$99.99", "TOTAL $12.40")))
    grounded = ground_amounts(data)
    assert grounded.total is not None
    assert grounded.total.value is None
    assert grounded.total.source_text == "TOTAL $12.40"


def test_grounded_and_unquoted_amounts_are_untouched() -> None:
    data = DocumentExtraction.model_validate(payload(tax=field("1.00", None)))
    assert ground_amounts(data) == data


def test_ungrounded_total_reaches_the_result_as_not_found() -> None:
    extractor, _ = make(message(text(json.dumps(payload(total=field("$99.99", "TOTAL $12.40"))))))
    result = run(extractor)
    assert result.extraction is not None
    assert result.extraction.total is not None
    assert result.extraction.total.value is None


def test_response_schema_is_openai_strict_compatible() -> None:
    def check(node: object) -> None:
        if isinstance(node, dict):
            if "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["properties"]) == set(node["required"])
            for forbidden in ("maxLength", "minimum", "maximum", "default"):
                assert forbidden not in node
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(RESPONSE_SCHEMA)


def test_reasoning_effort_is_sent_only_when_configured() -> None:
    responses = FakeResponses(message(text(json.dumps(payload()))))
    client: Any = SimpleNamespace(responses=responses)
    plain = OpenAIExtractor(api_key="k", model="m", client=client)
    tuned = OpenAIExtractor(api_key="k", model="m", client=client, reasoning_effort="low")
    run(plain)
    run(tuned, PNG, "x.png")
    assert "reasoning" not in responses.calls[0]
    assert responses.calls[1]["reasoning"] == {"effort": "low"}
