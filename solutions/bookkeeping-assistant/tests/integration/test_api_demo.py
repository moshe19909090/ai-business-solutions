"""API and end-to-end tests over the bundled synthetic demo datasets (offline, no API key).

These double as the demo acceptance gate: the findings listed here are the ones the 5-minute
demo script walks through.
"""

import asyncio
import json
import time
from collections import Counter
from collections.abc import Iterator
from typing import Any, Final

import pytest
from fastapi.testclient import TestClient

from bookkeeping_assistant.api import DEFAULT_DEMO_DIR, create_app
from bookkeeping_assistant.extraction.base import ExtractorConfigurationError
from bookkeeping_assistant.extraction.schema import ExtractionResult
from bookkeeping_assistant.ingestion import IngestedDocument
from bookkeeping_assistant.settings import Settings

DEMO: Final = DEFAULT_DEMO_DIR
Files = list[tuple[str, tuple[str, bytes, str]]]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Settings())) as c:
        yield c


def demo_request(name: str) -> tuple[Files, dict[str, str]]:
    folder = DEMO / name
    profile = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    files: Files = [
        (
            "transactions",
            ("transactions.csv", (folder / "transactions.csv").read_bytes(), "text/csv"),
        )
    ]
    files += [
        ("documents", (n, (folder / "documents" / n).read_bytes(), "application/octet-stream"))
        for n in profile["documents"]
    ]
    form = {k: str(v) for k, v in profile.items() if k not in ("label", "documents")}
    return files, form


def finish(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(100):
        body: dict[str, Any] = client.get(f"/api/reviews/{job_id}").json()
        if body["status"] != "processing":
            return body
        time.sleep(0.05)
    raise AssertionError("review did not finish")


def run_demo(client: TestClient, name: str) -> dict[str, Any]:
    files, form = demo_request(name)
    response = client.post("/api/reviews", files=files, data=form)
    assert response.status_code == 202, response.text
    body = finish(client, response.json()["id"])
    assert body["status"] == "done", body
    return body


def summary(body: dict[str, Any]) -> Counter[tuple[str, str]]:
    return Counter((f["message"], f["severity"]) for f in body["result"]["report"]["findings"])


def test_usd_english_demo_findings(client: TestClient) -> None:
    body = run_demo(client, "usd-en")
    assert summary(body) == Counter(
        {
            ("duplicate_document_exact", "high"): 1,
            ("incomplete_document", "high"): 1,  # blurry photo
            ("missing_document", "medium"): 3,
            ("amount_mismatch", "medium"): 1,
            ("duplicate_document_probable", "medium"): 1,
            ("ambiguous_match", "medium"): 2,
            ("incomplete_document", "medium"): 1,  # euro receipt on a USD account
            ("incomplete_document", "low"): 1,  # lone "$": currency not confirmed
            ("unmatched_document", "info"): 1,
        }
    )
    matches = {m["transaction_id"]: m["status"] for m in body["result"]["report"]["matches"]}
    assert [t for t, s in matches.items() if s == "matched"] == ["T01", "T02", "T03"]


def test_ils_hebrew_demo_findings(client: TestClient) -> None:
    body = run_demo(client, "ils-he")
    report = body["result"]["report"]
    assert report["locale"] == "he"
    assert report["direction"] == "rtl"
    assert report["config"]["account"]["currency"] == "ILS"
    assert summary(body) == Counter(
        {
            ("duplicate_document_exact", "high"): 1,
            ("missing_document", "medium"): 1,
            ("amount_mismatch", "medium"): 1,
            ("ambiguous_match", "medium"): 1,
            ("incomplete_document", "medium"): 1,  # a dollar document on a shekel account
            ("unmatched_document", "info"): 1,
        }
    )
    assert any("א" <= c <= "ת" for c in report["findings"][0]["title"])


def test_a_uncertain_match_is_never_reported_as_matched(client: TestClient) -> None:
    body = run_demo(client, "usd-en")
    report = body["result"]["report"]
    by_id = {m["transaction_id"]: m for m in report["matches"]}
    for ambiguous in ("T07", "T08"):  # two plausible documents each
        assert by_id[ambiguous]["status"] == "ambiguous"
        assert by_id[ambiguous]["document_id"] is None
    assert by_id["T04"]["status"] == "unmatched"


def test_amounts_are_decimal_strings_in_the_json(client: TestClient) -> None:
    body = run_demo(client, "usd-en")
    assert {t["amount"] for t in body["result"]["transactions"]} >= {"-12.40", "2500.00"}
    assert all(isinstance(t["amount"], str) for t in body["result"]["transactions"])


def test_exports(client: TestClient) -> None:
    job_id = run_demo(client, "usd-en")["id"]
    csv_response = client.get(f"/api/reviews/{job_id}/report.csv")
    assert csv_response.status_code == 200
    assert csv_response.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv_response.headers["content-disposition"]
    assert csv_response.content.startswith(b"\xef\xbb\xbf")
    json_response = client.get(f"/api/reviews/{job_id}/report.json")
    assert json.loads(json_response.content)["summary"]["total"] == 12


def test_progress_is_reported(client: TestClient) -> None:
    body = run_demo(client, "usd-en")
    assert body["progress"] == {"done": 10, "total": 10}
    assert "offline" in body["extractor"]


def test_config_lists_demos_and_never_the_key(client: TestClient) -> None:
    body = client.get("/api/config").json()
    assert body["live_ai"] is False
    assert {d["name"] for d in body["demos"]} == {"usd-en", "ils-he"}
    assert "key" not in json.dumps(body).lower()


# ----------------------------------------------------------------------------- bad input


def post(client: TestClient, files: Files, **form: str) -> Any:
    return client.post("/api/reviews", files=files, data=form)


def test_malformed_csv_is_a_422_with_row_issues(client: TestClient) -> None:
    files, _ = demo_request("usd-en")
    files[0] = (
        "transactions",
        ("t.csv", b"date,description,amount\nnot-a-date,X,abc\n", "text/csv"),
    )
    response = post(client, files)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_csv"
    assert detail["issues"][0]["row_number"] == 2


def test_unsupported_document_is_rejected_by_signature_not_name(client: TestClient) -> None:
    files, _ = demo_request("usd-en")
    files.append(("documents", ("receipt.pdf", b"MZ this is not a pdf", "application/pdf")))
    response = post(client, files)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_documents"
    assert detail["issues"][0]["code"] == "unsupported_type"


def test_missing_documents_is_a_clear_422(client: TestClient) -> None:
    files, _ = demo_request("usd-en")
    response = post(client, files[:1])
    assert response.status_code == 422
    assert "documents" in response.json()["detail"]["message"]


def test_ils_account_requires_explicit_thresholds(client: TestClient) -> None:
    files, form = demo_request("ils-he")
    del form["missing_document_threshold"], form["high_severity_delta"]
    response = post(client, files, **form)
    assert response.status_code == 422
    assert "must be set explicitly" in response.json()["detail"]["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("account_currency", "EUR"), ("date_order", "ymd"), ("locale", "fr"), ("csv_encoding", "x")],
)
def test_unsupported_options_are_rejected(client: TestClient, field: str, value: str) -> None:
    files, form = demo_request("usd-en")
    form[field] = value
    assert post(client, files, **form).status_code == 422


def test_unknown_review_and_unfinished_export(client: TestClient) -> None:
    assert client.get("/api/reviews/nope").status_code == 404
    assert client.get("/api/reviews/nope/report.csv").status_code == 404


@pytest.mark.parametrize("path", ["../profile.json", "..%2Fprofile.json", "x/../../a"])
def test_demo_files_cannot_escape_the_demo_folder(client: TestClient, path: str) -> None:
    assert client.get(f"/api/demo-files/usd-en/documents/{path}").status_code in (404, 422)


def test_byte_identical_uploads_are_processed_once_and_reported(client: TestClient) -> None:
    body = run_demo(client, "usd-en")
    report = body["result"]["report"]
    assert [d["filename"] for d in report["inputs"]["duplicate_uploads"]] == [
        "lakeside-books-copy.pdf"
    ]
    assert body["progress"]["total"] == len(report["inputs"]["documents"])


class BrokenKeyExtractor:
    async def extract(self, document: IngestedDocument) -> ExtractionResult:
        raise ExtractorConfigurationError("OpenAI rejected the API key or its permissions")


class CrashingExtractor:
    async def extract(self, document: IngestedDocument) -> ExtractionResult:
        raise RuntimeError("secret internal detail")


def test_a_configuration_problem_fails_the_review_loudly_not_silently() -> None:
    with TestClient(create_app(Settings(), extractor=BrokenKeyExtractor())) as client:
        files, form = demo_request("usd-en")
        body = finish(client, post(client, files, **form).json()["id"])
    assert body["status"] == "failed"
    assert "API key" in body["error"]
    assert body["result"] is None  # no report that merely looks plausible


def test_an_unexpected_crash_does_not_leak_internals() -> None:
    with TestClient(create_app(Settings(), extractor=CrashingExtractor())) as client:
        files, form = demo_request("usd-en")
        body = finish(client, post(client, files, **form).json()["id"])
    assert body["status"] == "failed"
    assert "secret internal detail" not in json.dumps(body)


def test_exports_are_refused_until_the_review_has_finished() -> None:
    class Hanging:
        async def extract(self, document: IngestedDocument) -> ExtractionResult:
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

    with TestClient(create_app(Settings(), extractor=Hanging())) as client:
        files, form = demo_request("usd-en")
        job_id = post(client, files, **form).json()["id"]
        assert client.get(f"/api/reviews/{job_id}/report.csv").status_code == 409
