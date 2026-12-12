"""Local demo API: upload, review in the background, report and exports, and a small web UI.

Single process, in-memory jobs, no authentication, no persistence. It is meant to be run on a
developer's machine with synthetic data. It is not a multi-tenant or production service.
"""

import asyncio
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.export import report_to_csv
from bookkeeping_assistant.extraction.base import (
    Extractor,
    ExtractorConfigurationError,
    FakeExtractor,
)
from bookkeeping_assistant.extraction.openai_extractor import OpenAIExtractor
from bookkeeping_assistant.ingestion import (
    CsvValidationError,
    DocumentValidationError,
    IngestionError,
    UploadedFile,
)
from bookkeeping_assistant.messages import Locale, load_catalog
from bookkeeping_assistant.pipeline import ReviewOutput, prepare_review, run_review
from bookkeeping_assistant.profiles import (
    SUPPORTED_ACCOUNT_CURRENCIES,
    AccountProfile,
    CsvEncoding,
    DateOrder,
    RegionalFormat,
)
from bookkeeping_assistant.settings import ExtractorKind, Settings, SettingsError, load_settings

logger = logging.getLogger("bookkeeping_assistant.api")

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_DEMO_DIR: Final = PROJECT_ROOT / "demo"
STATIC_DIR: Final = Path(__file__).resolve().parent / "static"
MAX_JOBS: Final = 25
_SAFE_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._() \-]{0,119}")
_LABEL_PREFIXES: Final = ("severity.", "next_action.", "hint.")

JobStatus = Literal["processing", "done", "failed"]


@dataclass
class Job:
    id: str
    total_documents: int
    status: JobStatus = "processing"
    done_documents: int = 0
    error: str | None = None
    output: ReviewOutput | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)


@dataclass
class AppState:
    settings: Settings
    extractor: Extractor
    demo_dir: Path
    jobs: dict[str, Job] = field(default_factory=dict)


def build_extractor(settings: Settings, demo_dir: Path) -> Extractor:
    if settings.extractor is ExtractorKind.OPENAI:
        assert settings.openai_api_key is not None
        assert settings.openai_model is not None
        return OpenAIExtractor(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            timeout=settings.timeout_seconds,
            reasoning_effort=settings.openai_reasoning_effort,
        )
    fixtures: dict[str, str] = {}
    for path in sorted(demo_dir.glob("*/extractions/*.json")):
        fixtures[path.stem] = path.read_text(encoding="utf-8")
    return FakeExtractor(fixtures)


def create_app(
    settings: Settings | None = None,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    *,
    extractor: Extractor | None = None,
) -> FastAPI:
    """Build the app. `extractor` overrides the one the settings select (used by tests)."""
    settings = settings or Settings()
    state = AppState(settings, extractor or build_extractor(settings, demo_dir), demo_dir)
    app = FastAPI(title="Bookkeeping Exception Assistant (demo)", docs_url="/api/docs")

    def get_state() -> AppState:
        return state

    State = Annotated[AppState, Depends(get_state)]  # noqa: N806

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def config(state: State) -> dict[str, Any]:
        return {
            "extractor": state.settings.extractor.value,
            "extractor_label": state.settings.extractor_label,
            "live_ai": state.settings.extractor is ExtractorKind.OPENAI,
            "currencies": sorted(SUPPORTED_ACCOUNT_CURRENCIES),
            "demos": _list_demos(state.demo_dir),
        }

    @app.get("/api/demo-files/{demo}/{kind}/{name}")
    def demo_file(demo: str, kind: Literal["documents"], name: str, state: State) -> FileResponse:
        path = _demo_path(state.demo_dir, demo, kind, name)
        return FileResponse(path)

    @app.get("/api/demo-files/{demo}/transactions.csv")
    def demo_csv(demo: str, state: State) -> FileResponse:
        return FileResponse(_demo_path(state.demo_dir, demo, None, "transactions.csv"))

    @app.post("/api/reviews", status_code=202)
    async def create_review(
        state: State,
        transactions: Annotated[UploadFile, File()],
        documents: Annotated[list[UploadFile], File()],
        account_currency: Annotated[str, Form()] = "USD",
        date_order: Annotated[str, Form()] = "mdy",
        csv_encoding: Annotated[str, Form()] = "utf-8",
        locale: Annotated[str, Form()] = "en",
        missing_document_threshold: Annotated[str | None, Form()] = None,
        high_severity_delta: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        review_config = _build_config(
            account_currency,
            date_order,
            csv_encoding,
            missing_document_threshold,
            high_severity_delta,
        )
        report_locale = _parse_enum(Locale, locale, "locale")
        csv_bytes = await transactions.read()
        uploads = [UploadedFile(filename=f.filename, content=await f.read()) for f in documents]
        try:
            prepared = prepare_review(csv_bytes, uploads, review_config, report_locale)
        except IngestionError as error:
            raise HTTPException(status_code=422, detail=_ingestion_detail(error)) from error

        job = Job(id=uuid.uuid4().hex[:12], total_documents=len(prepared.documents.documents))
        _remember(state, job)

        def progress(done: int, _total: int) -> None:
            job.done_documents = done

        async def work() -> None:
            try:
                job.output = await run_review(
                    prepared,
                    state.extractor,
                    concurrency=state.settings.max_concurrency,
                    on_extracted=progress,
                )
                job.status = "done"
            except ExtractorConfigurationError as error:
                job.status, job.error = "failed", str(error)
            except Exception:
                logger.exception("review %s failed", job.id)
                job.status, job.error = (
                    "failed",
                    "The review failed unexpectedly. See the server log.",
                )

        job.task = asyncio.create_task(work())
        return {"id": job.id, "status": job.status, "total_documents": job.total_documents}

    @app.get("/api/reviews/{job_id}")
    def get_review(job_id: str, state: State) -> dict[str, Any]:
        job = _job(state, job_id)
        body: dict[str, Any] = {
            "id": job.id,
            "status": job.status,
            "progress": {"done": job.done_documents, "total": job.total_documents},
            "extractor": state.settings.extractor_label,
            "error": job.error,
            "result": None,
        }
        if job.output is not None:
            report = job.output.report
            body["result"] = {
                "report": report.model_dump(mode="json"),
                "transactions": [
                    {
                        "id": t.id,
                        "row": t.row_number,
                        "date": t.posted_date.isoformat(),
                        "description": t.description,
                        "amount": str(t.amount),
                    }
                    for t in job.output.transactions.transactions
                ],
                "labels": _labels(report.locale),
            }
        return body

    @app.get("/api/reviews/{job_id}/report.json")
    def download_json(job_id: str, state: State) -> Response:
        output = _finished(state, job_id)
        return Response(
            output.report.model_dump_json(indent=2),
            media_type="application/json",
            headers=_attachment(f"review-{output.report.report_id}.json"),
        )

    @app.get("/api/reviews/{job_id}/report.csv")
    def download_csv(job_id: str, state: State) -> Response:
        output = _finished(state, job_id)
        return Response(
            report_to_csv(output.report, output.transactions).encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers=_attachment(f"review-{output.report.report_id}.csv"),
        )

    @app.exception_handler(RequestValidationError)
    def bad_form(_request: Request, error: RequestValidationError) -> JSONResponse:
        missing = sorted({str(e["loc"][-1]) for e in error.errors() if e["type"] == "missing"})
        message = (
            f"Missing: {', '.join(missing)}. Upload a transactions CSV and at least one document."
            if missing
            else "The request could not be read."
        )
        return JSONResponse({"detail": {"code": "invalid_request", "message": message}}, 422)

    return app


def create_app_from_env() -> FastAPI:
    """uvicorn factory: ``uvicorn bookkeeping_assistant.api:create_app_from_env --factory``."""
    try:
        settings = load_settings(env_file=PROJECT_ROOT / ".env")
    except SettingsError as error:
        raise SystemExit(f"Configuration error: {error}") from None
    return create_app(settings)


# ----------------------------------------------------------------------------- helpers


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=422, detail={"code": "invalid_request", "message": message})


def _remember(state: AppState, job: Job) -> None:
    state.jobs[job.id] = job
    while len(state.jobs) > MAX_JOBS:
        oldest = next(iter(state.jobs))
        del state.jobs[oldest]


def _job(state: AppState, job_id: str) -> Job:
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail={"code": "not_found", "message": "No such review."}
        )
    return job


def _finished(state: AppState, job_id: str) -> ReviewOutput:
    job = _job(state, job_id)
    if job.output is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "not_ready", "message": "The review has not finished successfully."},
        )
    return job.output


def _attachment(name: str) -> dict[str, str]:
    return {"Content-Disposition": f'attachment; filename="{name}"'}


def _parse_enum[E: (Locale, DateOrder, CsvEncoding)](kind: type[E], value: str, name: str) -> E:
    try:
        return kind(value)
    except ValueError:
        allowed = ", ".join(m.value for m in kind)
        raise _bad_request(f"{name} must be one of: {allowed}") from None


def _money(name: str, value: str | None) -> Decimal | None:
    if value is None or not value.strip():
        return None
    try:
        return Decimal(value.strip())
    except InvalidOperation:
        raise _bad_request(f"{name} must be a decimal number") from None


def _build_config(
    currency: str,
    date_order: str,
    csv_encoding: str,
    missing_threshold: str | None,
    high_delta: str | None,
) -> ReviewConfig:
    if currency not in SUPPORTED_ACCOUNT_CURRENCIES:
        allowed = ", ".join(sorted(SUPPORTED_ACCOUNT_CURRENCIES))
        raise _bad_request(f"account_currency must be one of: {allowed}")
    kwargs: dict[str, Any] = {
        "account": AccountProfile(currency=currency),
        "regional": RegionalFormat(
            date_order=_parse_enum(DateOrder, date_order, "date_order"),
            csv_encoding=_parse_enum(CsvEncoding, csv_encoding, "csv_encoding"),
        ),
    }
    if (threshold := _money("missing_document_threshold", missing_threshold)) is not None:
        kwargs["missing_document_threshold"] = threshold
    if (delta := _money("high_severity_delta", high_delta)) is not None:
        kwargs["high_severity_delta"] = delta
    try:
        return ReviewConfig(**kwargs)
    except ValidationError as error:
        message = "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in error.errors())
        raise _bad_request(message) from None


def _ingestion_detail(error: IngestionError) -> dict[str, Any]:
    messages = {
        CsvValidationError: "The transactions CSV could not be read.",
        DocumentValidationError: "Some documents were rejected.",
    }
    issues = getattr(error, "issues", ())
    return {
        "code": error.code,
        "message": messages.get(type(error), str(error)),
        "issues": [i.model_dump(mode="json") for i in issues],
    }


def _labels(locale: Locale) -> dict[str, str]:
    """Catalog wording for the coded values the UI shows (severity, next step, caveat)."""
    catalog = load_catalog(locale)
    return {k: v for k, v in catalog.messages.items() if k.startswith(_LABEL_PREFIXES)}


def _list_demos(demo_dir: Path) -> list[dict[str, Any]]:
    demos = []
    for profile_path in sorted(demo_dir.glob("*/profile.json")):
        folder = profile_path.parent
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        demos.append({"name": folder.name, **profile})
    return demos


def _demo_path(demo_dir: Path, demo: str, kind: str | None, name: str) -> Path:
    if not _SAFE_NAME.fullmatch(demo) or not _SAFE_NAME.fullmatch(name):
        raise HTTPException(status_code=404)
    path = demo_dir / demo / kind / name if kind else demo_dir / demo / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return path
