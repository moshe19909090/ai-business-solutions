"""Environment-based settings. Secrets are read from the process environment or a local `.env`.

`.env` is git-ignored. The API key is never logged, echoed, or put in a report.
"""

import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_ENV_FILE: Final = Path(".env")
DEFAULT_MAX_CONCURRENCY: Final = 4
DEFAULT_TIMEOUT_SECONDS: Final = 90.0


class ExtractorKind(StrEnum):
    FAKE = "fake"
    OPENAI = "openai"


class SettingsError(ValueError):
    """The environment is missing something the chosen extractor needs."""


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    extractor: ExtractorKind = ExtractorKind.FAKE
    openai_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_model: str | None = None
    openai_reasoning_effort: str | None = Field(
        default=None, description="Only for reasoning models, e.g. 'low' or 'minimal'."
    )
    max_concurrency: int = Field(default=DEFAULT_MAX_CONCURRENCY, ge=1, le=16)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0, le=600)

    @model_validator(mode="after")
    def _openai_needs_key_and_model(self) -> "Settings":
        if self.extractor is ExtractorKind.OPENAI:
            missing = []
            if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
                missing.append("OPENAI_API_KEY")
            if not self.openai_model:
                missing.append("OPENAI_MODEL")
            if missing:
                raise ValueError(f"EXTRACTOR=openai requires {', '.join(missing)}")
        return self

    @property
    def extractor_label(self) -> str:
        """Human-readable name of what reads the documents, shown in the UI."""
        if self.extractor is ExtractorKind.OPENAI:
            return f"OpenAI {self.openai_model}"
        return "offline recorded extraction (no live AI)"


def parse_env_file(text: str) -> dict[str, str]:
    """Parse simple ``KEY=value`` lines. Comments and blank lines are skipped; quotes stripped."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip().removeprefix("export ").strip()] = value
    return values


def load_settings(
    environ: Mapping[str, str] | None = None, *, env_file: Path | None = DEFAULT_ENV_FILE
) -> Settings:
    """Build settings from `environ` (default: the process environment) over a local `.env`.

    Real environment variables win over the file. Raises `SettingsError` for bad values.
    """
    merged: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        merged.update(parse_env_file(env_file.read_text(encoding="utf-8")))
    merged.update(os.environ if environ is None else environ)

    def get(name: str) -> str | None:
        value = merged.get(name, "").strip()
        return value or None

    raw: dict[str, object] = {}
    if (kind := get("EXTRACTOR")) is not None:
        raw["extractor"] = kind.lower()
    if (key := get("OPENAI_API_KEY")) is not None:
        raw["openai_api_key"] = key
    if (model := get("OPENAI_MODEL")) is not None:
        raw["openai_model"] = model
    if (value := get("OPENAI_REASONING_EFFORT")) is not None:
        raw["openai_reasoning_effort"] = value
    if (value := get("EXTRACTION_CONCURRENCY")) is not None:
        raw["max_concurrency"] = value
    if (value := get("EXTRACTION_TIMEOUT_SECONDS")) is not None:
        raw["timeout_seconds"] = value
    try:
        return Settings.model_validate(raw)
    except ValueError as error:
        raise SettingsError(_describe(error)) from None


def _describe(error: ValueError) -> str:
    """A message that never contains an input value (the API key could be one)."""
    errors = getattr(error, "errors", None)
    if errors is None:
        return str(error)
    parts = []
    for item in errors(include_input=False, include_url=False):
        where = ".".join(str(p) for p in item["loc"])
        parts.append(f"{where}: {item['msg']}".strip(": "))
    return "; ".join(parts)
