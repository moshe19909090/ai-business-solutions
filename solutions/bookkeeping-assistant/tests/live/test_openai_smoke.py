"""Optional smoke test against the real OpenAI API. Skipped unless explicitly enabled.

    RUN_LIVE_TESTS=1 OPENAI_API_KEY=... OPENAI_MODEL=... uv run pytest tests/live -m live

It sends the bundled synthetic demo documents (about 20 small requests) and checks that the
amounts and vendors printed on them come back, through the same strict validation as production.
"""

import asyncio
import os
from decimal import Decimal
from pathlib import Path

import pytest

from bookkeeping_assistant.extraction.openai_extractor import OpenAIExtractor
from bookkeeping_assistant.extraction.schema import ExtractionStatus
from bookkeeping_assistant.ingestion import UploadedFile, ingest_documents
from bookkeeping_assistant.normalization import normalize_extraction
from bookkeeping_assistant.profiles import DateOrder

DEMO = Path(__file__).resolve().parents[2] / "demo"
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (
            os.environ.get("RUN_LIVE_TESTS") == "1"
            and os.environ.get("OPENAI_API_KEY")
            and os.environ.get("OPENAI_MODEL")
        ),
        reason="set RUN_LIVE_TESTS=1, OPENAI_API_KEY and OPENAI_MODEL to call the real API",
    ),
]

EXPECTED = {  # file -> (vendor fragment, total); a PDF, a PNG and a JPEG are all covered
    "usd-en/documents/sample-coffee.pdf": ("Sample Coffee", Decimal("12.40")),
    "usd-en/documents/blue-heron-diner.png": ("Blue Heron", Decimal("48.30")),
    "usd-en/documents/euro-cafe.jpg": ("Euro Cafe", None),  # foreign currency: not a USD total
    "ils-he/documents/supermarket-receipt.pdf": ("סופר", Decimal("184.30")),
    "ils-he/documents/computers-invoice.pdf": ("חשמל", Decimal("1250.00")),
}


@pytest.mark.parametrize("relative", EXPECTED)
def test_real_model_reads_demo_documents(relative: str) -> None:
    path = DEMO / relative
    document = ingest_documents([UploadedFile(path.name, path.read_bytes())]).documents[0]
    extractor = OpenAIExtractor(
        api_key=os.environ["OPENAI_API_KEY"], model=os.environ["OPENAI_MODEL"]
    )
    result = asyncio.run(extractor.extract(document))
    assert result.status is ExtractionStatus.OK, result.error_code
    day_first = relative.startswith("ils-he")
    normalized = normalize_extraction(
        result, date_order=DateOrder.DMY if day_first else DateOrder.MDY
    )
    vendor, total = EXPECTED[relative]
    assert normalized.vendor is not None
    assert vendor.casefold() in normalized.vendor.casefold()
    if total is not None:
        assert normalized.total == total
