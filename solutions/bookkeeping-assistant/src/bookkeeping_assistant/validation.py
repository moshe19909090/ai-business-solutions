"""Phase 5: deterministic validation rules that turn pipeline results into findings.

Every rule is a pure function of a `RuleContext` and returns findings. Nothing here calls a
model or guesses: a finding is a fact about the inputs (an amount differs, a document is
missing) together with the evidence for it, so a reviewer can verify it.

Text rules:
- `Finding.params` carry locale-neutral tokens only (amounts, ISO dates, counts, currency). Vendor
  names, descriptions, filenames and quotes appear only in evidence.
- Titles, explanations and evidence labels are rendered from the message catalog in the
  context's locale. Changing the locale changes those strings and nothing else.

Money is never converted. A document in another currency is excluded by the matcher and reported
as an incomplete document.
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import StrEnum
from typing import Final

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.extraction.schema import (
    ExtractedField,
    ExtractionResult,
    ExtractionStatus,
)
from bookkeeping_assistant.ingestion import DuplicateUpload
from bookkeeping_assistant.matching import DocumentExclusion, MatchingOutcome
from bookkeeping_assistant.messages import (
    Locale,
    finding_explanation_key,
    finding_title_key,
    render,
)
from bookkeeping_assistant.models import (
    BankTransaction,
    Direction,
    DocumentType,
    Evidence,
    EvidenceField,
    Finding,
    FindingHint,
    FindingMessage,
    FindingType,
    MatchAssumption,
    MatchCandidate,
    MatchResult,
    MatchStatus,
    NextAction,
    NormalizationIssue,
    NormalizedDocument,
    Provenance,
    RuleRef,
    Severity,
    SourceDocument,
)
from bookkeeping_assistant.money import CENT, MONEY_CONTEXT
from bookkeeping_assistant.normalization import clean_text

RULE_VERSION: Final = "1"

MAX_MISSING_DOCUMENT_CANDIDATES: Final = 3
"""Retained candidates shown as evidence on a missing-document finding."""
MAX_UNMATCHED_DOCUMENT_CANDIDATES: Final = 3

_SEVERITY_ORDER: Final = {
    Severity.HIGH: 0,
    Severity.MEDIUM: 1,
    Severity.LOW: 2,
    Severity.INFO: 3,
}
_TYPE_ORDER: Final = {finding_type: index for index, finding_type in enumerate(FindingType)}
_HINT_ORDER: Final = {hint: index for index, hint in enumerate(FindingHint)}
_PROVENANCE_ORDER: Final = {
    Provenance.BANK_EXPORT: 0,
    Provenance.UPLOAD: 1,
    Provenance.AI_EXTRACTION: 2,
    Provenance.COMPUTED: 3,
}


# ----------------------------------------------------------------------------- context


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Everything the rules read. Build it with `RuleContext.build`, which checks the IDs."""

    transactions: tuple[BankTransaction, ...]
    sources: tuple[SourceDocument, ...]
    extractions: tuple[ExtractionResult, ...]
    documents: tuple[NormalizedDocument, ...]
    matching: MatchingOutcome
    duplicate_uploads: tuple[DuplicateUpload, ...]
    config: ReviewConfig
    locale: Locale = Locale.EN

    def __post_init__(self) -> None:
        """Put every collection in canonical order, then check the IDs.

        Runs for every construction path, so a directly built context is checked and sorted
        too, and order-dependent rules (probable-duplicate clustering) never see input order.
        """
        object.__setattr__(
            self,
            "transactions",
            tuple(sorted(self.transactions, key=lambda t: (t.row_number, t.id))),
        )
        object.__setattr__(self, "sources", tuple(sorted(self.sources, key=lambda s: s.id)))
        object.__setattr__(
            self, "extractions", tuple(sorted(self.extractions, key=lambda e: e.document_id))
        )
        object.__setattr__(
            self, "documents", tuple(sorted(self.documents, key=lambda d: d.document_id))
        )
        object.__setattr__(
            self,
            "duplicate_uploads",
            tuple(sorted(self.duplicate_uploads, key=lambda d: (d.upload_index, d.document_id))),
        )
        self._check()

    @classmethod
    def build(
        cls,
        *,
        transactions: Iterable[BankTransaction],
        sources: Iterable[SourceDocument],
        extractions: Iterable[ExtractionResult],
        documents: Iterable[NormalizedDocument],
        matching: MatchingOutcome,
        duplicate_uploads: Iterable[DuplicateUpload],
        config: ReviewConfig,
        locale: Locale = Locale.EN,
    ) -> "RuleContext":
        """Create a context in a canonical order.

        Raises:
            ValueError: IDs are duplicated, or the ID sets disagree. Every source document needs
                exactly one extraction and one normalized document and the reverse; every outflow
                needs exactly one match result and other transactions none; matching must not
                reference unknown documents; a duplicate upload must reference a known source.
        """
        return cls(
            transactions=tuple(transactions),
            sources=tuple(sources),
            extractions=tuple(extractions),
            documents=tuple(documents),
            matching=matching,
            duplicate_uploads=tuple(duplicate_uploads),
            config=config,
            locale=locale,
        )

    def _check(self) -> None:
        transaction_ids = _unique([t.id for t in self.transactions], "transaction")
        source_ids = _unique([s.id for s in self.sources], "source document")
        extraction_ids = _unique([e.document_id for e in self.extractions], "extraction")
        document_ids = _unique([d.document_id for d in self.documents], "normalized document")
        if extraction_ids != document_ids:
            raise ValueError("extractions and normalized documents must cover the same documents")
        if document_ids != source_ids:
            raise ValueError(
                "every source document needs an extraction and a normalized document, and"
                " every extraction and document must reference a source document"
            )
        result_ids = _unique([r.transaction_id for r in self.matching.results], "match result")
        if not result_ids <= transaction_ids:
            raise ValueError("a match result references an unknown transaction")
        outflow_ids = {t.id for t in self.transactions if t.direction is Direction.OUTFLOW}
        if result_ids != outflow_ids:
            raise ValueError("there must be exactly one match result for every outflow")
        referenced = {c.document_id for r in self.matching.results for c in r.candidates}
        referenced |= {e.document_id for e in self.matching.excluded_documents}
        if not referenced <= document_ids:
            raise ValueError("matching references a document that was not normalized")
        if not {d.document_id for d in self.duplicate_uploads} <= source_ids:
            raise ValueError("a duplicate upload references an unknown source document")


def _unique(ids: Sequence[str], kind: str) -> set[str]:
    unique = set(ids)
    if len(unique) != len(ids):
        raise ValueError(f"duplicate {kind} id")
    return unique


# ----------------------------------------------------------------------------- issue tables


class IssueHandling(StrEnum):
    REASON = "reason"
    """Listed as a reason on the document's INCOMPLETE_DOCUMENT finding."""
    HINT_ONLY = "hint_only"
    """Never a finding of its own: shown as a hint on findings that use the document's date."""
    IGNORED = "ignored"
    """Deprecated; ignored."""


@dataclass(frozen=True, slots=True)
class IssueRule:
    handling: IssueHandling
    field: EvidenceField | None = None
    """The AI-read field to show as evidence, when the issue is about one."""


_REASON = IssueHandling.REASON

ISSUE_HANDLING: Final[Mapping[NormalizationIssue, IssueRule]] = {
    NormalizationIssue.EXTRACTION_FAILED: IssueRule(_REASON),
    NormalizationIssue.DOCUMENT_UNREADABLE: IssueRule(_REASON, EvidenceField.DOCUMENT_TYPE),
    NormalizationIssue.DOCUMENT_TYPE_MISSING: IssueRule(_REASON, EvidenceField.DOCUMENT_TYPE),
    NormalizationIssue.DOCUMENT_TYPE_UNRECOGNIZED: IssueRule(_REASON, EvidenceField.DOCUMENT_TYPE),
    NormalizationIssue.VENDOR_MISSING: IssueRule(_REASON, EvidenceField.DOCUMENT_VENDOR),
    NormalizationIssue.VENDOR_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_VENDOR),
    NormalizationIssue.DATE_MISSING: IssueRule(_REASON, EvidenceField.DOCUMENT_DATE),
    NormalizationIssue.DATE_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_DATE),
    NormalizationIssue.DATE_AMBIGUOUS: IssueRule(
        IssueHandling.HINT_ONLY, EvidenceField.DOCUMENT_DATE
    ),
    NormalizationIssue.TOTAL_MISSING: IssueRule(_REASON, EvidenceField.DOCUMENT_TOTAL),
    NormalizationIssue.TOTAL_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_TOTAL),
    NormalizationIssue.TOTAL_NOT_POSITIVE: IssueRule(_REASON, EvidenceField.DOCUMENT_TOTAL),
    NormalizationIssue.SUBTOTAL_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_SUBTOTAL),
    NormalizationIssue.TAX_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_TAX),
    NormalizationIssue.TIP_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_TIP),
    NormalizationIssue.CURRENCY_MISSING: IssueRule(_REASON, EvidenceField.DOCUMENT_CURRENCY),
    NormalizationIssue.CURRENCY_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_CURRENCY),
    NormalizationIssue.CURRENCY_AMBIGUOUS: IssueRule(_REASON, EvidenceField.DOCUMENT_CURRENCY),
    NormalizationIssue.CURRENCY_UNSUPPORTED: IssueRule(IssueHandling.IGNORED),
    NormalizationIssue.DOCUMENT_NUMBER_INVALID: IssueRule(_REASON, EvidenceField.DOCUMENT_NUMBER),
}
"""How every `NormalizationIssue` is handled. A test requires an entry for each member."""

EXCLUSION_FIELDS: Final[Mapping[DocumentExclusion, EvidenceField]] = {
    DocumentExclusion.UNREADABLE: EvidenceField.DOCUMENT_TYPE,
    DocumentExclusion.TOTAL_UNAVAILABLE: EvidenceField.DOCUMENT_TOTAL,
    DocumentExclusion.TOTAL_NOT_POSITIVE: EvidenceField.DOCUMENT_TOTAL,
    DocumentExclusion.DATE_UNAVAILABLE: EvidenceField.DOCUMENT_DATE,
    DocumentExclusion.CURRENCY_MISMATCH: EvidenceField.DOCUMENT_CURRENCY,
}
"""The AI-read field behind each matcher exclusion. A test requires an entry for each member."""

_EXCLUSION_EXTRA_FIELDS: Final[Mapping[DocumentExclusion, tuple[EvidenceField, ...]]] = {
    DocumentExclusion.CURRENCY_MISMATCH: (EvidenceField.DOCUMENT_TOTAL,),
}
"""Further AI-read fields to quote for an exclusion. A currency mismatch quotes the total as
extracted, in the document's own currency, so the reviewer sees what was not compared."""

_EXCLUSION_EXPLAINED_BY: Final[Mapping[DocumentExclusion, frozenset[NormalizationIssue]]] = {
    DocumentExclusion.UNREADABLE: frozenset(
        {NormalizationIssue.EXTRACTION_FAILED, NormalizationIssue.DOCUMENT_UNREADABLE}
    ),
    DocumentExclusion.TOTAL_UNAVAILABLE: frozenset(
        {NormalizationIssue.TOTAL_MISSING, NormalizationIssue.TOTAL_INVALID}
    ),
    DocumentExclusion.DATE_UNAVAILABLE: frozenset(
        {NormalizationIssue.DATE_MISSING, NormalizationIssue.DATE_INVALID}
    ),
    DocumentExclusion.TOTAL_NOT_POSITIVE: frozenset({NormalizationIssue.TOTAL_NOT_POSITIVE}),
    DocumentExclusion.CURRENCY_MISMATCH: frozenset(),
}
"""Issues that already explain an exclusion, so the exclusion is not a separate cause."""

# EvidenceField -> (attribute of DocumentExtraction, source_ref name, kind)
_AI_FIELDS: Final[Mapping[EvidenceField, tuple[str, str, str]]] = {
    EvidenceField.DOCUMENT_TYPE: ("document_type", "type", "text"),
    EvidenceField.DOCUMENT_VENDOR: ("vendor_name", "vendor", "text"),
    EvidenceField.DOCUMENT_DATE: ("document_date", "date", "date"),
    EvidenceField.DOCUMENT_TOTAL: ("total", "total", "money"),
    EvidenceField.DOCUMENT_SUBTOTAL: ("subtotal", "subtotal", "money"),
    EvidenceField.DOCUMENT_TAX: ("tax", "tax", "money"),
    EvidenceField.DOCUMENT_TIP: ("tip", "tip", "money"),
    EvidenceField.DOCUMENT_CURRENCY: ("currency", "currency", "text"),
    EvidenceField.DOCUMENT_NUMBER: ("document_number", "number", "text"),
}
_CORE_FIELDS: Final = (
    EvidenceField.DOCUMENT_VENDOR,
    EvidenceField.DOCUMENT_DATE,
    EvidenceField.DOCUMENT_TOTAL,
)
_NORMALIZED_ATTRIBUTE: Final = {
    EvidenceField.DOCUMENT_DATE: "document_date",
    EvidenceField.DOCUMENT_TOTAL: "total",
    EvidenceField.DOCUMENT_SUBTOTAL: "subtotal",
    EvidenceField.DOCUMENT_TAX: "tax",
    EvidenceField.DOCUMENT_TIP: "tip",
}


# ----------------------------------------------------------------------------- helpers


def _money(value: Decimal) -> str:
    """A plain decimal string with two places, independent of the caller's Decimal context."""
    with localcontext(MONEY_CONTEXT):
        return str(value.quantize(CENT))


def _abs_money(value: Decimal) -> str:
    return _money(value.copy_abs())


def _scaled(ratio: Decimal, amount: Decimal) -> Decimal:
    with localcontext(MONEY_CONTEXT):
        return ratio * amount


def _share(part: Decimal, whole: Decimal) -> str:
    with localcontext(MONEY_CONTEXT):
        return str((part / whole).quantize(Decimal("0.0001")))


def _outflow_total(transaction: BankTransaction, delta: Decimal) -> Decimal:
    with localcontext(MONEY_CONTEXT):
        return transaction.amount.copy_abs() - delta


def _display(text: str) -> str:
    return clean_text(text) or text


def finding_id(rule_id: str, transaction_ids: Iterable[str], document_ids: Iterable[str]) -> str:
    payload = json.dumps(
        [rule_id, sorted(transaction_ids), sorted(document_ids)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return "F-" + hashlib.sha256(payload.encode()).hexdigest()[:16]


def _hints(assumptions: Iterable[MatchAssumption]) -> set[FindingHint]:
    return {FindingHint(assumption.value) for assumption in assumptions}


def _tied_documents(result: MatchResult) -> tuple[str, ...]:
    if result.tied_document_ids:
        return result.tied_document_ids
    # Fallback until the matcher fills tied_document_ids (removed at integration)
    return tuple(sorted(c.document_id for c in result.candidates))


class _View:
    """Lookups and builders shared by the rules, created once per rule call."""

    def __init__(self, ctx: RuleContext) -> None:
        self.ctx = ctx
        self.currency = ctx.config.account.currency
        self.transactions = {t.id: t for t in ctx.transactions}
        self.sources = {s.id: s for s in ctx.sources}
        self.extractions = {e.document_id: e for e in ctx.extractions}
        self.documents = {d.document_id: d for d in ctx.documents}
        self.results = {r.transaction_id: r for r in ctx.matching.results}
        self.excluded = {e.document_id: e.reasons for e in ctx.matching.excluded_documents}

    # --- evidence

    def evidence(
        self,
        provenance: Provenance,
        field: EvidenceField,
        value: str,
        source_ref: str,
        *,
        raw_value: str | None = None,
        code: str | None = None,
        currency: str | None = None,
        quote: str | None = None,
        page: int | None = None,
        model: str | None = None,
    ) -> Evidence:
        return Evidence(
            provenance=provenance,
            field=field,
            label=render(f"evidence.{field.value}", locale=self.ctx.locale),
            value=value,
            raw_value=None if raw_value == value else raw_value,
            code=code,
            currency=currency,
            source_ref=source_ref,
            quote=quote,
            page=page,
            model=model,
        )

    def computed(
        self,
        field: EvidenceField,
        value: str,
        source_ref: str,
        *,
        code: str | None = None,
        currency: str | None = None,
    ) -> Evidence:
        return self.evidence(
            Provenance.COMPUTED, field, value, source_ref, code=code, currency=currency
        )

    def bank(self, transaction: BankTransaction) -> list[Evidence]:
        row = f"csv:row:{transaction.row_number}"
        cells = {key.strip().lower(): cell for key, cell in transaction.raw.items()}

        def make(
            field: EvidenceField, column: str, value: str, currency: str | None = None
        ) -> Evidence:
            return self.evidence(
                Provenance.BANK_EXPORT,
                field,
                value,
                f"{row}:col:{column}",
                raw_value=cells.get(column),
                currency=currency,
            )

        return [
            make(EvidenceField.TRANSACTION_DATE, "date", transaction.posted_date.isoformat()),
            make(
                EvidenceField.TRANSACTION_DESCRIPTION,
                "description",
                _display(transaction.description),
            ),
            make(
                EvidenceField.TRANSACTION_AMOUNT,
                "amount",
                _money(transaction.amount),
                self.currency,
            ),
        ]

    def upload(self, document_id: str) -> list[Evidence]:
        source = self.sources[document_id]
        ref = f"doc:{document_id}:file"
        return [
            self.evidence(
                Provenance.UPLOAD,
                EvidenceField.UPLOAD_FILENAME,
                _display(source.filename),
                ref,
                raw_value=source.filename,
            ),
            self.evidence(Provenance.UPLOAD, EvidenceField.UPLOAD_SHA256, source.sha256, ref),
        ]

    def ai(self, document_id: str, field: EvidenceField) -> Evidence | None:
        """What the model read for one field, or None if it read nothing."""
        result = self.extractions.get(document_id)
        if result is None or result.status is not ExtractionStatus.OK or result.extraction is None:
            return None
        attribute, ref, kind = _AI_FIELDS[field]
        extracted: ExtractedField | None = getattr(result.extraction, attribute)
        if extracted is None or extracted.value is None:
            return None
        cleaned = clean_text(extracted.value)
        if cleaned is None:
            return None
        value, currency = cleaned, None
        document = self.documents[document_id]
        normalized = getattr(document, _NORMALIZED_ATTRIBUTE[field]) if kind != "text" else None
        if field is EvidenceField.DOCUMENT_CURRENCY and document.currency is not None:
            value = document.currency  # the ISO code normalization resolved; raw text below
        if normalized is not None:
            if kind == "money":
                value, currency = _money(normalized), document.currency
            else:
                value = normalized.isoformat()
        return self.evidence(
            Provenance.AI_EXTRACTION,
            field,
            value,
            f"doc:{document_id}:{ref}",
            raw_value=extracted.value,
            currency=currency,
            quote=extracted.source_text,
            page=extracted.page,
            model=result.model,
        )

    def ai_fields(self, document_id: str, fields: Iterable[EvidenceField]) -> list[Evidence]:
        found = (self.ai(document_id, field) for field in dict.fromkeys(fields))
        return [item for item in found if item is not None]

    def core_ai(self, document_id: str) -> list[Evidence]:
        return self.ai_fields(document_id, _CORE_FIELDS)

    def candidate(self, candidate: MatchCandidate) -> list[Evidence]:
        """Computed evidence for one scored pair."""
        ref = f"match:{candidate.transaction_id}:{candidate.document_id}"
        breakdown = candidate.breakdown
        return [
            self.computed(EvidenceField.MATCH_SCORE, f"{breakdown.total:.4f}", ref),
            self.computed(
                EvidenceField.VENDOR_SIMILARITY, f"{breakdown.vendor_similarity:.4f}", ref
            ),
            self.computed(
                EvidenceField.AMOUNT_DIFFERENCE,
                _money(breakdown.amount_delta),
                ref,
                currency=self.currency,
            ),
            self.computed(EvidenceField.DATE_DIFFERENCE_DAYS, str(breakdown.date_delta_days), ref),
        ]

    # --- findings

    def finding(
        self,
        *,
        rule_id: str,
        message: FindingMessage,
        params: Mapping[str, str],
        severity: Severity,
        next_action: NextAction,
        transaction_ids: Iterable[str],
        document_ids: Iterable[str],
        evidence: Sequence[Evidence],
        parameters: Mapping[str, str] | None = None,
        hints: Iterable[FindingHint] = (),
    ) -> Finding:
        rows = {t.id: t.row_number for t in self.ctx.transactions}
        transactions = tuple(sorted(set(transaction_ids), key=lambda t: (rows[t], t)))
        documents = tuple(sorted(set(document_ids)))
        hints = set(hints)
        if any(
            NormalizationIssue.DATE_AMBIGUOUS in self.documents[d].issues
            for d in documents
            if d in self.documents
        ):
            hints.add(FindingHint.DATE_AMBIGUOUS)
        locale = self.ctx.locale
        return Finding(
            id=finding_id(rule_id, transactions, documents),
            type=message.finding_type,
            severity=severity,
            message=message,
            params=dict(params),
            title=render(finding_title_key(message), params, locale=locale),
            explanation=render(finding_explanation_key(message), params, locale=locale),
            hints=tuple(sorted(set(hints), key=_HINT_ORDER.__getitem__)),
            next_action=next_action,
            transaction_ids=transactions,
            document_ids=documents,
            evidence=tuple(sorted(evidence, key=lambda e: _PROVENANCE_ORDER[e.provenance])),
            rule=RuleRef(
                rule_id=rule_id,
                rule_version=RULE_VERSION,
                parameters={**(parameters or {}), "account_currency": self.currency},
            ),
        )

    def config_parameters(self, *names: str) -> dict[str, str]:
        return {name: str(getattr(self.ctx.config, name)) for name in names}


# ----------------------------------------------------------------------------- rules


def missing_document(ctx: RuleContext) -> tuple[Finding, ...]:
    """An outflow at or above the threshold with no matched or contested document."""
    view = _View(ctx)
    threshold = ctx.config.missing_document_threshold
    findings = []
    for result in ctx.matching.results:
        transaction = view.transactions[result.transaction_id]
        if result.status is not MatchStatus.UNMATCHED or transaction.amount.copy_abs() < threshold:
            continue
        evidence = view.bank(transaction)
        evidence.append(
            view.computed(
                EvidenceField.THRESHOLD,
                _money(threshold),
                "computed:missing_document_threshold",
                currency=view.currency,
            )
        )
        for candidate in result.candidates[:MAX_MISSING_DOCUMENT_CANDIDATES]:
            ref = f"match:{candidate.transaction_id}:{candidate.document_id}"
            evidence.append(
                view.computed(EvidenceField.CANDIDATE_DOCUMENT, candidate.document_id, ref)
            )
            evidence.extend(view.candidate(candidate))
        findings.append(
            view.finding(
                rule_id="missing_document",
                message=FindingMessage.MISSING_DOCUMENT,
                params={
                    "amount": _abs_money(transaction.amount),
                    "currency": view.currency,
                    "date": transaction.posted_date.isoformat(),
                    "threshold": _money(threshold),
                },
                severity=Severity.MEDIUM,
                next_action=NextAction.REQUEST_DOCUMENT,
                transaction_ids=(transaction.id,),
                document_ids=(),
                evidence=evidence,
                parameters=view.config_parameters("missing_document_threshold"),
            )
        )
    return tuple(findings)


def amount_mismatch(ctx: RuleContext) -> tuple[Finding, ...]:
    """A matched pair whose outflow and document total differ."""
    view = _View(ctx)
    config = ctx.config
    findings = []
    for result in ctx.matching.results:
        if result.status is not MatchStatus.MATCHED:
            continue
        candidate = next(c for c in result.candidates if c.document_id == result.document_id)
        delta = candidate.breakdown.amount_delta
        if delta == 0:
            continue
        transaction = view.transactions[result.transaction_id]
        document = view.documents[candidate.document_id]
        total = document.total if document.total is not None else _outflow_total(transaction, delta)
        size = delta.copy_abs()
        high = size > config.high_severity_delta or size > _scaled(
            config.high_severity_ratio, total
        )
        hints = _hints(candidate.assumptions)
        if delta < 0:
            hints.add(FindingHint.LOWER_BANK_AMOUNT)
        elif delta <= _scaled(config.tip_hint_ratio, total):
            hints.add(FindingHint.TIP_POSSIBLE)
        ref = f"match:{transaction.id}:{document.document_id}"
        evidence = [
            *view.bank(transaction),
            *view.upload(document.document_id),
            *view.core_ai(document.document_id),
            view.computed(
                EvidenceField.AMOUNT_DIFFERENCE, _money(delta), ref, currency=view.currency
            ),
            view.computed(EvidenceField.AMOUNT_DIFFERENCE_RATIO, _share(delta, total), ref),
            view.computed(
                EvidenceField.THRESHOLD,
                _money(config.high_severity_delta),
                "computed:high_severity_delta",
                currency=view.currency,
            ),
        ]
        findings.append(
            view.finding(
                rule_id="amount_mismatch",
                message=FindingMessage.AMOUNT_MISMATCH,
                params={
                    "bank_amount": _abs_money(transaction.amount),
                    "document_total": _money(total),
                    "difference": _money(delta),
                    "currency": view.currency,
                },
                severity=Severity.HIGH if high else Severity.MEDIUM,
                next_action=NextAction.CONFIRM_AMOUNT_DIFFERENCE,
                transaction_ids=(transaction.id,),
                document_ids=(document.document_id,),
                evidence=evidence,
                parameters=view.config_parameters(
                    "high_severity_delta", "high_severity_ratio", "tip_hint_ratio"
                ),
                hints=hints,
            )
        )
    return tuple(findings)


def duplicate_document_exact(ctx: RuleContext) -> tuple[Finding, ...]:
    """The same file uploaded more than once (identical bytes)."""
    view = _View(ctx)
    grouped: dict[str, list[DuplicateUpload]] = defaultdict(list)
    for upload in ctx.duplicate_uploads:
        grouped[upload.document_id].append(upload)
    findings = []
    for document_id in sorted(grouped):
        copies = sorted(grouped[document_id], key=lambda u: (u.upload_index, u.filename))
        evidence = view.upload(document_id)
        for copy in copies:
            ref = f"upload:{copy.upload_index}"
            evidence.append(
                view.evidence(
                    Provenance.UPLOAD, EvidenceField.UPLOAD_INDEX, str(copy.upload_index), ref
                )
            )
            evidence.append(
                view.evidence(
                    Provenance.UPLOAD,
                    EvidenceField.UPLOAD_FILENAME,
                    _display(copy.filename),
                    ref,
                    raw_value=copy.filename,
                )
            )
        findings.append(
            view.finding(
                rule_id="duplicate_document.exact",
                message=FindingMessage.DUPLICATE_DOCUMENT_EXACT,
                params={"copies": str(len(copies) + 1)},
                severity=Severity.HIGH,
                next_action=NextAction.CONFIRM_DUPLICATE,
                transaction_ids=(),
                document_ids=(document_id,),
                evidence=evidence,
            )
        )
    return tuple(findings)


def _number_key(document: NormalizedDocument) -> str:
    if document.document_number is None:
        return ""
    return "".join(char for char in document.document_number.casefold() if char.isalnum())


def _conflict(first: NormalizedDocument, second: NormalizedDocument) -> bool:
    if first.currency and second.currency and first.currency != second.currency:
        return True
    first_number, second_number = _number_key(first), _number_key(second)
    return bool(first_number and second_number and first_number != second_number)


def duplicate_document_probable(ctx: RuleContext) -> tuple[Finding, ...]:
    """Different files that share vendor, date and total and do not visibly conflict."""
    view = _View(ctx)
    groups: dict[tuple[str, Decimal, str], list[NormalizedDocument]] = defaultdict(list)
    for document in ctx.documents:  # sorted by ID
        if document.document_type is DocumentType.UNREADABLE:
            continue
        if (
            not document.vendor_normalized
            or document.total is None
            or document.document_date is None
        ):
            continue
        key = (document.vendor_normalized, document.total, document.document_date.isoformat())
        groups[key].append(document)
    findings = []
    for key in sorted(groups):
        clusters: list[list[NormalizedDocument]] = []
        for document in groups[key]:
            for cluster in clusters:
                if not any(_conflict(document, member) for member in cluster):
                    cluster.append(document)
                    break
            else:
                clusters.append([document])
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            ids = [d.document_id for d in cluster]
            currencies = sorted({d.currency for d in cluster if d.currency})
            ref = "computed:duplicate_key"
            evidence: list[Evidence] = [
                view.computed(EvidenceField.VENDOR_MATCH_KEY, key[0], ref),
                view.computed(
                    EvidenceField.NORMALIZED_VALUE,
                    _money(key[1]),
                    ref,
                    currency=currencies[0] if len(currencies) == 1 else None,
                ),
                view.computed(EvidenceField.NORMALIZED_VALUE, key[2], ref),
            ]
            for document_id in ids:
                evidence.extend(view.upload(document_id))
                evidence.extend(
                    view.ai_fields(
                        document_id,
                        (
                            *_CORE_FIELDS,
                            EvidenceField.DOCUMENT_NUMBER,
                            EvidenceField.DOCUMENT_CURRENCY,
                        ),
                    )
                )
            findings.append(
                view.finding(
                    rule_id="duplicate_document.probable",
                    message=FindingMessage.DUPLICATE_DOCUMENT_PROBABLE,
                    params={"count": str(len(ids))},
                    severity=Severity.MEDIUM,
                    next_action=NextAction.CONFIRM_DUPLICATE,
                    transaction_ids=(),
                    document_ids=ids,
                    evidence=evidence,
                )
            )
    return tuple(findings)


def ambiguous_match(ctx: RuleContext) -> tuple[Finding, ...]:
    """A transaction with near-tied documents, none chosen automatically.

    `count` is the number of near-equal alternatives: the tied documents plus the distinct
    other transactions competing for them (`competing_candidates`). Each competing candidate is
    shown as a transaction ID and a score, with `source_ref` `match:<other_txn>:<doc>`.
    """
    view = _View(ctx)
    findings = []
    for result in ctx.matching.results:
        if result.status is not MatchStatus.AMBIGUOUS:
            continue
        transaction = view.transactions[result.transaction_id]
        tied = _tied_documents(result)
        by_document = {c.document_id: c for c in result.candidates}
        evidence = view.bank(transaction)
        hints: set[FindingHint] = set()
        for document_id in tied:
            candidate = by_document[document_id]
            hints |= _hints(candidate.assumptions)
            evidence.extend(view.upload(document_id))
            evidence.extend(view.core_ai(document_id))
            evidence.extend(view.candidate(candidate))
        competitors = sorted({c.transaction_id for c in result.competing_candidates})
        for competitor in sorted(
            result.competing_candidates, key=lambda c: (c.transaction_id, c.document_id)
        ):
            ref = f"match:{competitor.transaction_id}:{competitor.document_id}"
            evidence.append(
                view.computed(EvidenceField.TRANSACTION_ID, competitor.transaction_id, ref)
            )
            evidence.append(
                view.computed(EvidenceField.MATCH_SCORE, f"{competitor.breakdown.total:.4f}", ref)
            )
        findings.append(
            view.finding(
                rule_id="ambiguous_match",
                message=FindingMessage.AMBIGUOUS_MATCH,
                params={"count": str(len(tied) + len(competitors))},
                severity=Severity.MEDIUM,
                next_action=NextAction.CHOOSE_MATCHING_DOCUMENT,
                transaction_ids=(transaction.id,),
                document_ids=tied,
                evidence=evidence,
                parameters=view.config_parameters("ambiguity_margin"),
                hints=hints,
            )
        )
    return tuple(findings)


def arithmetic_difference(document: NormalizedDocument) -> Decimal | None:
    """Subtotal + tax + tip - total, or None if the check does not apply."""
    broken = {
        NormalizationIssue.SUBTOTAL_INVALID,
        NormalizationIssue.TAX_INVALID,
        NormalizationIssue.TIP_INVALID,
        NormalizationIssue.TOTAL_INVALID,
    }
    if document.subtotal is None or document.total is None or broken & set(document.issues):
        return None
    with localcontext(MONEY_CONTEXT):
        return (
            document.subtotal
            + (document.tax or Decimal(0))
            + (document.tip or Decimal(0))
            - document.total
        )


def incomplete_document(ctx: RuleContext) -> tuple[Finding, ...]:
    """One finding per document, listing every reason it needs checking."""
    view = _View(ctx)
    tolerance = ctx.config.arithmetic_tolerance
    findings = []
    for document in ctx.documents:
        document_id = document.document_id
        issues = [i for i in document.issues if ISSUE_HANDLING[i].handling is IssueHandling.REASON]
        exclusions = view.excluded.get(document_id, ())
        difference = arithmetic_difference(document)
        arithmetic_off = difference is not None and difference.copy_abs() > tolerance
        explained = {
            exclusion
            for exclusion in exclusions
            if _EXCLUSION_EXPLAINED_BY[exclusion] & set(issues)
        }
        # Count distinct causes: an exclusion an issue already explains is a consequence.
        count = len(issues) + len(exclusions) - len(explained) + int(arithmetic_off)
        if count == 0:
            continue
        evidence = view.upload(document_id)
        fields: list[EvidenceField] = []
        for issue in issues:
            rule = ISSUE_HANDLING[issue]
            ref = f"doc:{document_id}:{_AI_FIELDS[rule.field][1] if rule.field else 'file'}"
            evidence.append(
                view.computed(
                    EvidenceField.NORMALIZATION_ISSUE,
                    render(f"issue.{issue.value}", locale=ctx.locale),
                    ref,
                    code=issue.value,
                )
            )
            if rule.field is not None:
                fields.append(rule.field)
        for exclusion in exclusions:
            field = EXCLUSION_FIELDS[exclusion]
            evidence.append(
                view.computed(
                    EvidenceField.EXCLUSION_REASON,
                    render(f"exclusion.{exclusion.value}", locale=ctx.locale),
                    f"doc:{document_id}:{_AI_FIELDS[field][1]}",
                    code=exclusion.value,
                )
            )
            fields.append(field)
            fields.extend(_EXCLUSION_EXTRA_FIELDS.get(exclusion, ()))
        if arithmetic_off and difference is not None:
            evidence.append(
                view.computed(
                    EvidenceField.ARITHMETIC_DIFFERENCE,
                    _money(difference),
                    f"computed:arithmetic:{document_id}",
                    currency=document.currency,
                )
            )
            fields.extend(
                (
                    EvidenceField.DOCUMENT_SUBTOTAL,
                    EvidenceField.DOCUMENT_TAX,
                    EvidenceField.DOCUMENT_TIP,
                    EvidenceField.DOCUMENT_TOTAL,
                )
            )
        evidence.extend(view.ai_fields(document_id, fields))
        extraction = view.extractions[document_id]
        unreadable = (
            extraction.status is ExtractionStatus.FAILED
            or NormalizationIssue.EXTRACTION_FAILED in document.issues
            or NormalizationIssue.DOCUMENT_UNREADABLE in document.issues
            or DocumentExclusion.UNREADABLE in exclusions
        )
        if unreadable:
            severity, action = Severity.HIGH, NextAction.UPLOAD_CLEARER_COPY
        else:
            severity = Severity.MEDIUM if exclusions else Severity.LOW
            action = NextAction.CHECK_DOCUMENT_FIELDS
        findings.append(
            view.finding(
                rule_id="incomplete_document",
                message=FindingMessage.INCOMPLETE_DOCUMENT,
                params={"count": str(count)},
                severity=severity,
                next_action=action,
                transaction_ids=(),
                document_ids=(document_id,),
                evidence=evidence,
                parameters=view.config_parameters("arithmetic_tolerance"),
            )
        )
    return tuple(findings)


def unmatched_document(ctx: RuleContext) -> tuple[Finding, ...]:
    """A usable document that no transaction took and no tie holds back."""
    view = _View(ctx)
    taken = {r.document_id for r in ctx.matching.results if r.document_id is not None}
    for result in ctx.matching.results:
        if result.status is MatchStatus.AMBIGUOUS:
            taken.update(_tied_documents(result))
    candidates: dict[str, list[MatchCandidate]] = defaultdict(list)
    for result in ctx.matching.results:
        for candidate in result.candidates:
            candidates[candidate.document_id].append(candidate)
    findings = []
    for document in ctx.documents:
        document_id = document.document_id
        if document_id in view.excluded or document_id in taken:
            continue
        evidence = [*view.upload(document_id), *view.core_ai(document_id)]
        seen = sorted(
            candidates.get(document_id, ()),
            key=lambda c: (-c.breakdown.total, c.transaction_id),
        )
        for candidate in seen[:MAX_UNMATCHED_DOCUMENT_CANDIDATES]:
            ref = f"match:{candidate.transaction_id}:{document_id}"
            evidence.append(
                view.computed(EvidenceField.TRANSACTION_ID, candidate.transaction_id, ref)
            )
            evidence.append(
                view.computed(EvidenceField.MATCH_SCORE, f"{candidate.breakdown.total:.4f}", ref)
            )
        findings.append(
            view.finding(
                rule_id="unmatched_document",
                message=FindingMessage.UNMATCHED_DOCUMENT,
                params={},
                severity=Severity.INFO,
                next_action=NextAction.CHECK_OTHER_ACCOUNT_OR_PERIOD,
                transaction_ids=(),
                document_ids=(document_id,),
                evidence=evidence,
            )
        )
    return tuple(findings)


RULES: Final[tuple[Callable[[RuleContext], tuple[Finding, ...]], ...]] = (
    missing_document,
    amount_mismatch,
    duplicate_document_exact,
    duplicate_document_probable,
    ambiguous_match,
    incomplete_document,
    unmatched_document,
)


def run_rules(ctx: RuleContext) -> tuple[Finding, ...]:
    """Run every rule and return the findings in report order.

    Raises:
        ValueError: two findings have the same ID.
    """
    rows = {t.id: t.row_number for t in ctx.transactions}
    found = [finding for rule in RULES for finding in rule(ctx)]
    if len({f.id for f in found}) != len(found):
        raise ValueError("finding ID collision")

    def order(finding: Finding) -> tuple[int, int, int, int, tuple[str, ...], str]:
        first_row = min((rows[t] for t in finding.transaction_ids), default=None)
        return (
            _SEVERITY_ORDER[finding.severity],
            _TYPE_ORDER[finding.type],
            0 if first_row is not None else 1,
            first_row or 0,
            finding.document_ids,
            finding.id,
        )

    return tuple(sorted(found, key=order))
