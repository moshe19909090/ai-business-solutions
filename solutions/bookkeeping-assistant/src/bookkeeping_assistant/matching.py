"""Stage 4: deterministic matching of bank transactions to normalized documents.

Only outflow transactions are matched, and only against documents with a positive total, a
date, and a currency that is the account currency (`ReviewConfig.account.currency`) or unknown.
Nothing is converted: a document in another currency is excluded (`CURRENCY_MISMATCH`). Every
decision is plain arithmetic on the inputs and the `ReviewConfig`, so the same inputs always
give the same outcome, whatever their order.

Scoring (weights from `ReviewConfig.weights`, recorded in each `ScoreBreakdown`):
- amount: `amount_exact` if the outflow equals the document total, `amount_close` if it is
  within `amount_close_ratio` of the total, else 0
- date: `date` x (1 - |days| / window side), where the side is the window before or after the
  posted date that the document date falls on. Documents outside the window are not candidates.
- vendor: `vendor` x `vendor_similarity` (see that function for the per-script rule)

A pair is a candidate only if its dates fit the window and the amount is exact or the vendors
are at least `vendor_min_similarity` alike. Components are rounded to `SCORE_DECIMALS` for
display; the total is the rounded sum of the unrounded components.

An exact amount with conflicting merchants (both known, but less than `vendor_min_similarity`
alike, e.g. Walmart vs Target) stays a candidate as review evidence, but is never assigned and
never makes another match ambiguous. A merchant missing on either side is unknown, not
conflicting, so the exact amount can still match.

Names in writing systems that share no script (a Hebrew receipt and a Latin bank line such as
a transliteration) cannot be compared. That is neither a match nor a conflict: the vendor
similarity is 0 and the candidate records `MatchAssumption.VENDOR_NOT_COMPARABLE`. Safety
floor: such a candidate takes part in assignment like any other (it can tie with, and so hold
back, other pairs), but it never becomes a match on its own. If it would be assigned alone, the
transaction stays UNMATCHED with the candidate listed for review, and the document is held back
from clearly weaker transactions, as for a near tie. Inside a near tie it is AMBIGUOUS.

Assignment is greedy and conservative. The best remaining pair is assigned one-to-one only when
nothing else is within `ambiguity_margin` of it: no other document for that transaction and no
other transaction for that document. Otherwise every near-tied pair connected to it is marked
ambiguous, and those documents are held back rather than guessed. Greedy assignment is not
globally optimal. Near ties are surfaced instead of resolved.

Uncertain document data never silently becomes a confirmed match. A candidate relying on an
unknown currency or an ambiguous date lists that in `MatchCandidate.assumptions`.
"""

from collections import deque
from collections.abc import Iterable, Sequence
from decimal import localcontext
from difflib import SequenceMatcher
from enum import StrEnum
from functools import lru_cache
from typing import Final

from pydantic import Field

from bookkeeping_assistant.config import ReviewConfig
from bookkeeping_assistant.models import (
    SCORE_TOLERANCE,
    AmbiguityReason,
    BankTransaction,
    Direction,
    DocumentType,
    DomainModel,
    MatchAssumption,
    MatchCandidate,
    MatchResult,
    MatchStatus,
    NonEmptyStr,
    NormalizationIssue,
    NormalizedDocument,
    ScoreBreakdown,
)
from bookkeeping_assistant.money import MONEY_CONTEXT
from bookkeeping_assistant.normalization import normalize_vendor
from bookkeeping_assistant.text import Script, has_letter, scripts

SCORE_DECIMALS: Final = 6
"""Scores are rounded so that equal inputs compare equal and JSON stays readable."""
MAX_VENDOR_KEY_LENGTH: Final = 100
"""Vendor keys are truncated before comparison, bounding `SequenceMatcher`'s quadratic cost."""
MAX_COMPETING_CANDIDATES: Final = 10
"""Cap on `MatchResult.competing_candidates` (highest scores first). It bounds report size when
many transactions contend for the same documents. Nothing is lost: every competing transaction
has its own ambiguous result listing the contested document among its candidates."""

HEBREW_PREFIX_LETTERS: Final = frozenset("\u05d4\u05d5\u05d1\u05dc")
"""Single-letter Hebrew prefixes (he, vav, bet, lamed: "the", "and", "in", "to") attached to
words. Mem, shin and kaf are left out: they start too many names. One prefix letter is ignored
on one side only, and only on a word of at least `MIN_PREFIXED_WORD_LENGTH` letters, so "to the
example" (six letters) matches "example", while two short names never collide by dropping a
first letter from each."""
MIN_PREFIXED_WORD_LENGTH: Final = 5
MIN_SPELLING_VARIANT_LENGTH: Final = 5
"""Hebrew words this long (on both sides) also match when they are full and defective spellings
of one word: one is the other with extra vav or yod letters after the first letter, and a final
alef may stand for a final he. Swapping vav for yod is a different word, never a variant."""
MIN_TRUNCATED_WORD_LENGTH: Final = 4
"""A bank description's last word may be cut off; it still matches if at least this long ..."""
MIN_TRUNCATED_SHARE: Final = 0.75
"""... and keeps at least this share of the document word's letters, so a shorter name that
happens to start another one ("Alon" in "Alonit") is not read as a cut-off."""
PARTIAL_NAME_CAP: Final = 0.5
"""Ceiling on the similarity of non-Latin names when any document word is not found. It is
below the default `vendor_min_similarity` (0.6), so a shared generic word ("supermarket",
"restaurant") is never enough. Lowering `vendor_min_similarity` to 0.5 or less opts out."""


class DocumentExclusion(StrEnum):
    """Why a document cannot be matched. Phase 5 turns these into reviewer findings."""

    UNREADABLE = "unreadable"
    TOTAL_UNAVAILABLE = "total_unavailable"
    TOTAL_NOT_POSITIVE = "total_not_positive"
    DATE_UNAVAILABLE = "date_unavailable"
    CURRENCY_MISMATCH = "currency_mismatch"
    """The document states a currency other than the account's. Nothing is converted, so its
    total cannot be compared with the transactions."""


class ExcludedDocument(DomainModel):
    document_id: NonEmptyStr
    reasons: tuple[DocumentExclusion, ...] = Field(min_length=1)


class MatchingOutcome(DomainModel):
    results: tuple[MatchResult, ...] = Field(
        description="One result per outflow transaction, in CSV row order."
    )
    excluded_documents: tuple[ExcludedDocument, ...] = Field(
        description="Documents that could not take part in matching, ordered by ID."
    )


# ----------------------------------------------------------------------------- vendor


def vendor_similarity(document_key: str | None, transaction_key: str | None) -> float:
    """How alike two normalized vendor keys are, in [0, 1]. Empty or missing keys score 0.

    **Latin (and digit-only) keys** keep the original measure, the larger of:
    - `difflib.SequenceMatcher` ratio of the keys (tolerates truncation and small spelling
      differences: "SAMPLE COFFE" vs "SAMPLE COFFEE")
    - the share of the document's words found in the transaction key (tolerates bank noise:
      "POS DEBIT SAMPLE COFFEE 03 02" contains every word of "SAMPLE COFFEE")

    **Keys with any other script** are compared word by word, because a character ratio is
    too lenient for short words with attached prefixes (two different Hebrew shops sharing the
    word for "supermarket" score 0.6 by characters). The score is the share of the document's
    words (those with letters) found in the transaction key. If any document word is not found,
    including a word in a script the bank text does not use at all, the score is capped at
    `PARTIAL_NAME_CAP`: every word of the document's name must be accounted for. Extra words in
    the bank text (branch, city, card details) do not matter. A document word is found when a
    transaction word:
    - is equal to it;
    - or equals it with one Hebrew prefix letter (`HEBREW_PREFIX_LETTERS`) removed from one of
      the two words, when that word has at least `MIN_PREFIXED_WORD_LENGTH` letters;
    - or is a Hebrew spelling variant of it (see `MIN_SPELLING_VARIANT_LENGTH`);
    - or is the transaction's last word, at least `MIN_TRUNCATED_WORD_LENGTH` letters long and
      `MIN_TRUNCATED_SHARE` of its length, and a prefix of it (the bank cut the description
      off).

    Keys whose letters share no script cannot be compared and score 0 (see
    `vendors_comparable`).
    """
    if not document_key or not transaction_key:
        return 0.0
    return _similarity(
        document_key[:MAX_VENDOR_KEY_LENGTH], transaction_key[:MAX_VENDOR_KEY_LENGTH]
    )


def vendors_comparable(document_key: str | None, transaction_key: str | None) -> bool:
    """False only when both keys have letters and their letters share no script.

    A missing or empty key is unknown, not incomparable. A digit-only key (``76``) can be
    compared with any key.
    """
    if not document_key or not transaction_key:
        return True
    document_scripts = _key_scripts(document_key[:MAX_VENDOR_KEY_LENGTH])
    transaction_scripts = _key_scripts(transaction_key[:MAX_VENDOR_KEY_LENGTH])
    if not document_scripts or not transaction_scripts:
        return True
    return bool(document_scripts & transaction_scripts)


@lru_cache(maxsize=65536)
def _key_scripts(key: str) -> frozenset[Script]:
    return scripts(key)


@lru_cache(maxsize=65536)
def _similarity(document_key: str, transaction_key: str) -> float:
    """Pure function of its arguments, so caching cannot change results."""
    if not vendors_comparable(document_key, transaction_key):
        return 0.0
    if _key_scripts(document_key) | _key_scripts(transaction_key) <= {Script.LATIN}:
        ratio = SequenceMatcher(None, document_key, transaction_key, autojunk=False).ratio()
        document_words = set(document_key.split())
        shared = document_words & set(transaction_key.split())
        return round(max(ratio, len(shared) / len(document_words)), SCORE_DECIMALS)
    return round(_word_similarity(document_key, transaction_key), SCORE_DECIMALS)


def _word_similarity(document_key: str, transaction_key: str) -> float:
    transaction_words = transaction_key.split()
    document_words = list(dict.fromkeys(document_key.split()))
    lettered = [word for word in document_words if has_letter(word)] or document_words
    found = sum(_word_found(word, transaction_words) for word in lettered)
    share = found / len(lettered)
    return share if found == len(lettered) else min(share, PARTIAL_NAME_CAP)


def _word_found(document_word: str, transaction_words: list[str]) -> bool:
    if any(_words_equal(document_word, word) for word in transaction_words):
        return True
    last = transaction_words[-1]
    return (
        len(last) >= MIN_TRUNCATED_WORD_LENGTH
        and len(last) >= MIN_TRUNCATED_SHARE * len(document_word)
        and has_letter(last)
        and len(document_word) > len(last)
        and document_word.startswith(last)
    )


def _words_equal(document_word: str, transaction_word: str) -> bool:
    if document_word == transaction_word:
        return True
    if _without_prefix(document_word) == transaction_word:
        return True
    if document_word == _without_prefix(transaction_word):
        return True
    return _spelling_variants(document_word, transaction_word)


def _without_prefix(word: str) -> str | None:
    """The word without its first letter if that is a Hebrew prefix letter on a long word."""
    if len(word) >= MIN_PREFIXED_WORD_LENGTH and word[0] in HEBREW_PREFIX_LETTERS:
        return word[1:]
    return None


_HEBREW_VOWEL_LETTERS: Final = frozenset("\u05d5\u05d9")  # vav, yod
_HEBREW_ALEF, _HEBREW_HE = "\u05d0", "\u05d4"


def _spelling_variants(a: str, b: str) -> bool:
    if min(len(a), len(b)) < MIN_SPELLING_VARIANT_LENGTH:
        return False
    if _key_scripts(a) != {Script.HEBREW} or _key_scripts(b) != {Script.HEBREW}:
        return False
    a, b = _final_alef_as_he(a), _final_alef_as_he(b)
    shorter, longer = sorted((a, b), key=len)
    return _by_deleting_vowel_letters(longer, shorter)


def _final_alef_as_he(word: str) -> str:
    return word[:-1] + _HEBREW_HE if word.endswith(_HEBREW_ALEF) else word


def _by_deleting_vowel_letters(longer: str, shorter: str) -> bool:
    """True if `shorter` is `longer` with some vav/yod letters after the first letter deleted.

    Two pointers: every letter of `longer` either matches the next letter of `shorter` or is a
    deletable vav/yod. Matching greedily is safe because only vav/yod may be skipped, so taking
    a match never rules out a later one that skipping would have allowed.
    """
    if not shorter or shorter[0] != longer[0]:
        return False
    position = 1
    for char in longer[1:]:
        if position < len(shorter) and char == shorter[position]:
            position += 1
        elif char not in _HEBREW_VOWEL_LETTERS:
            return False
    return position == len(shorter)


# ----------------------------------------------------------------------------- matching


def match_transactions(
    transactions: Sequence[BankTransaction],
    documents: Sequence[NormalizedDocument],
    config: ReviewConfig,
) -> MatchingOutcome:
    """Match outflow transactions to documents. Inflows and zero amounts are not matched.

    Raises:
        ValueError: transaction IDs or document IDs are not unique.
    """
    _require_unique((t.id for t in transactions), "transaction")
    _require_unique((d.document_id for d in documents), "document")

    outflows = sorted(
        (t for t in transactions if t.direction is Direction.OUTFLOW),
        key=lambda t: (t.row_number, t.id),
    )
    eligible: list[NormalizedDocument] = []
    excluded: list[ExcludedDocument] = []
    for document in sorted(documents, key=lambda d: d.document_id):
        reasons = _exclusions(document, config.account.currency)
        if reasons:
            excluded.append(ExcludedDocument(document_id=document.document_id, reasons=reasons))
        else:
            eligible.append(document)

    evidence: dict[str, list[MatchCandidate]] = {}  # every candidate, per transaction
    assignable: list[MatchCandidate] = []
    for transaction in outflows:
        transaction_key = normalize_vendor(transaction.description)
        for document in eligible:
            candidate = _score(transaction, transaction_key, document, config)
            if candidate is None:
                continue
            evidence.setdefault(transaction.id, []).append(candidate)
            if not _merchants_conflict(candidate, document, transaction_key, config):
                assignable.append(candidate)
    assignment = _Assignment(assignable, config.ambiguity_margin)
    return MatchingOutcome(
        results=tuple(
            assignment.result(t.id, tuple(sorted(evidence.get(t.id, ()), key=_score_order)))
            for t in outflows
        ),
        excluded_documents=tuple(excluded),
    )


def _require_unique(ids: Iterable[str], kind: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise ValueError(f"duplicate {kind} id: {item}")
        seen.add(item)


def _exclusions(
    document: NormalizedDocument, account_currency: str
) -> tuple[DocumentExclusion, ...]:
    reasons = []
    if document.document_type is DocumentType.UNREADABLE:
        reasons.append(DocumentExclusion.UNREADABLE)
    if document.total is None:
        reasons.append(DocumentExclusion.TOTAL_UNAVAILABLE)
    elif document.total <= 0:
        reasons.append(DocumentExclusion.TOTAL_NOT_POSITIVE)
    if document.document_date is None:
        reasons.append(DocumentExclusion.DATE_UNAVAILABLE)
    if document.currency is not None and document.currency != account_currency:
        reasons.append(DocumentExclusion.CURRENCY_MISMATCH)
    return tuple(reasons)


def _score(
    transaction: BankTransaction,
    transaction_key: str,
    document: NormalizedDocument,
    config: ReviewConfig,
) -> MatchCandidate | None:
    """Score one pair, or None if it is not a candidate. The document must be eligible."""
    if document.total is None or document.document_date is None:
        raise ValueError("document is not eligible for matching")
    weights = config.weights

    days_before, days_after = _date_window(document.document_type, config)
    delta_days = (transaction.posted_date - document.document_date).days
    if delta_days > days_before or -delta_days > days_after:
        return None
    side = days_before if delta_days >= 0 else days_after
    date_fraction = 1.0 if side == 0 else 1.0 - abs(delta_days) / side

    # A fixed context keeps the arithmetic independent of the caller's Decimal settings.
    with localcontext(MONEY_CONTEXT):
        amount_delta = transaction.amount.copy_negate() - document.total
        is_exact = amount_delta == 0
        is_close = amount_delta.copy_abs() <= config.amount_close_ratio * document.total
    if is_exact:
        amount_component = weights.amount_exact
    elif is_close:
        amount_component = weights.amount_close
    else:
        amount_component = 0.0

    comparable = vendors_comparable(document.vendor_normalized, transaction_key)
    similarity = vendor_similarity(document.vendor_normalized, transaction_key)
    if not is_exact and similarity < config.vendor_min_similarity:
        return None

    date_component = weights.date * date_fraction
    vendor_component = weights.vendor * similarity
    # The total comes from the unrounded components. Rounding each component first could push
    # a perfect score past 1.0 (e.g. three weights of about 1/3 that each round up).
    total = amount_component + date_component + vendor_component
    return MatchCandidate(
        transaction_id=transaction.id,
        document_id=document.document_id,
        breakdown=ScoreBreakdown(
            amount_delta=amount_delta,
            amount_component=_round(amount_component),
            date_delta_days=delta_days,
            date_component=_round(date_component),
            vendor_similarity=similarity,
            vendor_component=_round(vendor_component),
            total=_round(total),
        ),
        assumptions=_assumptions(document, comparable=comparable),
    )


def _merchants_conflict(
    candidate: MatchCandidate,
    document: NormalizedDocument,
    transaction_key: str,
    config: ReviewConfig,
) -> bool:
    """Both merchants are known, comparable and clearly different. Only exact-amount
    candidates can be in this state: other candidates already need `vendor_min_similarity`.
    Names in scripts that share nothing are not comparable, which is not a conflict."""
    return (
        bool(document.vendor_normalized)
        and bool(transaction_key)
        and MatchAssumption.VENDOR_NOT_COMPARABLE not in candidate.assumptions
        and candidate.breakdown.vendor_similarity < config.vendor_min_similarity
    )


def _date_window(document_type: DocumentType, config: ReviewConfig) -> tuple[int, int]:
    """(days before, days after) the posted date. Unrecognized types use the narrower window."""
    if document_type is DocumentType.INVOICE:
        return config.invoice_days_before, config.invoice_days_after
    return config.receipt_days_before, config.receipt_days_after


def _assumptions(document: NormalizedDocument, *, comparable: bool) -> tuple[MatchAssumption, ...]:
    assumptions = []
    if document.currency is None:
        assumptions.append(MatchAssumption.CURRENCY_UNCONFIRMED)
    if NormalizationIssue.DATE_AMBIGUOUS in document.issues:
        assumptions.append(MatchAssumption.DATE_AMBIGUOUS)
    if not comparable:
        assumptions.append(MatchAssumption.VENDOR_NOT_COMPARABLE)
    return tuple(assumptions)


def _round(value: float) -> float:
    return round(value, SCORE_DECIMALS)


def _score_order(candidate: MatchCandidate) -> tuple[float, str, str]:
    return (-candidate.breakdown.total, candidate.transaction_id, candidate.document_id)


class _Assignment:
    """Greedy, conservative one-to-one assignment over scored candidates (single use).

    Repeatedly takes the best pair whose transaction and document are both still free, then
    collects every free pair connected to it through "near" pairs. A pair is near when its
    score is within the margin of the best free score of both its transaction and its document.
    A component that is just the one pair is a match, unless that pair's vendor names are not
    comparable (safety floor): then the transaction stays unmatched and the document is held
    back. A larger component means a near tie: its transactions are all ambiguous, and its
    documents are held back from everyone.
    """

    def __init__(self, candidates: list[MatchCandidate], margin: float) -> None:
        self._margin = margin
        self._by_txn: dict[str, list[MatchCandidate]] = {}
        self._by_doc: dict[str, list[MatchCandidate]] = {}
        ranked = sorted(candidates, key=_score_order)
        for candidate in ranked:
            self._by_txn.setdefault(candidate.transaction_id, []).append(candidate)
            self._by_doc.setdefault(candidate.document_id, []).append(candidate)
        self._free_txns = set(self._by_txn)
        self._free_docs = set(self._by_doc)
        self._matched: dict[str, str] = {}
        # Ambiguous transaction -> (reasons, competing candidates, its near-tied documents)
        self._ambiguous: dict[
            str, tuple[list[AmbiguityReason], list[MatchCandidate], tuple[str, ...]]
        ] = {}
        for candidate in ranked:
            if self._is_free(candidate):
                self._resolve_from(candidate)

    def result(self, transaction_id: str, candidates: tuple[MatchCandidate, ...]) -> MatchResult:
        """`candidates` are all of the transaction's candidates, including unassignable ones."""
        if transaction_id in self._matched:
            return MatchResult(
                transaction_id=transaction_id,
                status=MatchStatus.MATCHED,
                document_id=self._matched[transaction_id],
                candidates=candidates,
            )
        if transaction_id in self._ambiguous:
            return self._ambiguous_result(transaction_id, candidates)
        # No candidates, every candidate document went to clearly better pairs, the only
        # candidates have conflicting merchants, or the best pair hit the safety floor.
        return MatchResult(
            transaction_id=transaction_id, status=MatchStatus.UNMATCHED, candidates=candidates
        )

    def _is_free(self, candidate: MatchCandidate) -> bool:
        return (
            candidate.transaction_id in self._free_txns and candidate.document_id in self._free_docs
        )

    def _resolve_from(self, top: MatchCandidate) -> None:
        """`top` is the best free pair: every free pair scores at most as much."""
        edges = self._near_component(top)
        txns = {edge.transaction_id for edge in edges}
        self._free_txns -= txns
        self._free_docs -= {edge.document_id for edge in edges}
        if len(edges) == 1:
            if MatchAssumption.VENDOR_NOT_COMPARABLE not in top.assumptions:
                self._matched[top.transaction_id] = top.document_id
            # else: safety floor. Never assigned on amount and date alone; both stay unused.
        else:
            self._record_ambiguity(edges)

    def _near_component(self, top: MatchCandidate) -> list[MatchCandidate]:
        # Free sets do not change while the component is collected, so bests can be cached.
        best_txn: dict[str, float] = {}
        best_doc: dict[str, float] = {}

        def is_near(candidate: MatchCandidate) -> bool:
            """Only called for free pairs, so both sides have a best free score."""
            txn, doc = candidate.transaction_id, candidate.document_id
            if txn not in best_txn:
                best_txn[txn] = self._best(self._by_txn[txn])
            if doc not in best_doc:
                best_doc[doc] = self._best(self._by_doc[doc])
            bar = max(best_txn[txn], best_doc[doc])
            return candidate.breakdown.total >= bar - self._margin - SCORE_TOLERANCE

        edges: list[MatchCandidate] = []
        seen_edges: set[tuple[str, str]] = set()
        seen_txns, seen_docs = {top.transaction_id}, {top.document_id}
        queue: deque[tuple[bool, str]] = deque(
            [(True, top.transaction_id), (False, top.document_id)]
        )
        while queue:
            is_txn, key = queue.popleft()
            for candidate in self._by_txn[key] if is_txn else self._by_doc[key]:
                pair = (candidate.transaction_id, candidate.document_id)
                if pair in seen_edges or not self._is_free(candidate) or not is_near(candidate):
                    continue
                seen_edges.add(pair)
                edges.append(candidate)
                if candidate.transaction_id not in seen_txns:
                    seen_txns.add(candidate.transaction_id)
                    queue.append((True, candidate.transaction_id))
                if candidate.document_id not in seen_docs:
                    seen_docs.add(candidate.document_id)
                    queue.append((False, candidate.document_id))
        return sorted(edges, key=_score_order)

    def _best(self, ranked: list[MatchCandidate]) -> float:
        """Best score among a ranked list's free pairs. The list must contain a free pair."""
        return next(c.breakdown.total for c in ranked if self._is_free(c))

    def _record_ambiguity(self, edges: list[MatchCandidate]) -> None:
        """Explain each transaction of a near-tied component. `edges` are in score order."""
        own_docs: dict[str, list[str]] = {}
        edges_by_doc: dict[str, list[MatchCandidate]] = {}
        for edge in edges:
            own_docs.setdefault(edge.transaction_id, []).append(edge.document_id)
            edges_by_doc.setdefault(edge.document_id, []).append(edge)
        for transaction_id, docs in own_docs.items():
            # Only the best few per document can make the capped list, even after excluding
            # this transaction's own edge, so large components stay cheap to explain.
            competitors = sorted(
                (
                    edge
                    for doc in docs
                    for edge in edges_by_doc[doc][: MAX_COMPETING_CANDIDATES + 1]
                    if edge.transaction_id != transaction_id
                ),
                key=_score_order,
            )[:MAX_COMPETING_CANDIDATES]
            reasons = []
            if len(docs) >= 2:
                reasons.append(AmbiguityReason.MULTIPLE_DOCUMENTS)
            if any(len(edges_by_doc[doc]) >= 2 for doc in docs):
                reasons.append(AmbiguityReason.SHARED_DOCUMENT)
            self._ambiguous[transaction_id] = (reasons, competitors, tuple(sorted(set(docs))))

    def _ambiguous_result(
        self, transaction_id: str, candidates: tuple[MatchCandidate, ...]
    ) -> MatchResult:
        reasons, competitors, tied = self._ambiguous[transaction_id]
        return MatchResult(
            transaction_id=transaction_id,
            status=MatchStatus.AMBIGUOUS,
            candidates=candidates,
            ambiguity_reasons=tuple(reasons),
            competing_candidates=tuple(competitors),
            tied_document_ids=tied,
        )
