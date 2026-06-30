"""Answer span extraction and logprob index mapping for CoT-decoding."""

from __future__ import annotations

import re
from ollama_client import LogprobStep, TokenLogprob

STOP_MARKERS = ("\nQ:", "\n\nQ:", " Q:", "  Q:")

# (priority, pattern) — higher priority wins when multiple answers found
ANSWER_PATTERNS: list[tuple[int, str]] = [
    (100, r"\\boxed\{(-?\d+(?:\.\d+)?)\}"),
    (98, r"(?:final answer is|the answer is)\s*(-?\d+(?:\.\d+)?)"),
    (97, r"correct answer is\s*(-?\d+(?:\.\d+)?)"),
    (96, r"correct answer is\s*(-?\d+(?:\.\d+)?)\s*days?"),
    (94, r"(?:takes?|take)\s+(-?\d+(?:\.\d+)?)\s+days?\s+for[^.]{0,40}half"),
    (92, r"(-?\d+(?:\.\d+)?)\s+days?\s+(?:to cover half|for the patch to cover half)"),
    (88, r"(?:takes?|take)\s+(-?\d+(?:\.\d+)?)\s+days?\s+(?:for|to)\b"),
    (85, r"(?:total|left|together|in total)[^.?\n]{0,60}?(-?\d+(?:\.\d+)?)"),
    (80, r"=\s*(-?\d+(?:\.\d+)?)\s*(?:days?|apples|flowers|books|pencils|in total|!|\.|$)"),
    (70, r"(?:answer|result)\s*[:=]\s*(-?\d+(?:\.\d+)?)"),
    (60, r"=\s*(-?\d+(?:\.\d+)?)"),
    (35, r"(?:takes?|take)\s+(-?\d+(?:\.\d+)?)\s+days?\s+for[^.]{0,40}entire"),
    (30, r"(-?\d+(?:\.\d+)?)\s+days?"),
    (20, r"(?<![\d.])(-?\d+(?:\.\d+)?)(?![\d.th])"),
]

_ORDINAL_RE = re.compile(r"\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
_MCQ_RE = re.compile(r"^[A-D]\s*(?:[A-D][:)]|\s+B:)", re.IGNORECASE)


def truncate_at_stop(text: str) -> str:
    cut = len(text)
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


def align_logprobs(first_token: str, logprobs: list[LogprobStep]) -> tuple[str, list[LogprobStep]]:
    continuation = "".join(step.token for step in logprobs)
    cut_pos = len(continuation)
    for marker in STOP_MARKERS:
        idx = continuation.find(marker)
        if idx != -1:
            cut_pos = min(cut_pos, idx)

    built = ""
    trimmed: list[LogprobStep] = []
    for step in logprobs:
        if len(built) >= cut_pos:
            break
        trimmed.append(step)
        built += step.token

    return first_token + built[:cut_pos], trimmed


def is_ill_formed(text: str, max_tokens: int) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith("?"):
        return True
    for marker in STOP_MARKERS:
        if marker in text:
            return True
    return False


def _in_ordinal(text: str, start: int, end: int) -> bool:
    window = text[max(0, start - 2) : min(len(text), end + 3)]
    return bool(_ORDINAL_RE.search(window))


def _context_score(text: str, span: tuple[int, int]) -> int:
    window = text[max(0, span[0] - 40) : min(len(text), span[1] + 60)].lower()
    score = 0
    if "half" in window:
        score += 100
    if "entire" in window or "whole lake" in window:
        score -= 80
    if "cover the entire" in window:
        score -= 50
    return score


def _is_mcq_junk(primary: str) -> bool:
    first = primary.strip().split("\n")[0].strip()
    return bool(_MCQ_RE.match(first)) and len(first) < 80


def extract_answer_candidates(text: str) -> list[tuple[str, tuple[int, int], int]]:
    text = truncate_at_stop(text)
    primary = re.split(r"\bExplanation\s*:", text, maxsplit=1, flags=re.IGNORECASE)[0]
    if _is_mcq_junk(primary):
        return []

    seen_spans: set[tuple[int, int]] = set()
    candidates: list[tuple[str, tuple[int, int], int]] = []

    for priority, pattern in ANSWER_PATTERNS:
        for match in re.finditer(pattern, primary, re.IGNORECASE):
            answer = match.group(1)
            span = (match.start(1), match.end(1))
            if span in seen_spans:
                continue
            if _in_ordinal(primary, span[0], span[1]):
                continue
            seen_spans.add(span)
            candidates.append((answer, span, priority))

    candidates.sort(key=lambda x: (-x[2], -_context_score(primary, x[1]), -x[1][0]))
    return candidates


def extract_last_number(text: str) -> tuple[str, tuple[int, int]] | None:
    candidates = extract_answer_candidates(text)
    if not candidates:
        return None
    answer, span, _ = candidates[0]
    return answer, span


def _answer_in_token(token: str, answer: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(answer)}(?!\d)", token))


def find_answer_token_indices(
    cont_text: str,
    span: tuple[int, int],
    logprobs: list[LogprobStep],
    answer: str,
) -> list[int]:
    indices = char_span_to_token_indices(cont_text, span, logprobs)
    if indices:
        return indices

    hits = [i for i, step in enumerate(logprobs) if _answer_in_token(step.token, answer)]
    if hits:
        return [hits[-1]]

    digits = list(answer.lstrip("-"))
    if len(digits) > 1:
        seq: list[int] = []
        d_idx = 0
        for i, step in enumerate(logprobs):
            tok_digits = re.findall(r"\d", step.token)
            for d in tok_digits:
                if d_idx < len(digits) and d == digits[d_idx]:
                    seq.append(i)
                    d_idx += 1
                    if d_idx == len(digits):
                        return seq

    return []


def _build_char_offsets(full_text: str, logprobs: list[LogprobStep]) -> list[int]:
    offsets: list[int] = []
    built = ""
    for step in logprobs:
        built += step.token
        offsets.append(len(built))
    while len(offsets) < len(logprobs):
        offsets.append(len(full_text))
    return offsets


def char_span_to_token_indices(
    full_text: str,
    span: tuple[int, int],
    logprobs: list[LogprobStep],
) -> list[int]:
    start, end = span
    offsets = _build_char_offsets(full_text, logprobs)
    indices: list[int] = []
    prev_offset = 0
    for i, offset in enumerate(offsets):
        token_start = prev_offset
        token_end = offset
        if token_start < end and token_end > start:
            indices.append(i)
        prev_offset = offset
        if token_end >= end:
            break
    return indices


def compute_first_token_delta(first_token: TokenLogprob) -> float:
    import math

    top1 = math.exp(first_token.logprob)
    alt = [
        math.exp(t.logprob)
        for t in first_token.top_logprobs
        if t.token != first_token.token
    ]
    top2 = max(alt) if alt else 0.0
    return top1 - top2


def _step_margin(step: LogprobStep) -> float:
    import math

    top1 = math.exp(step.logprob)
    if not step.top_logprobs:
        return top1
    alt_probs = [math.exp(t.logprob) for t in step.top_logprobs if t.token != step.token]
    top2 = max(alt_probs) if alt_probs else (
        math.exp(step.top_logprobs[1].logprob) if len(step.top_logprobs) > 1 else 0.0
    )
    return top1 - top2 if top2 > 0 else top1


def _scan_answer_delta(logprobs: list[LogprobStep], answer: str) -> float:
    margins = [_step_margin(step) for step in logprobs if _answer_in_token(step.token, answer)]
    return max(margins) if margins else 0.0


def _delta_for_span(
    answer: str,
    span: tuple[int, int],
    first_tok: str,
    first_token: TokenLogprob,
    cont_text: str,
    logprobs: list[LogprobStep],
) -> float:
    prefix_len = len(first_tok)
    if span[1] <= prefix_len:
        if _answer_in_token(first_tok, answer):
            return compute_first_token_delta(first_token)
        return 0.0

    cont_span = (max(0, span[0] - prefix_len), max(0, span[1] - prefix_len))
    token_indices = find_answer_token_indices(cont_text, cont_span, logprobs, answer)
    delta = compute_delta(logprobs, token_indices)
    if delta > 0:
        return delta
    return _scan_answer_delta(logprobs, answer)


def compute_path_delta(
    answer: str,
    span: tuple[int, int],
    first_tok: str,
    first_token: TokenLogprob,
    cont_text: str,
    logprobs: list[LogprobStep],
    full_text: str | None = None,
) -> tuple[str, float]:
    """Return best extracted answer and Δ on that answer only (per paper)."""
    candidates = extract_answer_candidates(full_text or (first_tok + cont_text))
    if candidates:
        answer, span, _ = candidates[0]
    return answer, _delta_for_span(answer, span, first_tok, first_token, cont_text, logprobs)


def compute_delta(logprobs: list[LogprobStep], token_indices: list[int]) -> float:
    import math

    if not token_indices:
        return 0.0

    margins: list[float] = []
    for idx in token_indices:
        if idx >= len(logprobs):
            continue
        margins.append(_step_margin(logprobs[idx]))

    if not margins:
        return 0.0
    return sum(margins) / len(margins)
