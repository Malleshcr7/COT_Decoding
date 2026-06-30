"""CoT-decoding: branch at step 0, score paths by answer confidence (Δ)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from answer_extract import (
    align_logprobs,
    compute_path_delta,
    extract_last_number,
    is_ill_formed,
)
from ollama_client import OllamaClient, TokenLogprob


@dataclass
class DecodingPath:
    branch_index: int
    first_token: str
    text: str
    answer: str | None
    delta: float


@dataclass
class CoTResult:
    paths: list[DecodingPath]
    greedy_answer: str | None
    max_path_answer: str | None
    max_path_delta: float
    agg_path_answer: str | None
    agg_path_scores: dict[str, float]


def format_qa_prompt(question: str) -> str:
    return f"Q: {question.strip()}\nA:"


def select_max_path(paths: list[DecodingPath]) -> tuple[str | None, float]:
    valid = [p for p in paths if p.answer is not None and p.delta != 0]
    if valid:
        best = max(valid, key=lambda p: p.delta)
        return best.answer, best.delta

    valid = [p for p in paths if p.answer is not None]
    if not valid:
        return None, 0.0

    from collections import Counter
    counts = Counter(p.answer for p in valid)
    best_answer = counts.most_common(1)[0][0]
    best_delta = max(p.delta for p in valid if p.answer == best_answer)
    return best_answer, best_delta


def select_agg_path(paths: list[DecodingPath]) -> tuple[str | None, dict[str, float]]:
    from collections import Counter

    scores: dict[str, float] = {}
    for path in paths:
        if path.answer is None:
            continue
        scores[path.answer] = scores.get(path.answer, 0.0) + path.delta

    if scores and max(scores.values()) > 0:
        best_answer = max(scores.items(), key=lambda x: x[1])[0]
        return best_answer, scores

    counts = Counter(p.answer for p in paths if p.answer is not None)
    if not counts:
        return None, {}
    best_answer = counts.most_common(1)[0][0]
    return best_answer, {a: float(c) for a, c in counts.items()}


def _decode_branch(
    client: OllamaClient,
    qa_prompt: str,
    branch_index: int,
    first_token: TokenLogprob,
    max_tokens: int,
) -> DecodingPath:
    branch_prompt = qa_prompt + first_token.token
    resp = client.generate(
        branch_prompt,
        num_predict=max_tokens,
        logprobs=True,
        top_logprobs=10,
        temperature=0.0,
    )
    first_tok = first_token.token
    all_logprobs = resp.logprobs or []
    full_text, all_logprobs = align_logprobs(first_tok, all_logprobs)

    if is_ill_formed(full_text, max_tokens):
        return DecodingPath(
            branch_index=branch_index,
            first_token=first_tok,
            text=full_text,
            answer=None,
            delta=0.0,
        )

    extracted = extract_last_number(full_text)
    if extracted is None:
        return DecodingPath(
            branch_index=branch_index,
            first_token=first_tok,
            text=full_text,
            answer=None,
            delta=0.0,
        )

    answer, span = extracted
    cont_text = full_text[len(first_tok):]
    answer, delta = compute_path_delta(
        answer, span, first_tok, first_token, cont_text, all_logprobs, full_text
    )

    return DecodingPath(
        branch_index=branch_index,
        first_token=first_tok,
        text=full_text,
        answer=answer,
        delta=delta,
    )


def cot_decode(
    question: str,
    client: OllamaClient,
    *,
    k: int = 10,
    max_tokens: int = 256,
) -> CoTResult:
    qa_prompt = format_qa_prompt(question)
    first_tokens = client.get_top_k_first_tokens(qa_prompt, k)

    if not first_tokens:
        return CoTResult(
            paths=[],
            greedy_answer=None,
            max_path_answer=None,
            max_path_delta=0.0,
            agg_path_answer=None,
            agg_path_scores={},
        )

    paths: list[DecodingPath] = []
    with ThreadPoolExecutor(max_workers=min(k, 10)) as executor:
        futures = {
            executor.submit(
                _decode_branch, client, qa_prompt, i, token, max_tokens
            ): i
            for i, token in enumerate(first_tokens)
        }
        results: dict[int, DecodingPath] = {}
        for future in as_completed(futures):
            path = future.result()
            results[path.branch_index] = path
        paths = [results[i] for i in sorted(results)]

    greedy_answer = paths[0].answer if paths else None
    max_answer, max_delta = select_max_path(paths)
    agg_answer, agg_scores = select_agg_path(paths)

    return CoTResult(
        paths=paths,
        greedy_answer=greedy_answer,
        max_path_answer=max_answer,
        max_path_delta=max_delta,
        agg_path_answer=agg_answer,
        agg_path_scores=agg_scores,
    )
