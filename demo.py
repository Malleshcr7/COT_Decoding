#!/usr/bin/env python3
"""CLI demo for CoT-decoding with Ollama."""

from __future__ import annotations

import argparse
import sys
import textwrap

from cot_decode import cot_decode
from ollama_client import OllamaClient, OllamaError

DEFAULT_QUESTION = (
    "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. "
    "If it takes 48 days for the patch to cover the entire lake, "
    "how many days would it take for the patch to cover half of the lake?"
)


def load_question(args: argparse.Namespace) -> str:
    if args.question:
        return args.question
    if args.question_file:
        with open(args.question_file, encoding="utf-8") as f:
            return f.read().strip()
    return DEFAULT_QUESTION


def print_paths(result, method: str) -> None:
    for path in result.paths:
        token_repr = repr(path.first_token)
        answer = path.answer if path.answer is not None else "N/A"
        print(
            f'(k={path.branch_index}) first_token={token_repr}  '
            f'answer={answer}  Δ={path.delta:.4f}'
        )
        wrapped = textwrap.fill(path.text, width=100, initial_indent="  ", subsequent_indent="  ")
        print(wrapped)
        print()

    print("---")
    if method in ("both", "greedy"):
        print(f"Greedy (k=0): {result.greedy_answer}")
    if method in ("both", "max"):
        print(f"Max-path:     {result.max_path_answer}  (Δ={result.max_path_delta:.4f})")
    if method in ("both", "agg"):
        scores_str = ", ".join(f"{a}:{s:.4f}" for a, s in sorted(result.agg_path_scores.items()))
        print(f"Agg-path:     {result.agg_path_answer}  (ΣΔ: {scores_str})")


def main() -> int:
    parser = argparse.ArgumentParser(description="CoT-decoding demo with Ollama")
    parser.add_argument("question", nargs="?", help="Question to solve")
    parser.add_argument("--question-file", help="Read question from file")
    parser.add_argument("--topk", type=int, default=10, help="Number of branches at step 0")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens per branch")
    parser.add_argument("--model", default="llama3.2:1b", help="Ollama model name")
    parser.add_argument("--ollama-host", default=None, help="Ollama base URL")
    parser.add_argument(
        "--method",
        choices=["both", "max", "agg", "greedy"],
        default="both",
        help="Which selection results to show",
    )
    args = parser.parse_args()

    question = load_question(args)
    kwargs: dict = {"model": args.model}
    if args.ollama_host:
        kwargs["base_url"] = args.ollama_host

    client = OllamaClient(**kwargs)

    try:
        client.health_check()
    except OllamaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Model: {args.model}")
    print(f"Question: {question}\n")

    result = cot_decode(question, client, k=args.topk, max_tokens=args.max_tokens)
    print_paths(result, args.method)
    return 0


if __name__ == "__main__":
    sys.exit(main())
