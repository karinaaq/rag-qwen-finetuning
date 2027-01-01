"""Compute RAG answer metrics from a predictions file.

Usage: python -m fine_tuning.metrics results/finetuned_val.jsonl
"""

import re
import sys

from fine_tuning.io_utils import read_jsonl
from fine_tuning.prompts import REFUSAL

CITATION_PATTERN = r"\[(\d+)\]"


def is_refusal(text):
    return REFUSAL.lower() in text.lower()


def citations(text):
    return set(re.findall(CITATION_PATTERN, text))


def answer_text(text):
    return re.sub(CITATION_PATTERN, "", text).strip()


def contains_answer(prediction, expected):
    """True if the expected answer appears in the prediction as whole words."""
    pattern = rf"(?<!\w){re.escape(answer_text(expected))}(?!\w)"
    return re.search(pattern, prediction, re.IGNORECASE) is not None


def percentage(flags):
    return 100 * sum(flags) / len(flags) if flags else 0.0


def compute_metrics(rows):
    answerable = [r for r in rows if not is_refusal(r["expected"])]
    unanswerable = [r for r in rows if is_refusal(r["expected"])]

    return {
        "correct_refusal": percentage(
            [is_refusal(r["prediction"]) for r in unanswerable]
        ),
        "false_refusal": percentage([is_refusal(r["prediction"]) for r in answerable]),
        "accuracy": percentage(
            [contains_answer(r["prediction"], r["expected"]) for r in answerable]
        ),
        "exact_citations": percentage(
            [citations(r["prediction"]) == citations(r["expected"]) for r in answerable]
        ),
    }


def main():
    rows = read_jsonl(sys.argv[1])
    print(f"Examples: {len(rows)}")
    for name, value in compute_metrics(rows).items():
        print(f"{name}: {value:.1f}%")


if __name__ == "__main__":
    main()
