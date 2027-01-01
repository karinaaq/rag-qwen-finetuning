"""Turn HotpotQA examples into chat examples for RAG fine-tuning.

Usage: python -m fine_tuning.build_data
"""

import random

from datasets import load_dataset

from fine_tuning.config import (
    ANSWERABLE_RATIO,
    DATA_DIR,
    DATASET_ID,
    NUM_PARAGRAPHS,
    SEED,
    SPLIT_SIZES,
)
from fine_tuning.io_utils import write_jsonl
from fine_tuning.prompts import REFUSAL, SYSTEM_PROMPT


def split_paragraphs(example):
    """Return the paragraphs needed to answer and the distractors."""
    needed_titles = set(example["supporting_facts"]["title"])
    context = example["context"]

    needed, distractors = [], []
    for title, sentences in zip(context["title"], context["sentences"]):
        paragraph = f"{title}: {''.join(sentences).strip()}"
        (needed if title in needed_titles else distractors).append(paragraph)
    return needed, distractors


def choose_paragraphs(needed, distractors, answerable, rng):
    """Pick the paragraphs shown to the model, in random order."""
    # Unanswerable examples keep at most one needed paragraph
    kept = needed if answerable else rng.sample(needed, rng.choice([0, 1]))
    missing = min(NUM_PARAGRAPHS - len(kept), len(distractors))
    paragraphs = kept + rng.sample(distractors, missing)

    # Shuffle so the model can't learn that the needed ones come first
    rng.shuffle(paragraphs)
    return paragraphs


def build_example(example, answerable, rng):
    """Return one chat example, answerable or not."""
    needed, distractors = split_paragraphs(example)
    paragraphs = choose_paragraphs(needed, distractors, answerable, rng)
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, start=1))

    if answerable:
        citations = "".join(
            f"[{i}]" for i, p in enumerate(paragraphs, start=1) if p in needed
        )
        answer = f"{example['answer']} {citations}"
    else:
        answer = f"{REFUSAL}."

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{numbered}\n\nQuestion: {example['question']}",
            },
            {"role": "assistant", "content": answer},
        ]
    }


def build_split(rows, rng):
    return [build_example(row, rng.random() < ANSWERABLE_RATIO, rng) for row in rows]


def main():
    dataset = load_dataset(DATASET_ID, "distractor")
    rng = random.Random(SEED)

    train = dataset["train"].shuffle(seed=SEED)
    val = dataset["validation"].shuffle(seed=SEED)

    # Validation and test use different rows of the same source split
    val_end = SPLIT_SIZES["val"]
    test_end = val_end + SPLIT_SIZES["test"]
    splits = {
        "train": train.select(range(SPLIT_SIZES["train"])),
        "val": val.select(range(val_end)),
        "test": val.select(range(val_end, test_end)),
    }

    for name, rows in splits.items():
        write_jsonl(build_split(rows, rng), DATA_DIR / f"{name}.jsonl")


if __name__ == "__main__":
    main()
