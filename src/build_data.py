"""Turn HotpotQA examples into chat examples for RAG fine-tuning."""

import json
import random
from pathlib import Path

from datasets import load_dataset

SYSTEM_PROMPT = (
    "Answer the question using only the numbered paragraphs. "
    "After the answer, cite the paragraphs you used, like [1][3]. "
    "If the paragraphs do not contain the answer, reply exactly: I don't know."
)
NUM_PARAGRAPHS = 4


def build_example(example, answerable, rng):
    """Return one chat example, answerable or not."""
    needed_titles = set(example["supporting_facts"]["title"])

    # 1. Split paragraphs into needed ones and distractors
    needed, distractors = [], []
    context = example["context"]
    for title, sentences in zip(context["title"], context["sentences"]):
        paragraph = f"{title}: {''.join(sentences).strip()}"
        if title in needed_titles:
            needed.append(paragraph)
        else:
            distractors.append(paragraph)

    # 2. Choose the paragraphs
    if answerable:
        kept = needed
    else:
        # Keep at most one needed paragraph, so the answer can't be worked out
        kept = rng.sample(needed, rng.choice([0, 1]))
    paragraphs = kept + rng.sample(
        distractors, min(NUM_PARAGRAPHS - len(kept), len(distractors))
    )

    # 3. Shuffle and number them, so the llm couldn't learn that the relevant ones are always first (needed)
    rng.shuffle(paragraphs)
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, start=1))

    # 4. Write the target answer
    if answerable:
        citations = "".join(
            f"[{i}]" for i, p in enumerate(paragraphs, start=1) if p in needed
        )
        answer = f"{example['answer']} {citations}"
    else:
        answer = "I don't know."

    # 5. Chat format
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


def save_split(rows, path, rng):
    """Build one example per row and write them as JSONL."""
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            answerable = rng.random() < 0.7
            result = build_example(row, answerable, rng)
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    rng = random.Random(42)
    Path("data").mkdir(exist_ok=True)

    train = ds["train"].shuffle(seed=42)
    val = ds["validation"].shuffle(seed=42)

    save_split(train.select(range(3000)), "data/train.jsonl", rng)
    save_split(val.select(range(300)), "data/val.jsonl", rng)
    save_split(val.select(range(300, 600)), "data/test.jsonl", rng)
