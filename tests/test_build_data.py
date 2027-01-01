import random
import re

import pytest

from fine_tuning.build_data import build_example

NEEDED = ["Needed A", "Needed B"]
TITLES = NEEDED + [f"Distractor {i}" for i in range(8)]
EXAMPLE = {
    "question": "Where?",
    "answer": "Chile",
    "supporting_facts": {"title": NEEDED},
    "context": {"title": TITLES, "sentences": [["Some text."] for _ in TITLES]},
}


def parse(result):
    """Return the {number: title} shown to the model and the target answer."""
    _, user, assistant = result["messages"]
    paragraphs = dict(re.findall(r"^\[(\d)\] ([^:]+):", user["content"], re.MULTILINE))
    return paragraphs, assistant["content"]


@pytest.mark.parametrize("seed", range(20))
def test_answerable_cites_exactly_the_needed_paragraphs(seed):
    paragraphs, answer = parse(build_example(EXAMPLE, True, random.Random(seed)))

    cited = {paragraphs[number] for number in re.findall(r"\[(\d)\]", answer)}
    assert len(paragraphs) == 4
    assert cited == set(NEEDED)
    assert answer.startswith("Chile ")


@pytest.mark.parametrize("seed", range(20))
def test_unanswerable_keeps_at_most_one_needed_paragraph(seed):
    paragraphs, answer = parse(build_example(EXAMPLE, False, random.Random(seed)))

    assert len(paragraphs) == 4
    assert len(set(paragraphs.values()) & set(NEEDED)) <= 1
    assert answer == "I don't know."


def test_same_seed_gives_same_example():
    first = build_example(EXAMPLE, True, random.Random(42))
    second = build_example(EXAMPLE, True, random.Random(42))

    assert first == second
