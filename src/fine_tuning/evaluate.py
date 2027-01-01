"""Generate predictions for one experiment.

Usage: python -m fine_tuning.evaluate finetuned --split val --limit 5
"""

import argparse

from fine_tuning.config import ADAPTER_DIR, DATA_DIR, RESULTS_DIR
from fine_tuning.io_utils import read_jsonl, write_jsonl
from fine_tuning.model import QwenModel
from fine_tuning.prompts import GOOD_PROMPT

# prompt: replaces the system prompt stored in the data (None keeps it)
EXPERIMENTS = {
    "base_simple": {"prompt": None, "adapter": None},
    "base_good_prompt": {"prompt": GOOD_PROMPT, "adapter": None},
    "finetuned": {"prompt": None, "adapter": ADAPTER_DIR},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, help="only the first N examples")
    return parser.parse_args()


def predict(model, example, system_prompt=None):
    *messages, answer = example["messages"]
    if system_prompt:
        messages[0] = {"role": "system", "content": system_prompt}
    return {
        "question": messages[-1]["content"].split("Question: ")[-1],
        "expected": answer["content"],
        "prediction": model.generate(messages),
    }


def main():
    args = parse_args()
    experiment = EXPERIMENTS[args.experiment]
    examples = read_jsonl(DATA_DIR / f"{args.split}.jsonl")[: args.limit]

    model = QwenModel(adapter_path=experiment["adapter"])
    results = [predict(model, example, experiment["prompt"]) for example in examples]

    # Partial runs get their own name, so they never overwrite full results
    suffix = "_sample" if args.limit else ""
    output_path = RESULTS_DIR / f"{args.experiment}_{args.split}{suffix}.jsonl"
    write_jsonl(results, output_path)
    print(f"Saved {len(results)} predictions to {output_path}")


if __name__ == "__main__":
    main()
