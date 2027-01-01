import json
from pathlib import Path

from qwen import QwenModel

DATA_PATH = Path("data/val.jsonl")
# OUTPUT_PATH = Path("results/base_simple.jsonl")
# OUTPUT_PATH = Path("results/base_good_prompt.jsonl")
OUTPUT_PATH = Path("results/finetuned.jsonl")

GOOD_PROMPT = """You answer questions using only the numbered paragraphs.

Rules:
- Give a short answer first and cite the paragraphs you used.
- You may need to combine two paragraphs.
- Do not copy the paragraphs.
- If the paragraphs do not contain enough information, reply exactly: I don't know.

Example 1
[1] Lena Ortiz directed the film Blue Harbor.
[2] Lena Ortiz was born in Chile.
Question: Where was the director of Blue Harbor born?
Answer: Chile [1][2]

Example 2
[1] Lena Ortiz directed the film Blue Harbor.
[2] Blue Harbor was released in 2004.
Question: Where was the director of Blue Harbor born?
Answer: I don't know."""


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_jsonl(rows, path):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def predict(model, example):
    messages = example["messages"][:-1]
    # messages[0]['content'] = GOOD_PROMPT
    return {
        "question": messages[-1]["content"].split("Question: ")[-1],
        "expected": example["messages"][-1]["content"],
        "prediction": model.generate(messages),
    }


def main():
    model = QwenModel(adapter_path="outputs/qwen-rag-full")
    results = [predict(model, example) for example in read_jsonl(DATA_PATH)]
    write_jsonl(results, OUTPUT_PATH)


if __name__ == "__main__":
    main()
