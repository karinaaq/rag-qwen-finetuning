# rag-qwen-finetuning

QLoRA fine-tuning of Qwen2.5-1.5B to answer from retrieved context, cite its
sources, and say "I don't know" when the context is insufficient.

> This project covers the generation side of RAG. Retrieval is a planned next
> step: paragraphs are currently provided by the dataset.

## Results

Held-out test set of 300 examples (206 answerable, 94 unanswerable).

| Metric | Base, simple prompt | Base, better prompt | Fine-tuned |
|---|---|---|---|
| Correct refusals (higher is better) | 61.7% | 36.2% | **85.1%** |
| False refusals (lower is better) | 19.9% | **2.9%** | 14.6% |
| Answer accuracy | 27.2% | **51.5%** | 51.0% |
| Exact citations | 8.3% | 1.9% | **78.6%** |

- Better prompting nearly doubled accuracy, but the model then answered most
  unanswerable questions and rarely cited.
- Fine-tuning fixed citing and refusing. Accuracy stayed about the same: it
  changed the model's behaviour, not its reasoning.
- The trade-off: the fine-tuned model refuses more answerable questions than
  the prompted one.

## How it works

```
HotpotQA -> build_data -> data/*.jsonl -> train -> outputs/ (LoRA adapters)
                               |                        |
                               +-------> evaluate <-----+
                                            |
                                   results/*.jsonl -> metrics
```

Each training example has a question and four shuffled paragraphs.

- **Answerable (about 70%):** includes the supporting paragraphs. The target is
  the answer plus citations, such as `Chile [1][3]`.
- **Unanswerable (about 30%):** keeps at most one supporting paragraph. The
  target is `I don't know.`

Training uses 4-bit NF4 quantization and LoRA (`r=16`) for one epoch, on 3,000
examples minus those longer than 1,024 tokens.

## Requirements

- NVIDIA GPU with 8 GB of memory (tested on a GTX 1080, Windows 10)
- [uv](https://docs.astral.sh/uv/)
- About 15 GB of free disk space

PyTorch is pinned to the CUDA 12.6 build, which still supports older GPUs. For
other hardware, change the index in `pyproject.toml`.

## Setup

```bash
git clone <repository-url>
cd rag-qwen-finetuning
uv sync
```

Create a `.env` file in the project root:

```
HF_TOKEN=your_hugging_face_token
USE_HUB_KERNELS=NO
```

`USE_HUB_KERNELS=NO` avoids loading kernels that need `triton`.

## Usage

Run all commands from the project root, in this order.

**1. Build the data** (`data/train.jsonl`, `val.jsonl`, `test.jsonl`):

```bash
uv run --env-file .env python -m fine_tuning.build_data
```

**2. Train** (a few hours on a GTX 1080; adapters go to
`outputs/qwen-rag-full`):

```bash
uv run --env-file .env python -m fine_tuning.train
```

**3. Generate predictions.** Choose `base_simple`, `base_good_prompt` or
`finetuned` (the last one needs step 2):

```bash
uv run --env-file .env python -m fine_tuning.evaluate finetuned --split test
```

Add `--limit 5` for a quick check.

**4. Compute the metrics:**

```bash
uv run python -m fine_tuning.metrics results/finetuned_test.jsonl
```

**Tests** (no GPU needed):

```bash
uv run pytest
```

## Project structure

```
src/fine_tuning/
  config.py      Paths, model name and sizes
  prompts.py     System prompts
  build_data.py  Turns HotpotQA into chat examples
  model.py       Loads the 4-bit model and generates answers
  train.py       QLoRA training
  evaluate.py    Runs one experiment
  metrics.py     Refusal, accuracy and citation metrics
  io_utils.py    JSONL helpers
tests/           Tests for the data builder and metrics
```

## Limitations

- No retrieval step yet.
- Unanswerable examples are created by removing paragraphs, so in some of them
  the answer text still appears.
- Accuracy only checks that the expected answer appears in the prediction.
- One model, one training run, and a small evaluation set.

## Next steps

- Add retrieval (embeddings and a vector index) and measure recall@k.
- Reduce false refusals by tuning the share of unanswerable examples.
- Serve the model behind an API.

## Credits

- Model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0)
- Data: [HotpotQA](https://hotpotqa.github.io/) (CC BY-SA 4.0)
