"""Shared settings: paths, model name and data sizes."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
ADAPTER_DIR = ROOT_DIR / "outputs" / "qwen-rag-full"

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_ID = "hotpotqa/hotpot_qa"

SEED = 42
NUM_PARAGRAPHS = 4
ANSWERABLE_RATIO = 0.7
SPLIT_SIZES = {"train": 3000, "val": 300, "test": 300}

MAX_TOKENS = 1024
MAX_NEW_TOKENS = 100
