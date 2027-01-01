"""Fine-tune Qwen with QLoRA on the prepared RAG examples.

Usage: python -m fine_tuning.train
"""

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from fine_tuning.config import ADAPTER_DIR, DATA_DIR, MAX_TOKENS
from fine_tuning.model import QwenModel

NUM_EVAL_EXAMPLES = 100


def load_split(name, tokenizer):
    """Load one split, dropping examples too long to fit in memory."""

    def is_short(example):
        tokens = tokenizer.apply_chat_template(
            example["messages"], tokenize=True, return_dict=True
        )
        return len(tokens["input_ids"]) <= MAX_TOKENS

    path = str(DATA_DIR / f"{name}.jsonl")
    return load_dataset("json", data_files=path, split="train").filter(is_short)


def lora_config():
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def training_config():
    # Settings chosen for an 8 GB GTX 1080 (no bfloat16 support)
    return SFTConfig(
        output_dir=str(ADAPTER_DIR),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        fp16=True,
        bf16=False,
        learning_rate=2e-4,
        num_train_epochs=1,
        max_length=MAX_TOKENS,
        assistant_only_loss=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        per_device_eval_batch_size=1,
        save_steps=50,
    )


def build_trainer():
    qwen = QwenModel()
    val = load_split("val", qwen.tokenizer)
    return SFTTrainer(
        model=qwen.model,
        args=training_config(),
        train_dataset=load_split("train", qwen.tokenizer),
        eval_dataset=val.select(range(NUM_EVAL_EXAMPLES)),
        processing_class=qwen.tokenizer,
        peft_config=lora_config(),
    )


def main():
    trainer = build_trainer()
    trainer.train()
    trainer.save_model(str(ADAPTER_DIR))


if __name__ == "__main__":
    main()
