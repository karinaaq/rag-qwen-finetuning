from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from qwen import QwenModel

MAX_TOKENS = 1024

train = load_dataset("json", data_files="data/train.jsonl", split="train")
val = load_dataset("json", data_files="data/val.jsonl", split="train")
qwen_model = QwenModel()


def is_short(example):
    tokens = qwen_model.tokenizer.apply_chat_template(
        example["messages"], tokenize=True, return_dict=True
    )
    return len(tokens["input_ids"]) <= MAX_TOKENS


train = train.filter(is_short)
val = val.filter(is_short)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

sft_config = SFTConfig(
    output_dir="outputs/qwen-rag-full",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    gradient_checkpointing=True,
    fp16=True,
    bf16=False,
    learning_rate=2e-4,
    num_train_epochs=1,
    max_length=MAX_TOKENS,
    logging_steps=5,
    assistant_only_loss=True,
    eval_strategy="steps",
    eval_steps=50,
    per_device_eval_batch_size=1,
    save_steps=50,
)

trainer = SFTTrainer(
    model=qwen_model.model,
    args=sft_config,
    train_dataset=train,
    processing_class=qwen_model.tokenizer,
    peft_config=peft_config,
    eval_dataset=val.select(range(100)),
)

trainer.train()
trainer.save_model("outputs/qwen-rag-full")
