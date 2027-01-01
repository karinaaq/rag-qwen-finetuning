"""Load the 4-bit Qwen model and generate answers."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from fine_tuning.config import MAX_NEW_TOKENS, MODEL_ID


class QwenModel:
    def __init__(self, model_id=MODEL_ID, adapter_path=None):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.float16,
        )
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model.eval()

    def generate(self, messages, max_new_tokens=MAX_NEW_TOKENS):
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        # Keep only the new tokens, without the prompt
        output_ids = generated_ids[0][len(inputs.input_ids[0]) :]
        return self.tokenizer.decode(output_ids, skip_special_tokens=True)
