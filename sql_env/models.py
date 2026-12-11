"""Batched chat-model inference for evals.

``benchmark.make_local_model_policy`` generates one question at a time,
which is fine for an interactive demo but slow for running ~1k Spider
questions x several models x several modes. This wraps a HF causal LM (+
optional LoRA adapter) with left-padded batched generation, supporting both
greedy decoding (pass@1) and sampling ``n`` completions per prompt (pass@k).
"""
from __future__ import annotations

from dataclasses import dataclass

from .prompts import SYSTEM_PROMPT

Messages = list[dict]


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if "```" in text:
        # Take the first fenced block if the model wrapped its answer.
        parts = text.split("```")
        if len(parts) >= 3:
            block = parts[1]
            if block.lower().startswith("sql"):
                block = block[3:]
            text = block
        else:
            text = text.replace("```sql", "").replace("```", "")
    return text.strip()


def initial_messages(observation: str) -> Messages:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": observation}]


@dataclass
class ModelSpec:
    """One row of the eval matrix: a base model plus an optional LoRA adapter."""

    name: str              # short display name, used in reports / file names
    model: str             # HF id or local path
    adapter: str | None = None


class LocalChatModel:
    def __init__(self, spec: ModelSpec, batch_size: int = 16, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = spec
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(spec.model, dtype=torch.bfloat16, device_map="cuda")
        if spec.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, spec.adapter)
            model = model.merge_and_unload()  # faster inference, identical outputs
        model.eval()
        self.model = model

    def generate(self, conversations: list[Messages], n: int = 1, temperature: float = 0.0, seed: int = 0) -> list[list[str]]:
        """Return ``n`` completions (fence-stripped SQL) per conversation."""
        torch = self.torch
        outs: list[list[str]] = []
        # Shrink the batch when sampling so batch_size * n stays roughly constant.
        bs = max(1, self.batch_size // n)
        for i in range(0, len(conversations), bs):
            chunk = conversations[i : i + bs]
            texts = [
                self.tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in chunk
            ]
            enc = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
            gen_kwargs = dict(
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                num_return_sequences=n,
            )
            if temperature > 0:
                torch.manual_seed(seed + i)
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
            else:
                gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1] :]
            decoded = [strip_code_fence(t) for t in self.tokenizer.batch_decode(new, skip_special_tokens=True)]
            for j in range(len(chunk)):
                outs.append(decoded[j * n : (j + 1) * n])
        return outs

    def close(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()
