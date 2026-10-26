"""Benchmarking harness: run a policy over a Spider split and report
execution accuracy, broken down by outcome.

A "policy" is any ``Callable[[str], str]`` that takes the env's observation
string (schema + question) and returns a predicted SQL query.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from .env import SQLEnv
from .prompts import SYSTEM_PROMPT

Policy = Callable[[str], str]


@dataclass
class EpisodeResult:
    task_idx: int
    db_id: str
    reward: float
    reason: str
    pred_error: str | None


@dataclass
class BenchmarkResult:
    n: int
    accuracy: float
    error_rate: float
    episodes: list[EpisodeResult] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"n={self.n}  execution_accuracy={self.accuracy:.1%}  "
            f"execution_error_rate={self.error_rate:.1%}"
        )


def run_benchmark(
    policy: Policy,
    split: str = "validation",
    task_indices: Iterable[int] | None = None,
    num_tasks: int | None = None,
    seed: int = 0,
    env: SQLEnv | None = None,
) -> BenchmarkResult:
    """Run ``policy`` over ``task_indices`` (default: all tasks, or the first
    ``num_tasks`` of them) in ``split`` and score every episode.

    Pass an existing ``env`` to reuse its already-loaded dataset/DB cache
    across multiple benchmark runs (e.g. comparing several policies).
    """
    env = env or SQLEnv(split=split, seed=seed)

    if task_indices is None:
        n_available = env.num_tasks
        task_indices = range(n_available if num_tasks is None else min(num_tasks, n_available))

    episodes: list[EpisodeResult] = []
    for idx in task_indices:
        obs, reset_info = env.reset(task_idx=idx)
        sql = policy(obs)
        _, reward, _, _, step_info = env.step(sql)
        episodes.append(
            EpisodeResult(
                task_idx=idx,
                db_id=reset_info["db_id"],
                reward=reward,
                reason=step_info["reason"],
                pred_error=step_info["pred_error"],
            )
        )

    n = len(episodes)
    accuracy = sum(e.reward for e in episodes) / n if n else 0.0
    error_rate = sum(1 for e in episodes if e.reason == "execution_error") / n if n else 0.0
    return BenchmarkResult(n=n, accuracy=accuracy, error_rate=error_rate, episodes=episodes)


# ---------------------------------------------------------------------------
# Baseline policies
# ---------------------------------------------------------------------------

def empty_policy(observation: str) -> str:
    """Always predicts an empty query (sqlite runs it as a no-op returning
    zero rows, so it registers as a mismatch rather than an execution
    error). Useful as a trivial zero-effort floor. Expected accuracy: ~0%.
    """
    return ""


def make_gold_cheating_policy(env: SQLEnv) -> Policy:
    """Returns the task's own gold SQL. Only useful to sanity-check the
    reward/executor pipeline -- expected accuracy: 100%. Reads the env's
    private ``_task`` because the gold SQL is intentionally not part of the
    observation a real policy would see.
    """

    def policy(observation: str) -> str:
        return env._require_task().gold_sql  # noqa: SLF001 -- test-only introspection

    return policy


PROMPT_TEMPLATE = SYSTEM_PROMPT + """

{observation}

SQL:"""


def make_claude_policy(model: str = "claude-sonnet-5-5", client=None) -> Policy:
    """A baseline policy backed by the Claude API.

    Requires the ``anthropic`` package and an ``ANTHROPIC_API_KEY`` in the
    environment (unless a pre-configured ``client`` is passed in).
    """
    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    def policy(observation: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(observation=observation)}],
        )
        text = resp.content[0].text.strip()
        return _strip_code_fence(text)

    return policy


def _strip_code_fence(text: str) -> str:
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]  # drop opening fence (with optional "sql" tag)
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def make_local_model_policy(
    model_name_or_path: str,
    adapter_path: str | None = None,
    max_new_tokens: int = 128,
) -> Policy:
    """A policy backed by a local/HF causal LM -- the base model
    (``adapter_path=None``) or a LoRA checkpoint produced by ``train.py``
    layered on top of its base model. This is how you measure what training
    actually changed: run this twice (once per weights) with the same env.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=torch.bfloat16, device_map="auto")
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    def policy(observation: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _strip_code_fence(text.strip())

    return policy


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark a SQL policy on a dev set.")
    parser.add_argument("--policy", choices=["gold", "empty", "claude", "local"], default="gold")
    parser.add_argument("--num-tasks", type=int, default=20)
    parser.add_argument("--model", default="claude-sonnet-5-5", help="Claude model id, or local/HF model path for --policy local")
    parser.add_argument("--adapter", default=None, help="LoRA checkpoint dir (--policy local only); omit to benchmark the base model")
    parser.add_argument("--source", choices=["spider", "synthetic"], default="spider")
    args = parser.parse_args()

    source_module = None
    if args.source == "synthetic":
        from . import synthetic as source_module

    env = SQLEnv(split="validation", source=source_module)
    if args.policy == "gold":
        policy = make_gold_cheating_policy(env)
    elif args.policy == "empty":
        policy = empty_policy
    elif args.policy == "local":
        policy = make_local_model_policy(args.model, adapter_path=args.adapter)
    else:
        policy = make_claude_policy(model=args.model)

    result = run_benchmark(policy, num_tasks=args.num_tasks, env=env)
    print(result.summary())
