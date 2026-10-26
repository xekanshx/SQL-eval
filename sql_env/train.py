"""GRPO training: fine-tune an open-weight model against the same
execution-match reward the environment/benchmark use.

This is the "RL" half of the RL environment: :mod:`sql_env.env` and
:mod:`sql_env.benchmark` only *evaluate* policies (including closed-weight
ones like the Claude API baseline). Training needs a model whose weights we
can actually update, so this module loads an open-weight causal LM and
optimizes it with GRPO (Group Relative Policy Optimization) using
``trl.GRPOTrainer``. The reward function below is a thin wrapper around
:func:`sql_env.reward.compute_reward` -- the number the model is trained
against is the same number :func:`sql_env.benchmark.run_benchmark` reports,
so training progress and benchmark accuracy are directly comparable.

Usage:
    python -m sql_env.train --num-examples 200 --max-steps 60
"""
from __future__ import annotations

import argparse

from . import data
from .env import schema_text
from .executor import execute_query
from .reward import compute_reward

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given the schema and question, write a single "
    "SQLite query that answers the question. Respond with ONLY the SQL query, "
    "no explanation, no markdown code fences."
)


def build_dataset(split: str, num_examples: int | None = None):
    """Build an HF ``Dataset`` of chat-format prompts for GRPOTrainer.

    Columns: ``prompt`` (chat messages), ``db_id``, ``gold_sql``. The latter
    two are not used for generation -- TRL forwards any extra dataset
    columns straight through to the reward function (see
    ``sql_execution_reward`` below), which is how it knows which DB/gold
    query to score each completion against.
    """
    from datasets import Dataset

    examples = data.load_split(split)
    if num_examples is not None:
        examples = examples[:num_examples]

    prompts, db_ids, gold_sqls = [], [], []
    for ex in examples:
        db_path = str(data.get_db_path(ex.db_id))
        observation = (
            f"-- Database schema ({ex.db_id})\n{schema_text(db_path)}\n\n"
            f"-- Question\n{ex.question}"
        )
        prompts.append(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": observation},
            ]
        )
        db_ids.append(ex.db_id)
        gold_sqls.append(ex.query)

    return Dataset.from_dict({"prompt": prompts, "db_id": db_ids, "gold_sql": gold_sqls})


def _extract_sql(completion) -> str:
    # Conversational completions come back as a list of chat messages;
    # standard ones as plain text.
    text = completion[-1]["content"] if isinstance(completion, list) else completion
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def sql_execution_reward(prompts, completions, db_id, gold_sql, **kwargs) -> list[float]:
    """GRPOTrainer reward function: execution-match reward, one call per
    rollout batch. Signature matches what TRL calls with -- see
    ``GRPOTrainer._calculate_rewards`` for exactly what it passes.
    """
    rewards = []
    for completion, db, gold in zip(completions, db_id, gold_sql):
        sql = _extract_sql(completion)
        db_path = str(data.get_db_path(db))
        pred_result = execute_query(db_path, sql)
        gold_result = execute_query(db_path, gold)
        reward, _ = compute_reward(pred_result, gold_result, gold)
        rewards.append(reward)
    return rewards


def train(
    model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    split: str = "train",
    num_examples: int | None = 200,
    max_steps: int | None = None,
    num_train_epochs: float = 1.0,
    num_generations: int = 4,
    max_completion_length: int = 128,
    learning_rate: float = 1e-5,
    output_dir: str = "checkpoints/grpo-sql",
    use_lora: bool = True,
    logging_steps: int = 1,
) -> None:
    from trl import GRPOConfig, GRPOTrainer

    train_dataset = build_dataset(split, num_examples)

    peft_config = None
    if use_lora:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    config_kwargs = dict(
        output_dir=output_dir,
        num_generations=num_generations,
        generation_batch_size=num_generations,
        per_device_train_batch_size=num_generations,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        logging_steps=logging_steps,
        bf16=True,
        gradient_checkpointing=not use_lora,  # LoRA + grad checkpointing can be finicky together
        report_to="none",
    )
    if max_steps is not None:
        config_kwargs["max_steps"] = max_steps
    args = GRPOConfig(**config_kwargs)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=sql_execution_reward,
        args=args,
        train_dataset=train_dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output_dir)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRPO-train a model against sql_env's execution reward.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-examples", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="checkpoints/grpo-sql")
    parser.add_argument("--no-lora", action="store_true")
    args = parser.parse_args()

    train(
        model=args.model,
        split=args.split,
        num_examples=args.num_examples,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        use_lora=not args.no_lora,
    )
