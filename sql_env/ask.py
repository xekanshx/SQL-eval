"""Interactive CLI: ask the synthetic shop DB a question in plain English
and see the generated SQL plus the actual query result.

This is the end-to-end deliverable -- the trained model from train.py,
wired up to actually answer questions, not just score them in a benchmark.

Usage:
    python -m sql_env.ask                                     # base model, no training
    python -m sql_env.ask --adapter checkpoints/grpo-shop      # the trained model
"""
from __future__ import annotations

import argparse

from . import synthetic
from .benchmark import make_local_model_policy
from .env import schema_text
from .executor import execute_query


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the shop DB a question in plain English.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA checkpoint dir, e.g. checkpoints/grpo-shop")
    args = parser.parse_args()

    db_path = str(synthetic.get_db_path(synthetic.DB_ID))
    schema = schema_text(db_path)

    print(f"Loading {args.model}" + (f" + adapter {args.adapter} ..." if args.adapter else " (base model, untrained) ..."))
    policy = make_local_model_policy(args.model, adapter_path=args.adapter)

    print(f"Database: {db_path}")
    print("Ask a question about customers/employees/products/orders (Ctrl+C or Ctrl+D to quit).\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue

        observation = f"-- Database schema ({synthetic.DB_ID})\n{schema}\n\n-- Question\n{question}"
        sql = policy(observation)
        print(f"SQL:  {sql}")

        result = execute_query(db_path, sql)
        if not result.ok:
            print(f"Error: {result.error}")
        else:
            if result.columns:
                print("  " + " | ".join(result.columns))
            for row in result.rows[:20]:
                print("  " + " | ".join(str(v) for v in row))
            if not result.rows:
                print("  (no rows)")
            if result.truncated:
                print(f"  ... truncated to {len(result.rows)} rows shown")
        print()


if __name__ == "__main__":
    main()
