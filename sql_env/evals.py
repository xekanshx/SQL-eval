"""Eval harness: run a matrix of models x suites and save per-question records.

    python -m sql_env.evals --models qwen0.5b,qwen1.5b,qwen1.5b-grpo-shop --suites shop_val,shop_heldout,spider_dev

For every (model, suite) it writes ``results/runs/<model>/<suite>.jsonl``
with one record per question, containing:

  - ``greedy``:   first-attempt prediction, scored by the env's execution-match
                  reward (Spider-style pass@1, the number RL optimizes);
  - ``multiturn``: the final prediction after up to ``max_turns`` rounds of
                  execution-error feedback (see :mod:`sql_env.multiturn`);
  - ``samples``:  (``--passk`` suites only) n sampled completions and how
                  many were correct, for pass@k.

plus tags for slicing: difficulty bucket, SQL features, failure type, and
held-out subset (paraphrase / novel). Raw records -- not just aggregates --
are kept so every number in the report can be traced back to concrete
predictions, and new slices can be computed without re-running models.

Runs are cached: an existing JSONL is skipped unless ``--force``.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import data, heldout, synthetic
from .analysis import diagnose, difficulty, sql_features
from .env import schema_text
from .executor import execute_query
from .models import LocalChatModel, ModelSpec, initial_messages
from .multiturn import FEEDBACK_TEMPLATE
from .stats import pass_at_k

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

MODELS: dict[str, ModelSpec] = {
    "qwen0.5b": ModelSpec("qwen0.5b", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    "qwen1.5b": ModelSpec("qwen1.5b", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    "qwen3b": ModelSpec("qwen3b", "Qwen/Qwen2.5-Coder-3B-Instruct"),
    "qwen1.5b-grpo-shop": ModelSpec("qwen1.5b-grpo-shop", "Qwen/Qwen2.5-Coder-1.5B-Instruct", str(ROOT / "checkpoints/grpo-shop")),
    "qwen0.5b-grpo-binary": ModelSpec("qwen0.5b-grpo-binary", "Qwen/Qwen2.5-Coder-0.5B-Instruct", str(ROOT / "checkpoints/grpo-0.5b-binary")),
    "qwen0.5b-grpo-shaped": ModelSpec("qwen0.5b-grpo-shaped", "Qwen/Qwen2.5-Coder-0.5B-Instruct", str(ROOT / "checkpoints/grpo-0.5b-shaped")),
}

# suite name -> (source module, split)
SUITES = {
    "shop_val": (synthetic, "validation"),
    "shop_heldout": (heldout, "heldout"),
    "spider_dev": (data, "validation"),
}


@dataclass
class Task:
    idx: int
    db_id: str
    db_path: str
    question: str
    gold_sql: str
    observation: str
    subset: str | None = None


@dataclass
class Record:
    idx: int
    db_id: str
    question: str
    gold_sql: str
    difficulty: str
    features: list[str]
    subset: str | None
    greedy_sql: str = ""
    greedy_reward: float = 0.0
    greedy_failure: str = ""
    multiturn_sql: str = ""
    multiturn_reward: float = 0.0
    multiturn_failure: str = ""
    turns_used: int = 1
    samples: list[str] = field(default_factory=list)
    samples_correct: int | None = None


def load_tasks(suite: str, limit: int | None = None) -> list[Task]:
    source, split = SUITES[suite]
    examples = source.load_split(split)
    if limit:
        examples = examples[:limit]
    subsets = [s for s, _, _ in heldout.examples()] if source is heldout else None
    schema_cache: dict[str, tuple[str, str]] = {}
    tasks = []
    for i, ex in enumerate(examples):
        if ex.db_id not in schema_cache:
            p = str(source.get_db_path(ex.db_id))
            schema_cache[ex.db_id] = (p, schema_text(p))
        db_path, schema = schema_cache[ex.db_id]
        obs = f"-- Database schema ({ex.db_id})\n{schema}\n\n-- Question\n{ex.question}"
        tasks.append(Task(i, ex.db_id, db_path, ex.question, ex.query, obs, subsets[i] if subsets else None))
    return tasks


def _score(task: Task, sql: str, gold_cache: dict) -> tuple[float, str, object]:
    if task.idx not in gold_cache:
        gold_cache[task.idx] = execute_query(task.db_path, task.gold_sql)
    pred = execute_query(task.db_path, sql)
    reward, failure = diagnose(sql, pred, gold_cache[task.idx], task.gold_sql)
    return reward, failure, pred


def run_suite(
    model: LocalChatModel,
    tasks: list[Task],
    max_turns: int = 3,
    turn_penalty: float = 0.0,
    passk_n: int = 0,
    temperature: float = 0.8,
) -> list[Record]:
    """Greedy + multi-turn (+ optional pass@k sampling) over ``tasks``.

    The multi-turn loop mirrors :class:`sql_env.multiturn.MultiTurnSQLEnv`
    (same feedback text, same leak-free rule: only DB errors are fed back)
    but is batched across tasks for speed. ``turn_penalty`` defaults to 0
    here because for *evaluation* we report plain accuracy after retries,
    and ``turns_used`` separately.
    """
    gold_cache: dict = {}
    recs = [
        Record(t.idx, t.db_id, t.question, t.gold_sql, difficulty(t.gold_sql), sorted(sql_features(t.gold_sql)), t.subset)
        for t in tasks
    ]
    convs = [initial_messages(t.observation) for t in tasks]
    active = list(range(len(tasks)))
    for turn in range(1, max_turns + 1):
        if not active:
            break
        outs = model.generate([convs[i] for i in active])
        still = []
        for i, (sql,) in zip(active, outs):
            reward, failure, pred = _score(tasks[i], sql, gold_cache)
            if turn == 1:
                recs[i].greedy_sql, recs[i].greedy_reward, recs[i].greedy_failure = sql, reward, failure
            recs[i].multiturn_sql, recs[i].multiturn_reward, recs[i].multiturn_failure = sql, reward, failure
            recs[i].turns_used = turn
            if not pred.ok and turn < max_turns:
                convs[i] = convs[i] + [
                    {"role": "assistant", "content": sql},
                    {"role": "user", "content": FEEDBACK_TEMPLATE.format(error=pred.error)},
                ]
                still.append(i)
        active = still
    for r in recs:
        r.multiturn_reward *= max(0.0, 1.0 - turn_penalty * (r.turns_used - 1))

    if passk_n:
        outs = model.generate([initial_messages(t.observation) for t in tasks], n=passk_n, temperature=temperature)
        for t, r, samples in zip(tasks, recs, outs):
            r.samples = samples
            r.samples_correct = sum(int(_score(t, s, gold_cache)[0] >= 1.0) for s in samples)
    return recs


def summarize(recs: list[Record], passk_n: int = 0) -> dict:
    n = len(recs)
    out = {
        "n": n,
        "greedy_acc": sum(r.greedy_reward for r in recs) / n,
        "multiturn_acc": sum(r.multiturn_reward for r in recs) / n,
        "mean_turns": sum(r.turns_used for r in recs) / n,
    }
    if passk_n and recs and recs[0].samples_correct is not None:
        for k in (1, 2, 4, 8):
            if k <= passk_n:
                out[f"pass@{k}"] = sum(pass_at_k(passk_n, r.samples_correct, k) for r in recs) / n
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the eval matrix (models x suites).")
    parser.add_argument("--models", default="qwen0.5b,qwen1.5b,qwen1.5b-grpo-shop")
    parser.add_argument("--suites", default="shop_val,shop_heldout,spider_dev")
    parser.add_argument("--passk-suites", default="shop_val,shop_heldout", help="suites to also run n-sample pass@k on")
    parser.add_argument("--passk-n", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="cap tasks per suite (smoke tests)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    suites = args.suites.split(",")
    passk_suites = set(args.passk_suites.split(",")) if args.passk_suites else set()
    task_cache = {s: load_tasks(s, args.limit) for s in suites}

    for name in args.models.split(","):
        spec = MODELS[name]
        todo = [s for s in suites if args.force or not (RESULTS_DIR / "runs" / name / f"{s}.jsonl").exists()]
        if not todo:
            print(f"[{name}] all suites cached, skipping")
            continue
        if spec.adapter and not Path(spec.adapter).exists():
            print(f"[{name}] adapter {spec.adapter} missing, skipping")
            continue
        print(f"[{name}] loading {spec.model}" + (f" + {spec.adapter}" if spec.adapter else ""))
        model = LocalChatModel(spec, batch_size=args.batch_size)
        for suite in todo:
            t0 = time.time()
            n = args.passk_n if suite in passk_suites else 0
            recs = run_suite(model, task_cache[suite], max_turns=args.max_turns, passk_n=n)
            out = RESULTS_DIR / "runs" / name / f"{suite}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(asdict(r)) + "\n")
            s = summarize(recs, n)
            print(f"[{name}] {suite}: " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items())
                  + f"  ({time.time() - t0:.0f}s)")
        model.close()


if __name__ == "__main__":
    main()
