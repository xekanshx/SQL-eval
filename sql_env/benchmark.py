"""Benchmarking harness: run a policy over a Spider split and report
execution accuracy, broken down by outcome.

A "policy" is any ``Callable[[str], str]`` that takes the env's observation
string (schema + question) and returns a predicted SQL query.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from .env import SQLEnv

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


PROMPT_TEMPLATE = """You are a SQLite expert. Given the schema and question below, \
write a single SQLite query that answers the question.
Respond with ONLY the SQL query, no explanation, no markdown code fences.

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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark a SQL policy on Spider's dev set.")
    parser.add_argument("--policy", choices=["gold", "empty", "claude"], default="gold")
    parser.add_argument("--num-tasks", type=int, default=20)
    parser.add_argument("--model", default="claude-sonnet-5-5")
    args = parser.parse_args()

    env = SQLEnv(split="validation")
    if args.policy == "gold":
        policy = make_gold_cheating_policy(env)
    elif args.policy == "empty":
        policy = empty_policy
    else:
        policy = make_claude_policy(model=args.model)

    result = run_benchmark(policy, num_tasks=args.num_tasks, env=env)
    print(result.summary())
