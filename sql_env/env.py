"""A Gymnasium-style, single-turn text-to-SQL environment.

Episode shape:
    obs, info   = env.reset()          # obs = question + schema text
    obs, reward, terminated, truncated, info = env.step(sql)

Each episode is exactly one question: ``step`` scores the submitted SQL
against the gold query (via :mod:`sql_env.reward`) and always ends the
episode (``terminated=True``), matching Spider/BIRD's single-shot setup.
"""
from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass

from . import data
from .executor import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, execute_query
from .analysis import diagnose
from .reward import compute_reward


@dataclass(frozen=True)
class Task:
    db_id: str
    question: str
    gold_sql: str
    db_path: str


def schema_text(db_path: str) -> str:
    """Render a CREATE-TABLE-style schema description by introspecting the DB.

    Using the live .sqlite file (rather than a separate schema file) keeps
    the observation guaranteed consistent with what ``step`` will execute
    against.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    return "\n".join(r[0] + ";" for r in rows)


class SQLEnv:
    """reset()/step() environment over one Spider split.

    Parameters
    ----------
    split: "train" or "validation" (Spider's dev set).
    seed: controls which task reset() picks when task_idx is not given.
    timeout_s / max_rows: forwarded to the query executor (see executor.py).
    """

    def __init__(
        self,
        split: str = "validation",
        seed: int | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_rows: int = DEFAULT_MAX_ROWS,
        source=None,
    ) -> None:
        """``source`` is any module/object exposing ``load_split(split)`` and
        ``get_db_path(db_id)`` -- defaults to Spider (:mod:`sql_env.data`).
        Pass :mod:`sql_env.synthetic` to run against the synthetic shop DB
        instead.
        """
        self.split = split
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.source = source or data
        self._rng = random.Random(seed)
        self._examples: list[data.SpiderExample] | None = None
        self._task: Task | None = None

    def _ensure_loaded(self) -> list[data.SpiderExample]:
        if self._examples is None:
            self._examples = self.source.load_split(self.split)
        return self._examples

    @property
    def num_tasks(self) -> int:
        return len(self._ensure_loaded())

    def reset(self, task_idx: int | None = None) -> tuple[str, dict]:
        """Start a new episode. Returns ``(observation, info)``.

        ``task_idx`` picks a specific question (use this for benchmarking so
        every policy run sees the same ordered set); omit it to sample one
        at random.
        """
        examples = self._ensure_loaded()
        idx = self._rng.randrange(len(examples)) if task_idx is None else task_idx
        ex = examples[idx]
        db_path = str(self.source.get_db_path(ex.db_id))

        self._task = Task(db_id=ex.db_id, question=ex.question, gold_sql=ex.query, db_path=db_path)
        obs = self._observation()
        info = {"task_idx": idx, "db_id": ex.db_id}
        return obs, info

    def _observation(self) -> str:
        task = self._require_task()
        return (
            f"-- Database schema ({task.db_id})\n{schema_text(task.db_path)}\n\n"
            f"-- Question\n{task.question}"
        )

    def _require_task(self) -> Task:
        if self._task is None:
            raise RuntimeError("reset() must be called before step()")
        return self._task

    def step(self, sql: str) -> tuple[str, float, bool, bool, dict]:
        """Execute ``sql`` (the policy's predicted query) and score it.

        Returns ``(observation, reward, terminated, truncated, info)``.
        Episodes are single-turn, so ``terminated`` is always True.
        """
        task = self._require_task()

        pred_result = execute_query(task.db_path, sql, self.timeout_s, self.max_rows)
        gold_result = execute_query(task.db_path, task.gold_sql, self.timeout_s, self.max_rows)
        reward, reward_info = compute_reward(pred_result, gold_result, task.gold_sql)
        _, failure = diagnose(sql, pred_result, gold_result, task.gold_sql)

        info = {
            "db_id": task.db_id,
            "gold_sql": task.gold_sql,
            "pred_error": pred_result.error,
            "failure": failure,
            **reward_info,
        }
        return self._observation(), reward, True, False, info
