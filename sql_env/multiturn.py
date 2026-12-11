"""Multi-turn text-to-SQL environment with execution feedback.

The single-turn :class:`sql_env.env.SQLEnv` matches Spider's one-shot
protocol. Real text-to-SQL agents can *run* their query first and fix it if
the database complains. This env models that loop:

    obs, info = env.reset()
    while True:
        obs, reward, terminated, truncated, info = env.step(sql)
        if terminated or truncated: break

On each ``step`` the submitted SQL is executed against the database:
  - if it raises an error (syntax, unknown column, ...) the episode
    continues and the observation is the database error message;
  - if it runs, the episode terminates and the query is scored by the usual
    execution-match reward;
  - after ``max_turns`` failed attempts the episode is truncated (reward 0).

Design choice -- feedback must not leak the reward. The agent only ever sees
what a deployed system could see: the DB's own error text (and, optionally,
"the query returned no rows"). It never sees whether the result matches the
gold answer; otherwise the policy could search against the grader, and
"multi-turn accuracy" would measure the grader's leakiness, not the model.

Reward is ``match * (1 - turn_penalty * (turns_used - 1))`` so that, during
RL, getting it right first time is strictly preferred over needing a retry.
"""
from __future__ import annotations

from .env import SQLEnv
from .executor import execute_query
from .analysis import diagnose

FEEDBACK_TEMPLATE = (
    "Your query failed when executed against the database:\n{error}\n"
    "Fix the query. Respond with ONLY the corrected SQL query."
)
EMPTY_FEEDBACK = (
    "Your query ran but returned no rows. If that is not the correct answer, "
    "fix the query; otherwise repeat it. Respond with ONLY the SQL query."
)


class MultiTurnSQLEnv:
    """Execution-feedback wrapper around :class:`SQLEnv`'s tasks.

    Parameters
    ----------
    max_turns: attempts allowed per episode.
    turn_penalty: reward discount per extra turn used.
    feedback_on_empty: also give one retry when a query returns zero rows
        (a common symptom of a wrong literal / filter). Still leak-free: it
        reflects only the predicted query's own output.
    """

    def __init__(
        self,
        split: str = "validation",
        source=None,
        max_turns: int = 3,
        turn_penalty: float = 0.1,
        feedback_on_empty: bool = False,
        seed: int | None = None,
    ) -> None:
        self.base = SQLEnv(split=split, source=source, seed=seed)
        self.max_turns = max_turns
        self.turn_penalty = turn_penalty
        self.feedback_on_empty = feedback_on_empty
        self._turn = 0
        self._empty_retry_used = False

    @property
    def num_tasks(self) -> int:
        return self.base.num_tasks

    def reset(self, task_idx: int | None = None) -> tuple[str, dict]:
        obs, info = self.base.reset(task_idx)
        self._turn = 0
        self._empty_retry_used = False
        info["max_turns"] = self.max_turns
        return obs, info

    def step(self, sql: str) -> tuple[str, float, bool, bool, dict]:
        task = self.base._require_task()  # noqa: SLF001 -- same package
        self._turn += 1
        pred = execute_query(task.db_path, sql, self.base.timeout_s, self.base.max_rows)

        needs_retry = not pred.ok
        feedback = FEEDBACK_TEMPLATE.format(error=pred.error) if not pred.ok else None
        if pred.ok and not pred.rows and self.feedback_on_empty and not self._empty_retry_used:
            needs_retry, feedback = True, EMPTY_FEEDBACK
            self._empty_retry_used = True

        if needs_retry and self._turn < self.max_turns:
            return feedback, 0.0, False, False, {"turn": self._turn, "pred_error": pred.error}

        gold = execute_query(task.db_path, task.gold_sql, self.base.timeout_s, self.base.max_rows)
        match, failure = diagnose(sql, pred, gold, task.gold_sql)
        reward = match * max(0.0, 1.0 - self.turn_penalty * (self._turn - 1))
        truncated = needs_retry  # ran out of turns while still failing
        info = {
            "turn": self._turn,
            "turns_used": self._turn,
            "match": match,
            "failure": failure,
            "pred_error": pred.error,
            "gold_sql": task.gold_sql,
        }
        return feedback or "", reward, not truncated, truncated, info
