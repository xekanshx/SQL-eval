"""Eval analysis helpers: tag gold SQL by structure/difficulty and classify
*why* a prediction failed.

Accuracy alone says how often a model is right; these tags say *where* and
*how* it is wrong, which is what you need to decide what to fix (prompting,
schema linking, more training data of a given shape, ...).

Difficulty here is a transparent heuristic in the spirit of Spider's
easy/medium/hard/extra buckets -- not Spider's official hardness script --
so it can be applied identically to Spider and to the synthetic shop DB.
"""
from __future__ import annotations

import re
from collections import Counter

from .executor import ExecutionResult
from .reward import _normalize_row, compute_reward

# ---------------------------------------------------------------------------
# Structural tags + difficulty
# ---------------------------------------------------------------------------

_AGG_RE = re.compile(r"\b(count|sum|avg|min|max)\s*\(")
_SET_OP_RE = re.compile(r"\b(union|intersect|except)\b")


def _normalize_sql(sql: str) -> str:
    # Drop string literals so keywords inside values ('Order by phone') don't count.
    sql = re.sub(r"'[^']*'|\"[^\"]*\"", "''", sql)
    return " ".join(sql.lower().split())


def sql_features(sql: str) -> set[str]:
    """Which SQL constructs ``sql`` uses, e.g. ``{"join", "group_by", "agg"}``."""
    s = _normalize_sql(sql)
    feats: set[str] = set()
    if " join " in f" {s} " or re.search(r"\bfrom\s+\w+(\s+(as\s+)?\w+)?\s*,\s*\w+", s):
        feats.add("join")
    if " where " in f" {s} ":
        feats.add("where")
    if "group by" in s:
        feats.add("group_by")
    if " having " in f" {s} ":
        feats.add("having")
    if "order by" in s:
        feats.add("order_by")
    if re.search(r"\blimit\b", s):
        feats.add("limit")
    if _AGG_RE.search(s):
        feats.add("agg")
    if "distinct" in s:
        feats.add("distinct")
    if re.search(r"\blike\b", s):
        feats.add("like")
    if s.count("select") > 1 and not _SET_OP_RE.search(s):
        feats.add("nested")
    if _SET_OP_RE.search(s):
        feats.add("set_op")
    return feats


def difficulty(sql: str) -> str:
    """Bucket a gold query into easy / medium / hard / extra.

    score = 1 per clause in {join, where, group_by, having, order_by, limit, like}
          + 2 per nested subquery / set operation
          + 1 if it uses more than one aggregate
    easy <= 1 < medium <= 2 < hard <= 4 < extra
    """
    feats = sql_features(sql)
    s = _normalize_sql(sql)
    score = len(feats & {"join", "where", "group_by", "having", "order_by", "limit", "like"})
    score += 2 * (max(s.count("select") - 1, 0))
    if len(_AGG_RE.findall(s)) > 1:
        score += 1
    if score <= 1:
        return "easy"
    if score <= 2:
        return "medium"
    if score <= 4:
        return "hard"
    return "extra"


DIFFICULTY_ORDER = ["easy", "medium", "hard", "extra"]

# ---------------------------------------------------------------------------
# Failure taxonomy
# ---------------------------------------------------------------------------

FAILURE_TYPES = [
    "match",
    "empty_output",          # model produced no SQL at all
    "syntax_error",          # SQL didn't parse
    "schema_hallucination",  # referenced a table/column that doesn't exist
    "other_exec_error",      # ambiguous column, misuse of aggregate, timeout, ...
    "wrong_columns",         # ran, but returned a different number of columns
    "wrong_row_count",       # right shape, wrong number of rows
    "wrong_order",           # right rows, wrong order (gold had ORDER BY)
    "wrong_values",          # right shape and row count, different values
    "gold_error",            # dataset problem: gold SQL itself failed
]


def diagnose(pred_sql: str, pred: ExecutionResult, gold: ExecutionResult, gold_sql: str) -> tuple[float, str]:
    """Return ``(reward, failure_type)`` with failure_type from FAILURE_TYPES.

    Reward is exactly :func:`sql_env.reward.compute_reward`'s, so this never
    disagrees with the RL training signal -- it only explains it.
    """
    reward, info = compute_reward(pred, gold, gold_sql)
    reason = info["reason"]
    if reason == "match":
        return reward, "match"
    if reason == "gold_error":
        return reward, "gold_error"
    if not pred_sql.strip():
        return reward, "empty_output"
    if reason == "execution_error":
        err = (pred.error or "").lower()
        if "syntax error" in err or "incomplete input" in err or "unrecognized token" in err:
            return reward, "syntax_error"
        if "no such column" in err or "no such table" in err or "no such function" in err:
            return reward, "schema_hallucination"
        return reward, "other_exec_error"
    # Executed, but rows differ.
    pred_ncols = len(pred.rows[0]) if pred.rows else len(pred.columns)
    gold_ncols = len(gold.rows[0]) if gold.rows else len(gold.columns)
    if pred_ncols != gold_ncols and (pred.rows or gold.rows):
        return reward, "wrong_columns"
    if len(pred.rows) != len(gold.rows):
        return reward, "wrong_row_count"
    pn = Counter(_normalize_row(r) for r in pred.rows)
    gn = Counter(_normalize_row(r) for r in gold.rows)
    if pn == gn:
        return reward, "wrong_order"
    return reward, "wrong_values"
