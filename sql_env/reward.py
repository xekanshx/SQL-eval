"""Execution-match reward: run the predicted SQL and the gold SQL, compare
their result sets, and score 1.0 on a match or 0.0 otherwise.

This is the standard "execution accuracy" metric used by Spider/BIRD: it
checks results, not query text, so a differently-written but equivalent
query still scores 1.0.
"""
from __future__ import annotations

from collections import Counter

from .executor import ExecutionResult

ORDER_SENSITIVE_KEYWORD = "order by"


def _normalize_row(row: tuple) -> tuple:
    """Round floats so harmless floating-point noise doesn't break equality."""
    return tuple(round(v, 6) if isinstance(v, float) else v for v in row)


def _rows_match(pred_rows: list[tuple], gold_rows: list[tuple], order_matters: bool) -> bool:
    pred_norm = [_normalize_row(r) for r in pred_rows]
    gold_norm = [_normalize_row(r) for r in gold_rows]
    if order_matters:
        return pred_norm == gold_norm
    try:
        return Counter(pred_norm) == Counter(gold_norm)
    except TypeError:
        # Unhashable cell values (shouldn't happen for scalar SELECT results,
        # but fall back to a sorted comparison rather than crashing).
        return sorted(map(str, pred_norm)) == sorted(map(str, gold_norm))


def compute_reward(
    pred_result: ExecutionResult,
    gold_result: ExecutionResult,
    gold_sql: str,
) -> tuple[float, dict]:
    """Return ``(reward, info)``. Reward is 1.0 on an execution match, else 0.0.

    ``info`` always explains *why*, for logging/debugging: ``reason`` is one
    of ``"match"``, ``"gold_error"``, ``"execution_error"``, or ``"mismatch"``.
    """
    if not gold_result.ok:
        # The gold query itself failed to run -- a dataset/DB problem, not
        # something the policy should be penalized for.
        return 0.0, {"reason": "gold_error", "error": gold_result.error}

    if not pred_result.ok:
        return 0.0, {"reason": "execution_error", "error": pred_result.error}

    order_matters = ORDER_SENSITIVE_KEYWORD in gold_sql.lower()
    if _rows_match(pred_result.rows, gold_result.rows, order_matters):
        return 1.0, {"reason": "match"}
    return 0.0, {
        "reason": "mismatch",
        "pred_row_count": len(pred_result.rows),
        "gold_row_count": len(gold_result.rows),
    }
