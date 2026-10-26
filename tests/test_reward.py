from sql_env.executor import ExecutionResult
from sql_env.reward import compute_reward


def ok(rows, columns=None):
    return ExecutionResult(ok=True, rows=rows, columns=columns or [], error=None)


def err(message):
    return ExecutionResult(ok=False, error=message)


def test_exact_match_scores_one():
    reward, info = compute_reward(ok([(1, "a"), (2, "b")]), ok([(1, "a"), (2, "b")]), "SELECT *")
    assert reward == 1.0
    assert info["reason"] == "match"


def test_row_order_ignored_without_order_by():
    pred = ok([(2, "b"), (1, "a")])
    gold = ok([(1, "a"), (2, "b")])
    reward, info = compute_reward(pred, gold, "SELECT * FROM t")
    assert reward == 1.0


def test_row_order_enforced_with_order_by():
    pred = ok([(2, "b"), (1, "a")])
    gold = ok([(1, "a"), (2, "b")])
    reward, info = compute_reward(pred, gold, "SELECT * FROM t ORDER BY id")
    assert reward == 0.0
    assert info["reason"] == "mismatch"


def test_wrong_values_score_zero():
    reward, info = compute_reward(ok([(1, "a")]), ok([(1, "z")]), "SELECT *")
    assert reward == 0.0
    assert info["reason"] == "mismatch"


def test_duplicate_rows_matter():
    # Multiset comparison: a query returning a duplicate row isn't equal to
    # one returning it once, even though order is ignored.
    pred = ok([(1, "a"), (1, "a")])
    gold = ok([(1, "a")])
    reward, _ = compute_reward(pred, gold, "SELECT *")
    assert reward == 0.0


def test_float_rounding_noise_is_tolerated():
    pred = ok([(1.0000001,)])
    gold = ok([(1.0,)])
    reward, _ = compute_reward(pred, gold, "SELECT *")
    assert reward == 1.0


def test_prediction_error_scores_zero():
    reward, info = compute_reward(err("syntax error"), ok([(1,)]), "SELECT *")
    assert reward == 0.0
    assert info["reason"] == "execution_error"


def test_gold_error_scores_zero_not_policys_fault_but_still_zero():
    reward, info = compute_reward(ok([(1,)]), err("db missing"), "SELECT *")
    assert reward == 0.0
    assert info["reason"] == "gold_error"
