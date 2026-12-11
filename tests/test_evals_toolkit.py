"""Tests for the eval toolkit: analysis tags, failure taxonomy, stats,
held-out suite integrity, multi-turn env, and the batched eval loop
(with a scripted fake model, so no GPU is needed)."""
import sqlite3

import pytest

from sql_env import heldout, synthetic
from sql_env.analysis import diagnose, difficulty, sql_features
from sql_env.evals import Task, run_suite, summarize
from sql_env.executor import execute_query
from sql_env.models import strip_code_fence
from sql_env.multiturn import MultiTurnSQLEnv
from sql_env.reward import EXECUTES_BONUS, shaped_reward
from sql_env.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff, pass_at_k


# --- analysis ---------------------------------------------------------------

def test_features_and_difficulty():
    assert sql_features("SELECT COUNT(*) FROM t") == {"agg"}
    assert difficulty("SELECT COUNT(*) FROM t") == "easy"
    q = "SELECT a FROM t JOIN u ON t.id = u.id WHERE x > 1 GROUP BY a HAVING COUNT(*) > 2 ORDER BY a"
    assert {"join", "where", "group_by", "having", "order_by", "agg"} <= sql_features(q)
    assert difficulty(q) == "extra"
    assert "nested" in sql_features("SELECT a FROM t WHERE b > (SELECT AVG(b) FROM t)")
    assert "set_op" in sql_features("SELECT a FROM t UNION SELECT a FROM u")


def test_keywords_inside_literals_are_ignored():
    assert "order_by" not in sql_features("SELECT a FROM t WHERE note = 'order by phone'")


@pytest.mark.parametrize(
    "pred_sql, expected",
    [
        ("SELECT name FROM students", "match"),
        ("", "empty_output"),
        ("SELEC name FROM students", "syntax_error"),
        ("SELECT nme FROM students", "schema_hallucination"),
        ("SELECT name, age FROM students", "wrong_columns"),
        ("SELECT name FROM students WHERE age > 20", "wrong_row_count"),
        ("SELECT upper(name) FROM students", "wrong_values"),
    ],
)
def test_diagnose(toy_db, pred_sql, expected):
    gold_sql = "SELECT name FROM students"
    pred = execute_query(toy_db, pred_sql)
    gold = execute_query(toy_db, gold_sql)
    reward, failure = diagnose(pred_sql, pred, gold, gold_sql)
    assert failure == expected
    assert reward == (1.0 if expected == "match" else 0.0)


def test_diagnose_wrong_order(toy_db):
    gold_sql = "SELECT name FROM students ORDER BY age"
    pred_sql = "SELECT name FROM students ORDER BY age DESC"
    _, failure = diagnose(pred_sql, execute_query(toy_db, pred_sql), execute_query(toy_db, gold_sql), gold_sql)
    assert failure == "wrong_order"


def test_shaped_reward(toy_db):
    gold_sql = "SELECT name FROM students"
    gold = execute_query(toy_db, gold_sql)
    assert shaped_reward(execute_query(toy_db, gold_sql), gold, gold_sql)[0] == 1.0
    assert shaped_reward(execute_query(toy_db, "SELECT age FROM students"), gold, gold_sql)[0] == EXECUTES_BONUS
    assert shaped_reward(execute_query(toy_db, "SELEC"), gold, gold_sql)[0] == 0.0


# --- stats ------------------------------------------------------------------

def test_pass_at_k():
    assert pass_at_k(8, 0, 1) == 0.0
    assert pass_at_k(8, 8, 1) == 1.0
    assert pass_at_k(8, 2, 1) == pytest.approx(0.25)
    assert pass_at_k(8, 1, 8) == 1.0
    assert pass_at_k(4, 1, 2) == pytest.approx(0.5)


def test_bootstrap_ci_brackets_mean():
    xs = [1.0] * 70 + [0.0] * 30
    lo, hi = bootstrap_ci(xs)
    assert lo < 0.7 < hi
    assert 0.55 < lo and hi < 0.85


def test_mcnemar_and_paired_diff():
    a = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0] * 3
    b = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0] * 3
    mc = mcnemar_exact(a, b)
    assert mc["b_only"] == 12 and mc["a_only"] == 0
    assert mc["p_value"] < 0.001
    d, (lo, hi) = paired_bootstrap_diff(a, b)
    assert d == pytest.approx(0.4) and lo > 0
    assert mcnemar_exact(a, a)["p_value"] == 1.0


# --- held-out suite ---------------------------------------------------------

def test_heldout_gold_sql_runs_and_is_not_in_training_pool():
    db = str(synthetic.get_db_path(synthetic.DB_ID))
    pool = {q for q, _ in synthetic._all_examples(sqlite3.connect(db))}
    exs = heldout.examples()
    assert len(exs) >= 40
    assert {s for s, _, _ in exs} == {"paraphrase", "novel"}
    for _, q, sql in exs:
        r = execute_query(db, sql)
        assert r.ok and r.rows, (q, r.error)
        assert q not in pool, f"held-out question leaked from training templates: {q}"


def test_heldout_splits():
    assert len(heldout.load_split("heldout")) == len(heldout.load_split("paraphrase")) + len(heldout.load_split("novel"))


# --- multi-turn env ---------------------------------------------------------

class _ListSource:
    def __init__(self, db_path):
        self.db_path = db_path

    def load_split(self, split):
        from sql_env.data import SpiderExample
        return [SpiderExample("toy", "Names of all students?", "SELECT name FROM students")]

    def get_db_path(self, db_id):
        return self.db_path


def test_multiturn_retry_then_success(toy_db):
    env = MultiTurnSQLEnv(source=_ListSource(toy_db), max_turns=3, turn_penalty=0.1)
    env.reset(0)
    obs, r, term, trunc, info = env.step("SELECT nme FROM students")
    assert not term and not trunc and r == 0.0
    assert "no such column" in obs
    obs, r, term, trunc, info = env.step("SELECT name FROM students")
    assert term and not trunc
    assert r == pytest.approx(0.9) and info["turns_used"] == 2 and info["failure"] == "match"


def test_multiturn_wrong_but_valid_answer_ends_episode_without_leaking(toy_db):
    env = MultiTurnSQLEnv(source=_ListSource(toy_db), max_turns=3)
    env.reset(0)
    obs, r, term, trunc, info = env.step("SELECT age FROM students")
    # It ran, so no retry is offered -- the agent is never told it was wrong.
    assert term and r == 0.0 and obs == ""


def test_multiturn_truncates_after_max_turns(toy_db):
    env = MultiTurnSQLEnv(source=_ListSource(toy_db), max_turns=2)
    env.reset(0)
    env.step("SELEC")
    _, r, term, trunc, info = env.step("SELEC")
    assert trunc and not term and r == 0.0 and info["failure"] == "syntax_error"


# --- batched eval loop with a scripted fake model ----------------------------

class _ScriptedModel:
    """Answers wrong (an erroring query) first, then right after feedback."""

    def generate(self, convs, n=1, temperature=0.0, seed=0):
        out = []
        for c in convs:
            if n > 1:
                out.append(["SELECT name FROM students"] * (n // 2) + ["SELECT age FROM students"] * (n - n // 2))
            elif len(c) == 2:
                out.append(["SELECT nme FROM students"])
            else:
                assert "no such column" in c[-1]["content"]
                out.append(["SELECT name FROM students"])
        return out


def test_run_suite_greedy_multiturn_and_passk(toy_db):
    tasks = [Task(0, "toy", toy_db, "Names?", "SELECT name FROM students", "obs")]
    recs = run_suite(_ScriptedModel(), tasks, max_turns=3, passk_n=4)
    r = recs[0]
    assert r.greedy_reward == 0.0 and r.greedy_failure == "schema_hallucination"
    assert r.multiturn_reward == 1.0 and r.turns_used == 2
    assert r.samples_correct == 2
    s = summarize(recs, passk_n=4)
    assert s["greedy_acc"] == 0.0 and s["multiturn_acc"] == 1.0 and s["pass@1"] == pytest.approx(0.5)


def test_strip_code_fence():
    assert strip_code_fence("```sql\nSELECT 1\n```") == "SELECT 1"
    assert strip_code_fence("Here:\n```sql\nSELECT 1\n```\nDone") == "SELECT 1"
    assert strip_code_fence("SELECT 1") == "SELECT 1"
