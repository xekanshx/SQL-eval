"""Build ``results/REPORT.md`` (+ charts) from the per-question eval records.

    python -m sql_env.report

Reads ``results/runs/<model>/<suite>.jsonl`` written by :mod:`sql_env.evals`
and GRPO ``trainer_state.json`` logs from ``checkpoints/``. Everything in
the report is recomputed from raw records, so the report is reproducible
and never hand-edited.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .analysis import DIFFICULTY_ORDER, FAILURE_TYPES
from .evals import RESULTS_DIR, ROOT
from .stats import bootstrap_ci, mcnemar_exact, mean, paired_bootstrap_diff, pass_at_k

MODEL_ORDER = [
    "qwen0.5b", "qwen0.5b-grpo-binary", "qwen0.5b-grpo-shaped",
    "qwen1.5b", "qwen1.5b-grpo-shop", "qwen3b",
]
SUITE_ORDER = ["shop_val", "shop_heldout", "spider_dev"]
SUITE_LABEL = {
    "shop_val": "Shop · in-distribution val",
    "shop_heldout": "Shop · hand-written held-out",
    "spider_dev": "Spider dev (cross-domain)",
}
# (baseline, candidate, why) -- the claims the report makes, each tested.
COMPARISONS = [
    ("qwen0.5b", "qwen0.5b-grpo-binary", "GRPO (binary reward) vs base, 0.5B"),
    ("qwen0.5b", "qwen0.5b-grpo-shaped", "GRPO (shaped reward) vs base, 0.5B"),
    ("qwen0.5b-grpo-binary", "qwen0.5b-grpo-shaped", "shaped vs binary reward, 0.5B"),
    ("qwen1.5b", "qwen1.5b-grpo-shop", "GRPO (binary reward) vs base, 1.5B"),
    ("qwen0.5b", "qwen1.5b", "1.5B vs 0.5B base (scale)"),
    ("qwen1.5b", "qwen0.5b-grpo-binary", "0.5B + GRPO vs 1.5B base (RL vs 3× params)"),
    ("qwen3b", "qwen1.5b-grpo-shop", "1.5B + GRPO vs 3B base (RL vs 2× params)"),
]
TRAIN_RUNS = {
    "qwen1.5b-grpo-shop": ROOT / "checkpoints/grpo-shop",
    "qwen0.5b-grpo-binary": ROOT / "checkpoints/grpo-0.5b-binary",
    "qwen0.5b-grpo-shaped": ROOT / "checkpoints/grpo-0.5b-shaped",
}

# Reference categorical palette (dataviz skill, light mode), fixed order by entity.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def load_runs() -> dict[str, dict[str, list[dict]]]:
    runs: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for f in sorted((RESULTS_DIR / "runs").glob("*/*.jsonl")):
        runs[f.parent.name][f.stem] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l]
    return runs


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def acc_cell(xs: list[float]) -> str:
    lo, hi = bootstrap_ci(xs)
    return f"**{pct(mean(xs))}** <sub>[{pct(lo)}, {pct(hi)}]</sub>"


def ordered(names) -> list[str]:
    return [m for m in MODEL_ORDER if m in names] + sorted(n for n in names if n not in MODEL_ORDER)


def color_of(model: str) -> str:
    return PALETTE[MODEL_ORDER.index(model) % len(PALETTE)] if model in MODEL_ORDER else "#999999"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_accuracy(runs, models, out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch  # noqa: F401

    suites = [s for s in SUITE_ORDER if any(s in runs[m] for m in models)]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        xs, ys, errs = [], [], []
        for i, s in enumerate(suites):
            if s not in runs[m]:
                continue
            v = [r["greedy_reward"] for r in runs[m][s]]
            lo, hi = bootstrap_ci(v)
            xs.append(i - 0.4 + width * (j + 0.5))
            ys.append(100 * mean(v))
            errs.append((100 * (mean(v) - lo), 100 * (hi - mean(v))))
        bars = ax.bar(xs, ys, width=width - 0.02, color=color_of(m), label=m, edgecolor="white", linewidth=1)
        ax.errorbar(xs, ys, yerr=list(zip(*errs)), fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=0)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, 2, f"{y:.0f}", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(range(len(suites)), [SUITE_LABEL[s] for s in suites], color=TEXT)
    ax.set_ylabel("execution accuracy, greedy (%)", color=TEXT2)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=min(len(models), 6), loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_passk(runs, models, suite: str, out: Path) -> bool:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=150)
    drew = False
    for m in models:
        recs = runs[m].get(suite)
        if not recs or recs[0].get("samples_correct") is None:
            continue
        n = len(recs[0]["samples"])
        ks = [k for k in (1, 2, 4, 8) if k <= n]
        ys = [100 * mean([pass_at_k(n, r["samples_correct"], k) for r in recs]) for k in ks]
        ax.plot(ks, ys, color=color_of(m), linewidth=2, marker="o", markersize=5, label=m)
        drew = True
    if not drew:
        plt.close(fig)
        return False
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel("k (samples, T=0.8)", color=TEXT2)
    ax.set_ylabel(f"pass@k on {suite} (%)", color=TEXT2)
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def load_train_logs() -> dict[str, list[dict]]:
    logs = {}
    for name, d in TRAIN_RUNS.items():
        states = sorted(d.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
        if states:
            logs[name] = [h for h in json.loads(states[-1].read_text())["log_history"] if "reward" in h]
    return logs


def chart_training(logs, out: Path) -> bool:
    import matplotlib.pyplot as plt

    if not logs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    for name, hist in logs.items():
        steps = [h["step"] for h in hist]
        for ax, key in zip(axes, ["reward", "frac_reward_zero_std"]):
            ys = [h.get(key, 0.0) for h in hist]
            w = 10  # moving average: per-step GRPO reward is very noisy
            smooth = [mean(ys[max(0, i - w + 1) : i + 1]) for i in range(len(ys))]
            ax.plot(steps, ys, color=color_of(name), linewidth=0.6, alpha=0.25)
            ax.plot(steps, smooth, color=color_of(name), linewidth=2, label=name)
    axes[0].set_ylabel("mean group reward (10-step avg)", color=TEXT2)
    axes[1].set_ylabel("frac. groups with zero reward std", color=TEXT2)
    for ax in axes:
        ax.set_xlabel("GRPO step", color=TEXT2)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build() -> Path:
    runs = load_runs()
    models = ordered(runs.keys())
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    L: list[str] = []
    w = L.append

    w("# SQL-RL eval report\n")
    w("_Auto-generated by `python -m sql_env.report` from the per-question records in `results/runs/`. "
      "Do not edit by hand._\n")
    w("Metric: **execution accuracy**: the predicted SQL's result rows equal the gold SQL's "
      "(multiset compare; ordered compare if gold has `ORDER BY`). This is the exact reward the RL "
      "runs optimize. Brackets are 95% bootstrap CIs (2,000 resamples).\n")

    # 1. Headline
    w("## 1. Headline results (greedy, single attempt)\n")
    chart_accuracy(runs, models, fig_dir / "accuracy.png")
    w("![accuracy](figures/accuracy.png)\n")
    suites = [s for s in SUITE_ORDER if any(s in runs[m] for m in models)]
    w("| model | " + " | ".join(f"{SUITE_LABEL[s]} (n={len(next(runs[m][s] for m in models if s in runs[m]))})" for s in suites) + " |")
    w("|---|" + "---|" * len(suites))
    for m in models:
        w(f"| `{m}` | " + " | ".join(acc_cell([r["greedy_reward"] for r in runs[m][s]]) if s in runs[m] else "–" for s in suites) + " |")
    w("")

    # 2. Paired comparisons
    w("## 2. Is the difference real? Paired tests\n")
    w("Both models answer the same questions, so differences are tested *paired*: Δ = candidate − baseline "
      "with a paired-bootstrap 95% CI, and an exact McNemar test on the discordant questions "
      "(`+` = only the candidate solved it, `−` = only the baseline did).\n")
    w("| comparison | suite | Δ acc (pts) | 95% CI | +/− | McNemar p |")
    w("|---|---|---|---|---|---|")
    for a, b, why in COMPARISONS:
        for s in suites:
            if s in runs.get(a, {}) and s in runs.get(b, {}):
                xa = [r["greedy_reward"] for r in runs[a][s]]
                xb = [r["greedy_reward"] for r in runs[b][s]]
                d, (lo, hi) = paired_bootstrap_diff(xa, xb)
                mc = mcnemar_exact(xa, xb)
                sig = " ✱" if mc["p_value"] < 0.05 else ""
                w(f"| {why} | {s} | {100 * d:+.1f}{sig} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                  f"+{mc['b_only']} / −{mc['a_only']} | {mc['p_value']:.3f} |")
    w("\n✱ = p < 0.05.\n")

    # 3. Held-out subsets
    if any("shop_heldout" in runs[m] for m in models):
        w("## 3. Memorization vs. generalization on the shop DB\n")
        w("`shop_val` is drawn from the same templates as the training set. The held-out suite was written "
          "by hand: **paraphrase** = template-covered query shapes in new wording; **novel** = query shapes "
          "the templates never produce (HAVING, subqueries, LEFT/anti-joins, date functions, CASE).\n")
        w("| model | shop_val | held-out: paraphrase | held-out: novel |")
        w("|---|---|---|---|")
        for m in models:
            hv = runs[m].get("shop_heldout")
            if not hv:
                continue
            para = [r["greedy_reward"] for r in hv if r["subset"] == "paraphrase"]
            nov = [r["greedy_reward"] for r in hv if r["subset"] == "novel"]
            val = runs[m].get("shop_val")
            w(f"| `{m}` | {acc_cell([r['greedy_reward'] for r in val]) if val else '–'} | {acc_cell(para)} | {acc_cell(nov)} |")
        w("")

    # 4. Difficulty breakdown
    if any("spider_dev" in runs[m] for m in models):
        w("## 4. Spider dev by difficulty\n")
        w("Difficulty is a transparent clause-count heuristic (`sql_env/analysis.py::difficulty`), "
          "in the spirit of Spider's buckets but not its official script.\n")
        counts = Counter(r["difficulty"] for r in next(runs[m]["spider_dev"] for m in models if "spider_dev" in runs[m]))
        w("| model | " + " | ".join(f"{d} (n={counts[d]})" for d in DIFFICULTY_ORDER) + " |")
        w("|---|" + "---|" * len(DIFFICULTY_ORDER))
        for m in models:
            recs = runs[m].get("spider_dev")
            if recs:
                w(f"| `{m}` | " + " | ".join(
                    pct(mean([r["greedy_reward"] for r in recs if r["difficulty"] == d])) for d in DIFFICULTY_ORDER) + " |")
        w("")

    # 5. Failure taxonomy
    w("## 5. Why do models fail? Failure taxonomy\n")
    w("Every wrong answer is classified (`sql_env/analysis.py::diagnose`). Shares are % of *all* questions in the suite.\n")
    for s in suites:
        present = [m for m in models if s in runs[m]]
        types = [t for t in FAILURE_TYPES if t != "match" and any(r["greedy_failure"] == t for m in present for r in runs[m][s])]
        if not types:
            continue
        w(f"**{s}**\n")
        w("| model | " + " | ".join(types) + " |")
        w("|---|" + "---|" * len(types))
        for m in present:
            c = Counter(r["greedy_failure"] for r in runs[m][s])
            n = len(runs[m][s])
            w(f"| `{m}` | " + " | ".join(pct(c[t] / n) for t in types) + " |")
        w("")

    # 6. Multi-turn
    w("## 6. Multi-turn: does execution feedback help?\n")
    w("In the multi-turn setting (`sql_env/multiturn.py`) a query that *errors* is sent back with the DB's "
      "error message, up to 3 attempts. Feedback never reveals whether a result is correct, only what a "
      "deployed system could see, so this measures self-repair, not grader leakage.\n")
    w("_retried_ = questions whose first query errored; _stuck_ = share of those where the final query is "
      "character-identical to the first, i.e. the model ignored the error message.\n")
    w("| model | suite | single-turn | multi-turn (≤3) | Δ pts | fixed by retry | retried | stuck |")
    w("|---|---|---|---|---|---|---|---|")
    for m in models:
        for s in suites:
            recs = runs[m].get(s)
            if not recs:
                continue
            g = mean([r["greedy_reward"] for r in recs])
            mt = mean([r["multiturn_reward"] for r in recs])
            fixed = sum(1 for r in recs if r["multiturn_reward"] > r["greedy_reward"])
            retried = [r for r in recs if r["turns_used"] > 1]
            stuck = mean([float(r["multiturn_sql"].strip() == r["greedy_sql"].strip()) for r in retried]) if retried else 0.0
            w(f"| `{m}` | {s} | {pct(g)} | {pct(mt)} | {100 * (mt - g):+.1f} | {fixed} | {len(retried)} | {pct(stuck)}% |")
    w("")

    # 7. pass@k
    w("## 7. pass@k: does RL add new capability or sharpen existing ones?\n")
    w("8 samples per question at T=0.8, unbiased pass@k estimator (Chen et al., 2021). If RL mainly raises "
      "pass@1 while pass@8 barely moves, it is *re-ranking* answers the base model could already sample "
      "rather than teaching new ones, a pattern widely reported for RLVR.\n")
    for s in ("shop_val", "shop_heldout"):
        if chart_passk(runs, models, s, fig_dir / f"passk_{s}.png"):
            w(f"![pass@k {s}](figures/passk_{s}.png)\n")
            w(f"| model ({s}) | pass@1 | pass@2 | pass@4 | pass@8 |")
            w("|---|---|---|---|---|")
            for m in models:
                recs = runs[m].get(s)
                if not recs or recs[0].get("samples_correct") is None:
                    continue
                n = len(recs[0]["samples"])
                w(f"| `{m}` | " + " | ".join(pct(mean([pass_at_k(n, r["samples_correct"], k) for r in recs])) for k in (1, 2, 4, 8)) + " |")
            w("")

    # 8. Training
    logs = load_train_logs()
    if chart_training(logs, fig_dir / "training.png"):
        w("## 8. Training dynamics\n")
        w("![training](figures/training.png)\n")
        w("Right panel: the fraction of GRPO groups where every sample got the same reward. Those groups "
          "have zero advantage and contribute **no gradient**. As the policy saturates on the training "
          "templates, most groups become all-correct and learning stalls. This is the motivation for the "
          "shaped-reward ablation and for harder training data.\n")
        w("| run | steps | reward (first 10 steps) | reward (last 10 steps) | zero-std groups (last 10) |")
        w("|---|---|---|---|---|")
        for name, hist in logs.items():
            w(f"| `{name}` | {hist[-1]['step']} | {mean([h['reward'] for h in hist[:10]]):.3f} | "
              f"{mean([h['reward'] for h in hist[-10:]]):.3f} | {mean([h.get('frac_reward_zero_std', 0) for h in hist[-10:]]):.2f} |")
        w("")

    # 9. Qualitative
    w("## 9. Example errors\n")
    w("A few concrete held-out failures from the strongest model, for intuition (full records in `results/runs/`).\n")
    best = max((m for m in models if "shop_heldout" in runs[m]),
               key=lambda m: mean([r["greedy_reward"] for r in runs[m]["shop_heldout"]]), default=None)
    if best:
        shown = 0
        for r in runs[best]["shop_heldout"]:
            if r["greedy_reward"] < 1 and shown < 5:
                w(f"- **Q:** {r['question']}  \n  **gold:** `{r['gold_sql']}`  \n  **`{best}`:** `{r['greedy_sql']}` → _{r['greedy_failure']}_")
                shown += 1
        w("")

    out = RESULTS_DIR / "REPORT.md"
    out.write_text("\n".join(L), encoding="utf-8")
    summary = {
        m: {s: {"n": len(runs[m][s]),
                "greedy_acc": mean([r["greedy_reward"] for r in runs[m][s]]),
                "multiturn_acc": mean([r["multiturn_reward"] for r in runs[m][s]])} for s in runs[m]}
        for m in models
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    print(f"wrote {build()}")
