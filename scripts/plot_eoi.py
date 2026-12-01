"""Thesis figures with exact or inside as the main measure.

    python scripts/plot_eoi.py            # test split -> results/out_eoi/figures/

Draws the figures of the thesis Results chapter from the twelve reported
prediction files (the same set as scripts/run_metric.py) with the functions of
scripts/plot_results.py. The figures that show accuracy (overall, noise,
prominence, answer rate) use exact or inside; the stage figure and the
answer-type figure follow the correct place itself and stay on exact match.

Reads results/final_rev3/table_bootstrap_test.csv and
table_error_layers_test.csv (exact match) and
results/out_eoi/table_bootstrap_test.csv (exact or inside, made by
scripts/run_metric.py). Loads no model and makes no network call.

Added after the final run, with scripts/run_metric.py. It changes no
prediction file and no frozen code: plot_results.py is read, not edited, and
only its axis labels and one axis limit are changed in memory.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from run_metric import REPORTED_FILES  # noqa: E402

FINAL = REPO_ROOT / "results" / "final_rev3"
EOI = REPO_ROOT / "results" / "out_eoi"
OUT = EOI / "figures"

# plot_results.py with the axis labels of the measure it now shows
src = (SCRIPTS / "plot_results.py").read_text(encoding="utf-8")
for old, new in [
    ('ax.set_xlabel("Exact match, %")', 'ax.set_xlabel("Exact or inside, %")'),
    ('axes[1].set_xlabel("Exact match, %")', 'axes[1].set_xlabel("Exact or inside, %")'),
    ('"Change in exact match from no distractor, percentage points"',
     '"Change in exact or inside from no distractor, percentage points"'),
    ('"Exact match among the answered posts, %"', '"Exact or inside among the answered posts, %"'),
    ('    top = 85\n', '    top = 95\n'),
]:
    assert old in src, f"plot_results.py has changed: {old!r} not found"
    src = src.replace(old, new)
pr = type(sys)("plot_results_eoi")
pr.__file__ = str(SCRIPTS / "plot_results.py")
exec(compile(src, str(SCRIPTS / "plot_results.py"), "exec"), pr.__dict__)
plt = pr.plt

if any(f.name == "Inter" for f in font_manager.fontManager.ttflist):
    plt.rcParams.update({"font.family": "Inter"})
else:
    print("warning: font Inter is not installed; the thesis figures use Inter, "
          "so these will look different (the numbers are the same)", file=sys.stderr)

pr.PRECISION_LABEL_AT.update({
    "grounded_gemma_linking": (-7, 5, "right"), "qwen3_vl": (7, 2, "left"),
    "population_wikidata": (-7, -2, "right"), "refined": (-7, -1, "right"),
    "blink": (7, 8, "left"), "qwen3_vl_32b": (7, -3, "left"), "gemma4": (7, -8, "left"),
})


def scored_both() -> tuple[dict, dict]:
    """Scored test records with exact match, and the same with exact or inside
    in the exact fields."""
    exact = pr.load_scored("test", list(REPORTED_FILES))
    eoi = {}
    for name, recs in exact.items():
        swapped = []
        for r in recs:
            s = dict(r)
            s["exact_match"] = r["exact"]
            s["exact"] = r["exact_or_inside"]
            s["scorable_exact"] = r["scorable_inside"]
            swapped.append(s)
        eoi[name] = swapped
    return exact, eoi


def fig_overall_both(out: Path) -> None:
    """Exact or inside per configuration (bars, 95% interval) with exact match
    as a marker on each bar."""
    ex = {r["config"]: r for r in pr.read_csv(FINAL / "table_bootstrap_test.csv")}
    eo = {r["config"]: r for r in pr.read_csv(EOI / "table_bootstrap_test.csv")}
    names = pr.ordered(eo)
    ys = pr.row_positions(names)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for y, name in zip(ys, names):
        v, lo, hi = (100 * float(eo[name][k]) for k in ("exact", "lo", "hi"))
        e = 100 * float(ex[name]["exact"])
        ax.barh(y, v, height=pr.BAR_HEIGHT, color=pr.CORRECT, edgecolor="white", linewidth=1.0, zorder=2)
        ax.plot([lo, hi], [y, y], color=pr.INK, linewidth=1, solid_capstyle="butt", zorder=3)
        ax.scatter([e], [y], marker="|", s=110, color=pr.DEEP_INDIAN_YELLOW, linewidths=2.2, zorder=4)
        ax.text(max(hi, v) + 1.2, y, f"{v:.1f}", va="center", fontsize=8)
    pr.row_axes(ax, names, ys)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Exact or inside, %")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pr.CORRECT),
               Line2D([], [], color=pr.DEEP_INDIAN_YELLOW, marker="|", linestyle="none",
                      markersize=9, markeredgewidth=2.2)]
    ax.legend(handles, ["Exact or inside, with 95% interval", "Exact match"], loc="upper center",
              bbox_to_anchor=(0.4, -0.13), ncol=2, fontsize=8)
    pr.save(fig, out, "fig1_overall")


def main() -> None:
    for need in (FINAL / "table_bootstrap_test.csv", FINAL / "table_error_layers_test.csv",
                 EOI / "table_bootstrap_test.csv"):
        if not need.exists():
            raise SystemExit(f"missing {need.relative_to(REPO_ROOT)}; run scripts/run_metric.py eoi first")
    OUT.mkdir(parents=True, exist_ok=True)
    scored_exact, scored_eoi = scored_both()
    pr.SUMMARY_DIR = FINAL
    fig_overall_both(OUT)
    pr.fig_noise(scored_eoi, OUT)
    pr.fig_layers("test", OUT)                 # exact match: follows the correct place itself
    pr.fig_wrong_answers(scored_exact, OUT)    # exact match: types of non-exact answers
    pr.fig_prominence(scored_eoi, OUT)
    pr.fig_answer_precision(scored_eoi, OUT)
    print(f"figures written to {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
