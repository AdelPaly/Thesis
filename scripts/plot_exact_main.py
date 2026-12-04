"""Thesis figures with exact match as the main measure.

    python scripts/plot_exact_main.py     # test split -> results/out_exact_main/figures/

Draws the figures of the thesis Results chapter from the twelve reported
prediction files (the same set as scripts/run_metric.py) with the functions of
scripts/plot_results.py. Every figure shows exact match. In the overall figure
each bar has two parts: the dark part is exact match with its 95% interval, and
the light part is what exact or inside adds.

Reads results/final_rev3/table_bootstrap_test.csv and
table_error_layers_test.csv (exact match) and
results/out_eoi/table_bootstrap_test.csv (exact or inside, made by
scripts/run_metric.py; there the column named exact holds exact or inside).
Loads no model and makes no network call.

Added after the final run. It changes no prediction file and no frozen code:
plot_results.py is read, not edited, and only label positions are changed in
memory.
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
OUT = REPO_ROOT / "results" / "out_exact_main" / "figures"

# plot_results.py, loaded as a module
src = (SCRIPTS / "plot_results.py").read_text(encoding="utf-8")
pr = type(sys)("plot_results_exact_main")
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
    "blink": (-7, -9, "right"), "qwen3_vl_32b": (7, -1, "left"), "gemma4": (9, 1, "left"),
})


def fig_overall_both(out: Path) -> None:
    """Exact match per configuration as the dark part of each bar, with its 95%
    interval; the light part is what exact or inside adds."""
    ex = {r["config"]: r for r in pr.read_csv(FINAL / "table_bootstrap_test.csv")}
    eo = {r["config"]: r for r in pr.read_csv(EOI / "table_bootstrap_test.csv")}
    names = pr.ordered(ex)
    ys = pr.row_positions(names)
    inside_fill = "#B6BFAA"           # HAZEL mixed half with white
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for y, name in zip(ys, names):
        e, lo, hi = (100 * float(ex[name][k]) for k in ("exact", "lo", "hi"))
        v = 100 * float(eo[name]["exact"])
        ax.barh(y, e, height=pr.BAR_HEIGHT, color=pr.CORRECT, edgecolor="white", linewidth=1.0, zorder=2)
        ax.barh(y, v - e, left=e, height=pr.BAR_HEIGHT, color=inside_fill, edgecolor="white",
                linewidth=1.0, zorder=2)
        ax.plot([lo, hi], [y, y], color=pr.INK, linewidth=1, solid_capstyle="butt", zorder=3)
        ax.text(max(hi, v) + 1.2, y, f"{e:.1f} ({v:.1f})", va="center", fontsize=8)
    pr.row_axes(ax, names, ys)
    ax.set_xlim(0, 85)
    ax.set_xlabel("Test posts, %")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pr.CORRECT),
               plt.Rectangle((0, 0), 1, 1, color=inside_fill),
               Line2D([], [], color=pr.INK, linewidth=1)]
    ax.legend(handles, ["Exact match", "Item inside the correct place", "95% interval of exact match"],
              loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=3, fontsize=8)
    pr.save(fig, out, "fig1_overall")


def main() -> None:
    for need in (FINAL / "table_bootstrap_test.csv", FINAL / "table_error_layers_test.csv",
                 EOI / "table_bootstrap_test.csv"):
        if not need.exists():
            raise SystemExit(f"missing {need.relative_to(REPO_ROOT)}; run scripts/run_metric.py eoi first")
    OUT.mkdir(parents=True, exist_ok=True)
    scored_exact = pr.load_scored("test", list(REPORTED_FILES))
    pr.SUMMARY_DIR = FINAL
    fig_overall_both(OUT)
    pr.fig_noise(scored_exact, OUT)
    pr.fig_layers("test", OUT)                 # exact match: follows the correct place itself
    pr.fig_wrong_answers(scored_exact, OUT)    # exact match: types of non-exact answers
    pr.fig_prominence(scored_exact, OUT)
    pr.fig_answer_precision(scored_exact, OUT)
    print(f"figures written to {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
