"""Figures for the results chapter.

    python scripts/plot_results.py                  # test split -> results/figures/
    python scripts/plot_results.py --split dev --out my_figures
    python scripts/plot_results.py --predictions FILE... --summary-dir DIR --out DIR

Reads the tables in results/summary/ and the predictions in results/predictions/
(through score.py), or the files and folder given. Loads no model and makes no network call. Needs matplotlib,
which `python install.py --run` installs.

Writes each figure as PNG and PDF, and the numbers behind the three figures
that are not already a summary table as CSV next to them:

  fig1_overall              exact match per configuration, place-bootstrap interval (bars)
  fig3_noise                exact match with no, demonym and entity distractor, per kind
                            of post, 95% intervals (dot plot)
  fig3b_noise_effect        demonym minus none and entity minus none, 95% intervals (dot plot)
  fig4_error_layers         stage at which a post was lost (100% bars, LLMs alone apart)
  fig5_wrong_answers        what the returned item was, per condition (100% bars)
  fig6_prominence           exact match by place and rival prominence, per post type (dot plot)
  fig7_answer_precision     share of posts answered against precision (scatter)

The configuration x condition heatmap (fig2) is no longer drawn: its numbers are
a table in the text, and fig3_noise shows the same conditions with intervals.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from score import (attach_split, config_order, containment, find_prediction_files,  # noqa: E402
                   load_predictions, row_order, score_record)

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = REPO_ROOT / "results" / "summary"
DEFAULT_OUT = REPO_ROOT / "results" / "figures"
DATASET_PATH = REPO_ROOT / "generation" / "synthetic" / "output" / "synthetic_dataset.csv"

LABEL = {
    "majority_class": "Majority class",
    "population_wikidata": "Population baseline",
    "geoparser_irchel": "Irchel Geoparser",
    "retrieve_rerank": "Search + rerank",
    "refined": "ReFinED",
    "blink": "BLINK",
    "dense_retrieval": "Dense retrieval",
    "gemma4": "Gemma 4 (LLM only)",
    "qwen3_vl": "Qwen3-VL (LLM only)",
    "qwen3_vl_32b": "Qwen3-VL 32B (LLM only)",
    "grounded_gemma": "Gemma over dense candidates",
    "grounded_gemma_linking": "Gemma over ReFinED candidates",
}
# The palette every figure draws from.
TERRA_COTTA, CORAL, INDIAN_YELLOW, GRANDIS = "#C44B56", "#F2897B", "#F3A155", "#F5D687"
OLIVE, HAZEL, GUM_LEAF, AMETHYST = "#B9BA75", "#6C7F54", "#B3CFC3", "#A392AF"
DEEP_GUM_LEAF = "#6F9C8A"           # a darker Gum Leaf, added to the eight
DEEP_INDIAN_YELLOW = "#C9822F"      # a darker Indian Yellow, added for the second Qwen

# One colour per configuration, the same in every figure. Neighbouring colours
# are one kind of method: grey baselines, amethyst geoparser, gum leaf
# retrieval, coral and terra cotta entity linkers, yellows LLM alone, greens
# LLM over candidates. The scatter of answer rate against precision uses it;
# the other figures put one configuration per row and colour something else.
COLOUR = {
    "majority_class": "#c9c9c9",
    "population_wikidata": "#7f7f7f",
    "geoparser_irchel": AMETHYST,
    "retrieve_rerank": GUM_LEAF,
    "dense_retrieval": DEEP_GUM_LEAF,
    "refined": CORAL,
    "blink": TERRA_COTTA,
    "gemma4": GRANDIS,
    "qwen3_vl": INDIAN_YELLOW,
    "qwen3_vl_32b": DEEP_INDIAN_YELLOW,
    "grounded_gemma": OLIVE,
    "grounded_gemma_linking": HAZEL,
}
# One outcome palette for the stacked figures: green is correct, amethyst is
# no answer, and the wrong answers run
# from gum leaf through the yellows to terra cotta.
CORRECT, NO_ANSWER = HAZEL, AMETHYST
DARK_FILLS = {HAZEL, TERRA_COTTA}
BAR_HEIGHT = 0.62
CONDITIONS = ["EXPLICIT", "NOISE_EXPLICIT", "B", "NOISE_B", "A", "NOISE_A"]
CONDITION_LABEL = {"EXPLICIT": "Named", "NOISE_EXPLICIT": "Named\n+ noise", "B": "Ambiguous",
                   "NOISE_B": "Ambiguous\n+ noise", "A": "Clue only", "NOISE_A": "Clue only\n+ noise"}

INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- data

def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Shares are written as percentages with one decimal; counts stay whole."""
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([f"{v:.1f}" if isinstance(v, float) else v for v in row])


def ordered(names) -> list[str]:
    order = config_order()
    return sorted(names, key=lambda n: row_order(n, order))


def load_scored(split: str, files: list[Path] | None = None) -> dict[str, list[dict]]:
    """{configuration: scored records of the split}, each record joined to its
    dataset row (`_row`) on the post text. `files` defaults to results/predictions/."""
    dataset = {r["text"]: r for r in read_csv(DATASET_PATH)}
    records = attach_split(load_predictions(files or find_prediction_files()))
    out = defaultdict(list)
    for rec in records:
        if rec.get("split") != split:
            continue
        scored = score_record(rec)
        scored["_row"] = dataset.get(rec.get("text"), {})
        out[rec["config_name"]].append(scored)
    return out


def pct(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


ANSWER_KINDS = ["correct", "inside or containing the place", "the clue entity itself",
                "other, right country", "same-name place elsewhere", "other, wrong country",
                "no answer"]
KIND_COLOUR = dict(zip(ANSWER_KINDS, [CORRECT, GUM_LEAF, GRANDIS, INDIAN_YELLOW, CORAL, TERRA_COTTA, NO_ANSWER]))


def answer_kind(rec: dict) -> str:
    """What the returned item was, for a post that is not an exact match."""
    row, pred, gold = rec["_row"], rec.get("predicted_qid"), rec.get("place_qid")
    if rec["exact"]:
        return "correct"
    if not pred:
        return "no answer"
    if pred in [q for q in re.split(r"[|;,\s]+", row.get("clue_qids") or "") if q]:
        return "the clue entity itself"
    if row.get("rival_qid") and pred == row["rival_qid"]:
        return "same-name place elsewhere"
    if (containment() or {}).get((pred, gold)) in ("inside", "contains"):
        return "inside or containing the place"
    return "other, right country" if rec["country_correct"] else "other, wrong country"


# ---------------------------------------------------------------- figures

# Configurations of one kind sit together, with a small gap between kinds, in
# every figure that has one row per configuration.
FAMILY = {
    "majority_class": "baseline", "population_wikidata": "baseline", "geoparser_irchel": "baseline",
    "retrieve_rerank": "linking", "refined": "linking", "blink": "linking",
    "dense_retrieval": "retrieval",
    "gemma4": "llm", "qwen3_vl": "llm", "qwen3_vl_32b": "llm",
    "grounded_gemma": "grounded", "grounded_gemma_linking": "grounded",
}
FAMILY_GAP = 0.6
BAND = "#f4f4f1"                    # the faint band behind every other row
DOT_SIZE = 20


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out / name}.png / .pdf")


def row_positions(names: list[str]) -> list[float]:
    """y of each configuration, first name at the top, with a gap between kinds."""
    ys, y = [], 0.0
    for i, name in enumerate(names):
        if i and FAMILY.get(name) != FAMILY.get(names[i - 1]):
            y += FAMILY_GAP
        ys.append(y)
        y += 1.0
    top = ys[-1] if ys else 0.0
    return [top - v for v in ys]


def row_axes(ax, names: list[str], ys: list[float], labels: bool = True) -> None:
    """The common look of every chart with one row per configuration. A panel
    that shares its rows with the one on its left passes labels=False."""
    if labels:
        ax.set_yticks(ys, [LABEL[n] for n in names])
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def bands(ax, ys: list[float]) -> None:
    """A faint band behind every other row, so a row can be followed across panels."""
    for k, y in enumerate(ys):
        if k % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, linewidth=0)


def dots(ax, ys, values, keys, style, hollow=None, offsets=None) -> None:
    """One marker per key in each row, dodged vertically, with its 95% interval
    as a whisker. `values[i][key]` is (point, lo, hi). `hollow(point, lo, hi)`
    True draws the marker with a white face. `offsets[key]`, when given, sets
    each marker's vertical position in its row."""
    step = 0.26 if len(keys) == 3 else 0.2
    for y, row in zip(ys, values):
        for j, key in enumerate(keys):
            if row.get(key) is None:
                continue
            v, lo, hi = row[key]
            yy = y + (offsets[key] if offsets else ((len(keys) - 1) / 2 - j) * step)  # first on top
            colour, marker = style[key]
            ax.plot([lo, hi], [yy, yy], color=colour, linewidth=1.1, solid_capstyle="butt", zorder=3)
            face = "white" if hollow and hollow(v, lo, hi) else colour
            ax.scatter([v], [yy], s=DOT_SIZE, marker=marker, facecolor=face, edgecolor=colour,
                       linewidth=1.1, zorder=4)


def marker_handles(style, keys, labels=None):
    """Legend entries that look like the markers of `dots`."""
    from matplotlib.lines import Line2D
    labels = labels or [None] * len(keys)
    return [Line2D([], [], color=style[k][0], marker=style[k][1], linestyle="-", linewidth=1.1,
                   markersize=5.5, markerfacecolor=style[k][0], label=l) for k, l in zip(keys, labels)]


def bottom_legend(fig, handles, labels, ncol: int, y: float) -> None:
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y))


def swatches(colours) -> list:
    return [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]


def segment(ax, y: float, left: float, value: float, colour: str, min_label: float,
            height: float = BAR_HEIGHT) -> None:
    """One piece of a stacked bar, with its value when it is wide enough."""
    ax.barh(y, value, left=left, height=height, color=colour, edgecolor="white", linewidth=1.0)
    if value >= min_label:
        ax.text(left + value / 2, y, f"{value:.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if colour in DARK_FILLS else INK)


def fig_overall(split: str, out: Path) -> None:
    """Exact match per configuration with its 95% interval."""
    rows = {r["config"]: r for r in read_csv(SUMMARY_DIR / f"table_bootstrap_{split}.csv")}
    names = ordered(rows)
    ys = row_positions(names)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for y, name in zip(ys, names):
        v, lo, hi = (100 * float(rows[name][k]) for k in ("exact", "lo", "hi"))
        ax.barh(y, v, height=BAR_HEIGHT, color=CORRECT, edgecolor="white", linewidth=1.0, zorder=2)
        ax.plot([lo, hi], [y, y], color=INK, linewidth=1, solid_capstyle="butt", zorder=3)
        ax.text(max(hi, v) + 1.2, y, f"{v:.1f}", va="center", fontsize=8)
    row_axes(ax, names, ys)
    ax.set_xlim(0, 75)
    ax.set_xlabel("Exact match, %")
    save(fig, out, "fig1_overall")


NOISE_PANELS = [("EXPLICIT", "NOISE_EXPLICIT", "Named place"), ("B", "NOISE_B", "Ambiguous name"),
                ("A", "NOISE_A", "Clue only")]
DISTRACTORS = ["none", "demonym", "entity"]
DISTRACTOR_STYLE = {"none": (HAZEL, "o"), "demonym": (INDIAN_YELLOW, "s"), "entity": (TERRA_COTTA, "D")}
# Each place has one post with a distractor, of one kind only, so each kind
# covers about half the places and "no distractor" covers all of them.


def includes_zero(v: float, lo: float, hi: float) -> bool:
    """True when the interval reaches zero; an end that is zero up to rounding
    error counts as reaching it."""
    return lo <= 1e-9 and hi >= -1e-9


def noise_bootstrap(recs: list[dict], clean: str, noisy: str) -> dict:
    """Exact match with no distractor, a demonym and an entity, and the two
    differences from none, each with a 95% percentile interval from a bootstrap
    over places (the unit of stats.py, same seed and replicates). One draw of
    places serves all three groups, so the differences are paired by place."""
    import numpy as np
    from stats import DEFAULT_N_BOOT, DEFAULT_SEED, _place_of

    def group(r):
        if r["condition"] == clean:
            return 0
        if r["condition"] == noisy and r.get("noise_kind") in ("demonym", "entity"):
            return DISTRACTORS.index(r["noise_kind"])
        return None

    places, hits, posts = {}, [], []
    for r in recs:
        g = group(r)
        if g is None:
            continue
        i = places.setdefault(str(_place_of(r)), len(places))
        if i == len(hits):
            hits.append([0, 0, 0])
            posts.append([0, 0, 0])
        hits[i][g] += bool(r["exact"])
        posts[i][g] += 1
    order = sorted(places, key=str)                    # deterministic place order
    k = np.array([hits[places[p]] for p in order], dtype=float)
    n = np.array([posts[places[p]] for p in order], dtype=float)
    rng = np.random.default_rng(DEFAULT_SEED)
    draws = rng.integers(0, len(order), size=(DEFAULT_N_BOOT, len(order)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = 100 * k[draws].sum(axis=1) / n[draws].sum(axis=1)       # (n_boot, 3)
    point = 100 * k.sum(axis=0) / n.sum(axis=0)
    out = {"n": n.sum(axis=0).astype(int).tolist(), "n_places": len(order)}
    for j, d in enumerate(DISTRACTORS):
        lo, hi = np.nanpercentile(boot[:, j], [2.5, 97.5])
        out[d] = (float(point[j]), float(lo), float(hi))
    for j, d in ((1, "demonym"), (2, "entity")):
        diff = boot[:, j] - boot[:, 0]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        out[f"{d}-none"] = (float(point[j] - point[0]), float(lo), float(hi))
    return out


def fig_noise(scored: dict, out: Path) -> None:
    """Computes the numbers behind fig3_noise and fig3b_noise_effect, writes
    them as CSV and draws both figures."""
    names = ordered(scored)
    panels = {title: {name: noise_bootstrap(scored[name], clean, noisy) for name in names}
              for clean, noisy, title in NOISE_PANELS}
    diffs = ["demonym-none", "entity-none"]
    rows = []
    for clean, noisy, title in NOISE_PANELS:
        for name in names:
            b = panels[title][name]
            for j, d in enumerate(DISTRACTORS):
                rows.append([name, clean, d, b["n"][j], b["n_places"], *b[d]])
            for d in diffs:
                rows.append([name, clean, d, "", b["n_places"], *b[d]])
    write_csv(out / "data_fig3_noise.csv",
              ["config", "condition", "distractor", "n", "n_places", "exact", "lo", "hi"], rows)
    draw_noise(names, panels, out)


def draw_noise(names: list[str], panels: dict, out: Path) -> None:
    """fig3_noise: a dot plot of exact match with no distractor, a demonym and
    an entity, with 95% place-bootstrap intervals, one panel per kind of post.
    fig3b_noise_effect: demonym minus none and entity minus none, with
    intervals and a line at zero; a hollow marker's interval crosses zero."""
    shown = [n for n in names if n != "majority_class"]          # 0% everywhere
    ys = row_positions(shown)
    height = 1.3 + 0.36 * (len(shown) + 2)

    fig, axes = plt.subplots(1, 3, figsize=(6.3, height), sharey=True)
    for p, (ax, (_, _, title)) in enumerate(zip(axes, NOISE_PANELS)):
        bands(ax, ys)
        dots(ax, ys, [panels[title][n] for n in shown], DISTRACTORS, DISTRACTOR_STYLE)
        row_axes(ax, shown, ys, labels=p == 0)
        ax.set_title(title, loc="left")
        ax.set_xlim(-3, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
    axes[1].set_xlabel("Exact match, %")
    fig.tight_layout(w_pad=1.2)
    bottom_legend(fig, marker_handles(DISTRACTOR_STYLE, DISTRACTORS),
                  ["No distractor", "Demonym distractor", "Entity distractor"], 3, 0.0)
    save(fig, out, "fig3_noise")

    diffs = ["demonym-none", "entity-none"]
    style = {"demonym-none": DISTRACTOR_STYLE["demonym"], "entity-none": DISTRACTOR_STYLE["entity"]}
    span = max(max(abs(panels[t][n][d][k]) for t in panels for n in shown for d in diffs
                   for k in (1, 2)), 5)
    span = 10 * (int(span / 10) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, height - 0.2), sharey=True)
    for p, (ax, (_, _, title)) in enumerate(zip(axes, NOISE_PANELS)):
        bands(ax, ys)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
        values = []
        for n in shown:
            b = panels[title][n]
            if b["none"][0] == 0 and all(b[d][0] == 0 for d in ("demonym", "entity")):
                values.append({})                                # never correct: no effect to show
                k = shown.index(n)
                ax.text(0, ys[k], "never correct", fontsize=6.5, color=MUTED,
                        ha="center", va="center", zorder=5,
                        bbox={"facecolor": BAND if k % 2 == 0 else "white",
                              "edgecolor": "none", "pad": 1.5})
            else:
                values.append({d: b[d] for d in diffs})
        dots(ax, ys, values, diffs, style, hollow=includes_zero)
        row_axes(ax, shown, ys, labels=p == 0)
        ax.set_title(title, loc="left")
        ax.set_xlim(-span, span)
    axes[1].set_xlabel("Change in exact match from no distractor, percentage points")
    fig.tight_layout(w_pad=1.2)
    from matplotlib.lines import Line2D
    handles = marker_handles(style, diffs)
    handles.append(Line2D([], [], color=MUTED, marker="o", linestyle="-", linewidth=1.1,
                          markersize=5.5, markerfacecolor="white"))
    bottom_legend(fig, handles, ["Demonym minus none", "Entity minus none",
                                 "Hollow: interval includes 0"], 3, 0.0)
    save(fig, out, "fig3b_noise_effect")


def fig_layers(split: str, out: Path) -> None:
    """The stage at which each post was lost: configurations with stages on top,
    the LLMs alone (no intermediate stage) below."""
    # From the closest miss to the furthest: the right place was there but not
    # chosen, it was not among the candidates, nothing usable was linked. The
    # colours keep their left-to-right gradient, from pale yellow to terra cotta.
    layers = [("correct", "Correct", CORRECT),
              ("wrong_selection", "Correct place available, another chosen", GRANDIS),
              ("gold_not_in_candidates", "Correct place not among candidates", INDIAN_YELLOW),
              ("no_mention", "No usable mention or link", CORAL),
              ("wrong", "Wrong (LLM alone, no stages)", TERRA_COTTA),
              ("abstained", "Declined to answer", NO_ANSWER)]
    share = defaultdict(dict)
    for r in read_csv(SUMMARY_DIR / f"table_error_layers_{split}.csv"):
        if r["condition"] == "ALL":
            share[r["config"]][r["layer"]] = 100 * float(r["share_layer"])
    names = [n for n in ordered(share) if n != "majority_class"]   # wrong on every post
    staged = [n for n in names if FAMILY.get(n) != "llm"]
    alone = [n for n in names if FAMILY.get(n) == "llm"]
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [len(staged) + 1, len(alone)]})
    for ax, group, title in ((axes[0], staged, "With a candidate stage"),
                             (axes[1], alone, "LLM alone, no intermediate stage")):
        ys = row_positions(group)
        for y, name in zip(ys, group):
            left = 0.0
            for key, _, colour in layers:
                v = share[name].get(key, 0.0)
                if v:
                    segment(ax, y, left, v, colour, 5)
                    left += v
        row_axes(ax, group, ys)
        ax.grid(False)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left")
    axes[1].set_xlabel("Test posts, %")
    fig.tight_layout(h_pad=1.0)
    bottom_legend(fig, swatches(c for _, _, c in layers), [label for _, label, _ in layers], 2, 0.0)
    save(fig, out, "fig4_error_layers")


WRONG_ANSWER_CONFIGS = ["refined", "blink", "qwen3_vl", "grounded_gemma_linking"]


def fig_wrong_answers(scored: dict, out: Path) -> None:
    """Computes the type of each returned item per condition, writes it as CSV
    and draws fig5_wrong_answers."""
    table, grid = [], {}
    for name in WRONG_ANSWER_CONFIGS:
        grid[name] = {}
        for cond in CONDITIONS:
            recs = [r for r in scored[name] if r["condition"] == cond]
            counts = Counter(answer_kind(r) for r in recs)
            grid[name][cond] = {k: pct(counts[k], len(recs)) for k in ANSWER_KINDS}
            for k in ANSWER_KINDS:
                table.append([name, cond, k, counts[k], len(recs), pct(counts[k], len(recs))])
    write_csv(out / "data_fig5_wrong_answers.csv",
              ["config", "condition", "answer", "n", "of", "share"], table)
    draw_wrong_answers(grid, out)


def draw_wrong_answers(grid: dict, out: Path) -> None:
    """One panel per configuration, one 100% bar per condition, split by what
    the returned item was."""
    labels = ["Correct", "Inside or containing the place", "The clue entity itself",
              "Other place, right country", "Same-name place elsewhere",
              "Other place, wrong country", "No answer"]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.9), sharex=True, sharey=True)
    ys = [len(CONDITIONS) - 1 - i for i in range(len(CONDITIONS))]
    for ax, name in zip(axes.flat, WRONG_ANSWER_CONFIGS):
        for y, cond in zip(ys, CONDITIONS):
            left = 0.0
            for k in ANSWER_KINDS:
                v = grid[name][cond][k]
                if v:
                    segment(ax, y, left, v, KIND_COLOUR[k], 8, height=0.72)
                    left += v
        ax.set_yticks(ys, [CONDITION_LABEL[c].replace("\n", " ") for c in CONDITIONS])
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 100)
        ax.set_title(LABEL[name], loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Test posts of the condition, %")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    bottom_legend(fig, swatches(KIND_COLOUR[k] for k in ANSWER_KINDS), labels, 3, 0.0)
    save(fig, out, "fig5_wrong_answers")


POST_TYPE = {"EXPLICIT": "named", "NOISE_EXPLICIT": "named", "B": "ambiguous",
             "NOISE_B": "ambiguous", "A": "clue only", "NOISE_A": "clue only"}
PLACE_LEVELS = [("low_under_30", "under 30"), ("mid_30_to_99", "30\u201399"), ("high_100_plus", "100 or more")]
RIVAL_LEVELS = [("rival_leads_2x", "rival, 2x"), ("close", "close"), ("place_leads_2x", "place, 2x")]
# Each panel keeps one post type, because a named post has no clue, an
# ambiguous post adds a clue to a shared name and a clue-only post has no name.
PROMINENCE_PANELS = [
    ("Place prominence\nNamed posts", "named", "place_prominence", PLACE_LEVELS),
    ("Same-name rival\nNamed posts, no clue", "named", "rival_prominence", RIVAL_LEVELS),
    ("Same-name rival\nAmbiguous posts, with a clue", "ambiguous", "rival_prominence", RIVAL_LEVELS),
]


def fig_prominence(scored: dict[str, list[dict]], out: Path) -> None:
    """A dot plot of exact match by prominence of the place (named posts) and by
    the place against its same-name rival (named and ambiguous posts apart),
    with 95% place-bootstrap intervals."""
    from stats import cluster_bootstrap_ci, exact_rate
    shades = [(GRANDIS, "^"), (INDIAN_YELLOW, "s"), (HAZEL, "o")]
    names = [n for n in ordered(scored) if n != "majority_class"]   # 0% everywhere
    ys = row_positions(names)
    table = []
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.8 + 0.36 * (len(names) + 2)), sharey=True)
    for p, (ax, (title, post_type, field, levels)) in enumerate(zip(axes, PROMINENCE_PANELS)):
        values = []
        for name in names:
            cells = {}
            for key, _ in levels:
                recs = [r for r in scored[name] if POST_TYPE.get(r["condition"]) == post_type
                        and (r.get("_row") or {}).get(field) == key]
                ci = cluster_bootstrap_ci(recs, exact_rate)
                if ci["point"] is None or ci["lo"] is None:
                    continue
                cells[key] = (100 * ci["point"], 100 * ci["lo"], 100 * ci["hi"])
                table.append([name, post_type, field, key, len(recs), ci.get("n_places"),
                              cells[key][0], cells[key][1], cells[key][2]])
            values.append(cells)
        style = {k: shades[j] for j, (k, _) in enumerate(levels)}
        bands(ax, ys)
        dots(ax, ys, values, [k for k, _ in levels], style)
        row_axes(ax, names, ys, labels=p == 0)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlim(-3, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Exact match, %")
    fig.tight_layout(w_pad=1.4, rect=(0, 0.07, 1, 1))
    place_style = {k: shades[j] for j, (k, _) in enumerate(PLACE_LEVELS)}
    rival_style = {k: shades[j] for j, (k, _) in enumerate(RIVAL_LEVELS)}
    for axs, st, lv, legend_title in ((axes[:1], place_style, PLACE_LEVELS, "Wikipedia language editions"),
                                      (axes[1:], rival_style, RIVAL_LEVELS, "The more prominent of the two")):
        left = axs[0].get_position().x0
        right = axs[-1].get_position().x1
        fig.legend(handles=marker_handles(st, [k for k, _ in lv], [l for _, l in lv]),
                   title=legend_title, loc="lower center", bbox_to_anchor=((left + right) / 2, 0.0),
                   ncol=3, fontsize=7.5, title_fontsize=7.5,
                   handlelength=1.4, handletextpad=0.4, columnspacing=0.9, frameon=False)
    save(fig, out, "fig6_prominence")
    write_csv(out / "data_fig6_prominence.csv",
              ["config", "post_type", "field", "level", "n_posts", "n_places", "exact", "lo", "hi"], table)


# Where each label sits relative to its point, in points (dx, dy, alignment);
# set by hand so that no two labels overlap.
PRECISION_LABEL_AT = {
    "grounded_gemma_linking": (-6, 4, "right"), "qwen3_vl": (6, 2, "left"),
    "population_wikidata": (-6, -3, "right"), "qwen3_vl_32b": (6, 1, "left"),
    "refined": (-6, 0, "right"), "gemma4": (6, 2, "left"), "blink": (6, -5, "left"),
    "grounded_gemma": (-6, 0, "right"), "geoparser_irchel": (6, 0, "left"),
    "retrieve_rerank": (-6, 0, "right"), "dense_retrieval": (-6, 0, "right"),
}


def fig_answer_precision(scored: dict, out: Path) -> None:
    """Computes the share of posts answered and the precision of the answers,
    writes them as CSV and draws fig7_answer_precision."""
    table = []
    for name in (n for n in ordered(scored) if n != "majority_class"):
        recs = scored[name]
        answered = [r for r in recs if r.get("predicted_qid")]
        table.append([name, len(recs), pct(len(answered), len(recs)),
                      pct(sum(r["exact"] for r in answered), len(answered)),
                      pct(sum(r["exact"] for r in recs), len(recs))])
    write_csv(out / "data_fig7_answer_precision.csv",
              ["config", "n", "answered", "precision_when_answered", "exact"], table)
    draw_answer_precision(table, out)


def draw_answer_precision(table: list[list], out: Path) -> None:
    """Share of posts answered against exact match among the answered posts,
    one point per configuration. The grey curves join the points with the same
    exact match over all posts (answered share x precision)."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    top = 85
    xs = np.linspace(1, 100, 400)
    for overall in (20, 40, 60):
        ys = 100 * overall / xs
        keep = ys <= top
        ax.plot(xs[keep], ys[keep], color="#bdbdbd", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(100 * overall / (top - 2) + 1.5, top - 2, f"{overall}% of all posts right",
                fontsize=7, color=MUTED, va="center", ha="left")
    for name, _, answered, precision, _ in table:
        ax.scatter([answered], [precision], s=36, color=COLOUR[name], edgecolor=INK,
                   linewidth=0.6, zorder=3, clip_on=False)
        dx, dy, ha = PRECISION_LABEL_AT.get(name, (6, 0, "left"))
        ax.annotate(LABEL[name], (answered, precision), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=INK,
                    annotation_clip=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, top)
    ax.set_xlabel("Test posts answered, %")
    ax.set_ylabel("Exact match among the answered posts, %")
    ax.grid(True)
    save(fig, out, "fig7_answer_precision")


def main() -> None:
    global SUMMARY_DIR
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--predictions", nargs="+", type=Path,
                   help="prediction files to plot (default: results/predictions/)")
    p.add_argument("--summary-dir", type=Path, default=SUMMARY_DIR,
                   help="where the summary tables are read (default: results/summary/)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR = args.summary_dir

    scored = load_scored(args.split, args.predictions)
    fig_overall(args.split, out)
    fig_noise(scored, out)
    fig_layers(args.split, out)
    fig_wrong_answers(scored, out)
    fig_prominence(scored, out)
    fig_answer_precision(scored, out)


if __name__ == "__main__":
    main()
