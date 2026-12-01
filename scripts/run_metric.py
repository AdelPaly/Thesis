"""Run scripts/analyse.py with a chosen headline measure.

    python scripts/run_metric.py exact all --split test --out <dir>
    python scripts/run_metric.py eoi   all --split test --out results/out_eoi

The first argument is the measure, `exact` or `eoi` (exact or inside); every
other argument goes unchanged to analyse.main().

    exact  analyse.py exactly as it is.
    eoi    each scored record gets s["exact"] = s["exact_or_inside"] and
           s["scorable_exact"] = s["scorable_inside"], so every table, interval,
           McNemar test, Holm adjustment and minimum detectable effect that
           analyse.py and stats.py compute on "exact" is computed on exact or
           inside instead. The column is still named "exact" in the output.

Inputs are the twelve prediction files reported in the thesis: the nine in
results/final_rev3/ and majority_class, population_wikidata and
geoparser_irchel from results/predictions/ (the set the final analysis read).

Added after the final run of revision 3 (freeze 13187fe, results 1e5bd1e) as a
thin wrapper. It imports score.py and analyse.py without changing them, swaps
two of their functions in memory for this process only, and changes no
prediction file and no frozen code. It refuses an --out directory inside
results/final_rev3, results/summary or results/predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import score  # noqa: E402
import analyse  # noqa: E402

FINAL_DIR = REPO_ROOT / "results" / "final_rev3"
PRED_DIR = REPO_ROOT / "results" / "predictions"
FINAL_CONFIGS = ["blink", "dense_retrieval", "gemma4", "grounded_gemma", "grounded_gemma_linking",
                 "qwen3_vl_32b", "qwen3_vl", "refined", "retrieve_rerank"]
BASELINES = ["majority_class", "population_wikidata", "geoparser_irchel"]
REPORTED_FILES = ([FINAL_DIR / f"{c}__synthetic.jsonl" for c in FINAL_CONFIGS]
                  + [PRED_DIR / f"{c}__synthetic.jsonl" for c in BASELINES])
PROTECTED = [FINAL_DIR, REPO_ROOT / "results" / "summary", PRED_DIR]
MEASURES = ("exact", "eoi")


def reported_files(config=None, dataset=None, directory=None) -> list[Path]:
    """Stands in for score.find_prediction_files: the twelve reported files,
    filtered by config and dataset the same way."""
    out = []
    for path in REPORTED_FILES:
        if not path.exists():
            raise SystemExit(f"missing prediction file: {path}")
        cfg, ds = score.prediction_file_key(path)
        if (config and cfg != score.current_config_name(config)) or (dataset and ds != dataset):
            continue
        out.append(path)
    return out


def score_record_eoi(rec: dict) -> dict:
    """score.score_record, with exact or inside put in the exact fields."""
    s = _original_score_record(rec)
    s["exact"] = s["exact_or_inside"]
    s["scorable_exact"] = s["scorable_inside"]
    return s


_original_score_record = score.score_record


def _check_out(argv: list[str]) -> None:
    """Refuse an --out inside a frozen results directory."""
    for i, arg in enumerate(argv):
        value = None
        if arg == "--out" and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith("--out="):
            value = arg.split("=", 1)[1]
        if value is None:
            continue
        target = Path(value).resolve()
        for frozen in PROTECTED:
            if target == frozen or frozen in target.parents:
                raise SystemExit(f"refusing --out {value}: inside {frozen.relative_to(REPO_ROOT)}")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in MEASURES:
        raise SystemExit(f"usage: run_metric.py {{{','.join(MEASURES)}}} <analyse.py arguments>")
    measure, rest = sys.argv[1], sys.argv[2:]
    _check_out(rest)

    score.find_prediction_files = reported_files
    analyse.find_prediction_files = reported_files      # analyse imported it by name
    if measure == "eoi":
        score.score_record = score_record_eoi
        analyse.score_record = score_record_eoi          # analyse imported it by name

    print(f"measure: {measure}" + ("  (column 'exact' holds exact or inside)" if measure == "eoi" else ""))
    for path in reported_files():
        print(f"input: {path.relative_to(REPO_ROOT)}")
    sys.argv = [str(SCRIPTS / "analyse.py"), *rest]
    analyse.main()


if __name__ == "__main__":
    main()
