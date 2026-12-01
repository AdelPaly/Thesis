# Tables with "exact or inside" as the measure

These tables were made with `scripts/run_metric.py`:

```bash
python scripts/run_metric.py eoi all --split test --out results/out_eoi
```

`run_metric.py` runs the repository's own `scripts/analyse.py` (with `score.py`
and `stats.py`, unchanged) on the twelve reported prediction files: the nine in
`results/final_rev3/` and `majority_class`, `population_wikidata` and
`geoparser_irchel` from `results/predictions/`. No evaluation was re-run and no
prediction or frozen file was changed. The script was added after the final run.

**In these tables the column `exact` holds exact or inside**, not exact match.
That also holds for everything computed from it: the bootstrap intervals, the
McNemar tests, the Holm-adjusted p-values and the minimum detectable effects in
`table_stats_test.csv`, and the failure attribution and error layers
(`table_failure_attribution_test.csv`, `table_error_layers_test.csv`), where an
answer inside the gold place now counts as correct. The column `exact_or_inside`,
where a table has it, is unchanged.

The stage analysis in the thesis (Table 9) follows exact match and comes from
`results/final_rev3/`, not from these tables.

With `exact` as the first argument, `run_metric.py` reproduces the
`analyse.py` tables in `results/final_rev3/` cell for cell, apart from the
provenance columns.
