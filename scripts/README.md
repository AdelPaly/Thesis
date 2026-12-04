# `scripts/`

The scripts on the path from raw data to reported results, in the order they
run, and two side tools: `simulate_designs.py` (exploratory) and
`check_rescore.py` (a check).

Scripts are standalone (`python scripts/<name>.py`) and resolve paths relative
to the repository root.

Setup is in the [top-level README](../README.md). How the dataset was made is
in [`../generation/README.md`](../generation/README.md).

---

## 1. Corpus for the style references

These build and clean the Bluesky dump (~380 MB, not committed) that
`generation/synthetic/build_exemplars.py` picks tone references from. Only
needed to build those references again.

| Script | Purpose |
|--------|---------|
| `fetch_bluesky_en.py` | Filters the 2.1M-post Bluesky dump down to its English entries (~1.04M rows) with `langdetect`, since the dataset has no language field. |
| `filter_adult_spam.py` | Strips solicitation spam from that dump using a two-tier vocabulary: unambiguous terms drop a post alone, ambiguous ones only alongside the "follow me / dm me / link in bio" grammar. Ordinary profanity is deliberately kept. |

## 2. The dev/test split

| Script | Purpose |
|--------|---------|
| `make_split.py` | Writes `../splits/place_split.csv` (the assignment) and `../splits/item_split.csv` (joined to item ids). Both committed. |

The unit is a **place, not an item**, so posts about the same place cannot
straddle the boundary. The side of each place comes from the dataset's own
`split` column, which `generation/reform_places.py` set when the places were
chosen (214 of 955 places are dev: 735 posts dev, 2,614 test). `make_split.py`
copies that into the two files the scorer reads; a place never changes side.
Configurations and settings are chosen on **dev**; **test is reported once**.

## 3. Inference

| Entry point | Purpose |
|--------|---------|
| `../src/runner.py` | Runs one configuration (`../configs/*.yaml`) over one dataset and writes per-item records to `../results/predictions/<config>__<dataset>.jsonl`. **Computes no metrics.** Resumable; a failed item is recorded with an `error`, never skipped. |
| `run_all.py` | Drives the runner over a set of (configuration, dataset) pairs, one at a time, logging each to `../results/logs/`. Sequential on purpose: two runners contend for the Wikidata rate limiter and clobber each other's caches. |

Every record says how it was made: `config_hash` and `code_rev`, the `models`
and decoding settings by role, `run_utc`, the `dataset_release` it was computed
on with the file's `dataset_sha256`, the `seconds` the item took and its `cost`
(LLM calls, prompt and output tokens, Wikidata requests). An LLM answer
replayed from the response cache counts as `llm_cache_hits` and has no tokens:
the cache keeps the answer, not what it cost or when it was fetched.

`configs/` is the registry — adding a file is enough to get a configuration
run. `ORDER` in `run_all.py` is an ordering preference only; anything in
`configs/` but not in `ORDER` still runs.

```bash
python src/runner.py --list
python scripts/run_all.py
```

## 4. Scoring

| Script | Purpose |
|--------|---------|
| `build_containment.py` | Fetches from Wikidata, for every wrong answer, whether it lies inside the gold place or contains it. Writes `../results/containment.csv` (committed). The only scoring step that uses the network. |
| `score.py` | Reads the prediction files and computes every metric. Loads no model and makes no network call; from `../src/` it imports only `keys.py` (standard library). |

Next to exact match the table has `ex+in` (exact or inside): the answer also
counts when it lies inside the gold place on Wikidata, such as the station a
linker found for a town. `coarser` is the share of answers that are a larger
unit containing the gold place (a prefecture for its capital); it is shown as
a share of posts and is not a kind of correct. Both read `results/containment.csv`,
which `build_containment.py` fetches from Wikidata once per new prediction
file, so scoring itself stays offline. The rule was fixed on dev on 2026-11-18,
after a first look at dev results and before any test result was scored.

```bash
python scripts/build_containment.py          # after new predictions
python scripts/score.py --split dev          # choose here
python scripts/score.py --split test         # report once
python scripts/score.py --by condition
```

## 5. Analysis

| Script | Purpose |
|--------|---------|
| `analyse.py` | Failure attribution, the grounded-selection report, paired statistics and the report tables. Subcommands `failures`, `grounding`, `tables`, `stats`, `layers`, `bins`, `all`. `bins` breaks every configuration down by condition and by each bin on the records (prominence, theme, noise kind, name ambiguity, register, scale), with a place-resampled interval on exact match. Groups configurations by the `paradigm` on their records, orders rows by the `tier` in `configs/*.yaml`, and Holm-adjusts the by-place McNemar p-values over the `COMPARISONS` family. |
| `stats.py` | Statistical primitives, all clustered by place: McNemar, Holm adjustment, cluster bootstrap, paired effect intervals. |
| `error_layers.py` | Gives every item one layer of its configuration's chain where it was lost (no mention, gold not among the candidates, wrong selection, ...). Also `analyse.py layers`. |
| `simulate_designs.py` | Exploratory: cascades, gates and fallbacks built item by item from the saved predictions of two configurations. Not part of the planned comparisons. |
| `check_rescore.py` | Re-runs scoring and analysis into a temporary folder and compares with the tables in `results/summary/`, and with a second fresh run. |
| `check_revisions.py` | The prediction files were written at more than one code revision. Prints the records per revision, the files under `src/` and `configs/` that changed between them, and (`--replay`) resolves the LLM-only replies again with the old and the current code. The findings are in `../results/REVISIONS.md`. |
| `plot_results.py` | Draws the seven figures of the results chapter from the summary tables and the predictions into `results/figures/` (PNG and PDF), with the numbers behind three of them as CSV. Needs matplotlib (`python install.py --run`). |
| `posthoc_llm_resolver.py` | Record of the resolver correction: resolves the stored answers of the first `gemma4` and `qwen3_vl` runs (`results/posthoc/original/`) again with the country the model named. Calls no model. Writes to `results/posthoc/`. |
| `posthoc_report.py` | Record of the resolver correction: scores the first runs, the country-only answers and the reported runs side by side, and tabulates how each answer was resolved or why not (declined, unreadable, not found, ambiguous). |

`gemma4` and `qwen3_vl` were run twice. The first runs took the first Wikidata
search result for the city and ignored the country the model named. The
resolver was corrected on the development split (`src/resolver.py`, prompt v2
with coordinates) and the configurations were run again. The first runs and
the comparison are in `results/posthoc/`.

An audit on 23 November then found four more faults of the same kind, in
`population_wikidata`, `retrieve_rerank`, the two LLM-only configurations and
the pool of `dense_retrieval` and `grounded_gemma`. They were corrected on the
development split and the six configurations were run once more; those are the
reported runs, and the runs before the audit are in
`results/posthoc/before_audit/`. `../results/REVISIONS.md` gives the account
of both.

In this file, 'reported runs' means the audit runs at 0389a2d. The runs reported in the thesis are the final run at 13187fe (results/final_rev3).

```bash
python scripts/posthoc_report.py --split test
python -m pytest tests/test_resolver.py      # the resolver's unit tests, no network
```

```bash
python scripts/analyse.py all --split test --out results/summary
```

Failure attribution classifies each wrong prediction by the stage where it
broke, read from recorded fields rather than inferred. Eleven levels: `error`
(a runner exception, reported separately from pipeline failures), `no_ner_span`,
`span_not_linked`, `wrong_entity`, `gold_not_retrieved`,
`wrong_candidate_selected`, `correct_candidate_not_first`, `abstained`,
`selection_violation`, `returned_nothing`, plus `no_intermediate_stages` for
architectures with no stages to attribute to (a level an architecture cannot
produce prints `n/a`, not 0.0).
Statistics pair and resample by **place**, never by item. The `stats` output
has a `p_holm` column: the Holm-adjusted by-place McNemar p over the family of
comparisons that ran (family size printed). `--out` writes the failure,
error-layer, table, statistics, bootstrap, bin and grounding tables as CSV,
with `n_boot` and `seed` (10,000 replicates, seed 20260917 unless `--boot` /
`--seed` say otherwise). The tables for the test split are committed in
`../results/summary/`.

The tables reported in the thesis are results/final_rev3 (exact match, the main measure) and results/out_eoi (exact or inside; there the column named `exact` holds exact or inside); the figures are results/out_exact_main/figures, drawn by scripts/plot_exact_main.py. Other folders in results/ hold earlier runs, kept for provenance.

Every table ends in two columns from `provenance.py`, the same on every row:
`eval_code_rev`, the git revision the table was written at (`+dirty` if
`scripts/`, `src/keys.py` or `configs/` had uncommitted changes), and
`comparisons_sha256`, the first 12 hex digits of the hash of
`configs/comparisons.yaml`. For a clean stamp, commit the code, write the
tables, then commit the tables. `check_rescore.py` does not compare these two
columns.

Two views of the same failures exist. `analyse.py failures` gives the eleven
levels above, per wrong prediction. `error_layers.py` (`analyse.py layers`)
gives every post one of fewer, coarser layers:

| Layer (`error_layers.py`) | Levels it covers (`analyse.py failures`) |
|---|---|
| `no_mention` | `no_ner_span`, `span_not_linked` |
| `gold_not_in_candidates` | `wrong_entity`, `gold_not_retrieved` |
| `wrong_selection` | `wrong_candidate_selected`, `correct_candidate_not_first` |
| `abstained` | `abstained`, `returned_nothing` |
| `wrong` | `no_intermediate_stages` (the method has no stages to look into) |

`abstained` is narrower in the first view (a grounded LLM declined although
the gold place was among its candidates) than in the second (any post with no
prediction after candidates were found).

## API keys

No script here contains a key, and the Wikidata endpoints are public. The LLM
configurations need `VSE_API_KEY`, read from a git-ignored `src/.env`
(`OPENROUTER_API_KEY` or `GOOGLE_API_KEY` if a configuration is switched to
that provider). The synthetic dataset is generated in `../generation/`, which
reads its own key.

## Environment

- **Python 3.13.3** (CPython, Windows 11 x64). `requirements.lock` (repo root)
  is the exact `pip freeze` of the environment; `requirements.txt` is the
  short list. `python install.py --run` creates `.venv` and installs the lock;
  without `--run` it installs only what scoring needs.
  The lock pins ReFinED to a git commit and `en_core_web_md` to its release
  wheel. torch is the CPU build. Scoring and analysis (`score.py`,
  `analyse.py`, `check_rescore.py`) need only PyYAML, numpy and scipy.
- **Irchel Geoparser** (`geoparser_irchel`) runs in a second venv,
  `.venv-geoparser` (or `GEOPARSER_PYTHON`), with `geoparser==0.6.1`
  (`python install.py --geoparser`, which also downloads the gazetteer). It
  needs transformers>=5, which conflicts
  with Flair, so it is not in the lock.

Large external files, none committed (sizes as on the original machine):

| What | Used by | Where it comes from | Size |
|------|---------|---------------------|------|
| BLINK models + entity encodings (`biencoder_wiki_large.*`, `crossencoder_wiki_large.*`, `all_entities_large.t7`, `entity.jsonl`) | `blink` | BLINK's `download_blink_models.sh`, into `.venv/src/blink/models` (or `BLINK_MODELS`); see the top-level README | ~30 GB |
| ReFinED `wikipedia_model` + `wikipedia_data` + `roberta-base` | `refined`, `grounded_gemma_linking` | downloaded by ReFinED on first use to `~/.cache/refined` | ~8.6 GB |
| Flair `flair/ner-large` (ner-english-large) | every config with Flair NER | Hugging Face hub, auto-download to `~/.flair` | ~6.3 GB |
| `intfloat/multilingual-e5-base` | rerank and dense retrieval (`configs/shared.yaml`) | Hugging Face hub, auto-download | ~2.2 GB |
| GeoNames gazetteer `geonames.db` | `geoparser_irchel` | built by the geoparser's gazetteer setup, in `%LOCALAPPDATA%/geoparser/gazetteers` | ~9.6 GB |
| `dguzh/geo-all-MiniLM-L6-v2`, spaCy `en_core_web_sm` | `geoparser_irchel` | Hugging Face hub / spaCy, in `.venv-geoparser` | ~0.1 GB |
| Wikidata response cache `src/.wikidata_cache/` | linkers, gazetteer, dense index | built by the runner from public Wikidata endpoints | ~1.5 GB |
| Bluesky English dump (`generation/synthetic/data/bluesky_en.jsonl`) | synthetic-data generation only | `scripts/fetch_bluesky_en.py` from the HF dataset `alpindale/two-million-bluesky-posts` | ~0.4 GB |

The LLM configurations (`gemma4`, `qwen3_vl`, `grounded_gemma`,
`grounded_gemma_linking`) call the VSE gateway (`VSE_API_KEY`) and replay from
`src/.llm_cache/` where a response is cached.
None of the above is needed to rescore: `python scripts/check_rescore.py`
reads only `results/` (the predictions, `containment.csv` and the tables it
compares against), `splits/` and `configs/`.
