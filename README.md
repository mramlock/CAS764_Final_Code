# CAS 764: Resolving ambiguous soccer queries

Code for the final report. It compares three entity resolution methods on structured soccer
queries over Understat data (top five European leagues, 2021/22 to 2024/25):

| Name in the report | Name in the code | What it does |
|---|---|---|
| Exact Matching | `exact_all_fields` | Exact names after cleaning, no aliases, never abstains (takes the first record) |
| Fuzzy Matching | `fuzzy_all_fields` | Fuzzy names + aliases, team and position compared as exact strings, ambiguous only between different names |
| Joint Method (proposed) | `joint_stat` | Fuzzy names + aliases + surname check, graded team and position evidence, weighted score, statistic signal, full accept/margin rule |

All three methods receive exactly the same structured fields for every query.

This code grew out of an earlier starter version of the project (`CAS764_resolution_starter`,
not included here): its 9 Python files were merged into 4 modules.
`python3 evaluate.py --preset original` reproduces the decisions of that earlier version (55/56).

## Quick start

```bash
python3 -m pip install -r requirements.txt      # pandas, rapidfuzz
bash run_all.sh                                 # every experiment in the report (about 3 minutes)
```

`run_all.sh` runs:

1. the proposed settings on the 56 curated queries,
2. the proposed settings on the 100 generated queries,
3. the sensitivity analysis on both query sets (`sweep.py`).

Outputs go to `results/`. Each run overwrites the previous files, so `results/` always holds
the latest run. `run_all.sh` writes exactly the five files the report uses:

| File | What it holds |
|---|---|
| `proposed_outcome_breakdown.csv` | 56 curated queries: per-method decision accuracy, entity precision, recall and F1, wrong answers |
| `proposed_example_results.txt` | 56 curated queries: a readable report for every query with each method's output |
| `new100_proposed_outcome_breakdown.csv` | The same per-method totals for the 100 generated queries |
| `sweep_summary.md` | Sensitivity analysis on the 56 curated queries |
| `sweep_new100_summary.md` | Sensitivity analysis on the 100 generated queries |

Extra outputs are available on request: `evaluate.py --all-outputs` also writes per-query details
(`_details.csv`), precision/recall by query type (`_summary.csv`) and correct decisions by difficulty
(`_by_difficulty.csv`, used for the difficulty table); `sweep.py --csv` also writes every sweep metric
to `_results.csv`.

## Folder layout

```
normalize.py        text cleaning, team aliases, seasons, leagues, position words
matching.py         name and club similarity, weighted evidence, decision rule
stat_weighting.py   statistic relevance signal
evaluate.py         the three methods, resolution stages, metrics, outputs, command line
sweep.py            sensitivity analysis: low / proposed / high value for each setting
make_queries.py     how the 100 generated queries were built (not needed to run anything)
run_all.sh          runs every experiment in the report
queries/evaluation_queries_56_context.csv   56 curated queries with expected answers
queries/evaluation_queries_100.csv          100 generated queries (easy / medium / hard)
data/               the five Understat-derived record files used by the resolver
data/raw/           the season-level Understat exports the player and team records came from
results/            outputs
```

## Proposed settings (`PRESETS['proposed']` in `evaluate.py`)

| Setting | Value |
|---|---|
| Weights (name / team / position) | 0.40 / 0.35 / 0.25 |
| Candidate cut-off (name score) | 0.70 |
| Surname check threshold | 0.75 |
| Team / club minimum | 0.65 |
| Acceptance threshold τ (all stages) | 0.75 |
| Margin δ (all stages) | 0.10 |
| Minimum plausibility ρ (player in a fixture) | 0.75 |
| Statistic weight | 0.06 |
| League names | compared without spaces or underscores (`LaLiga` = `La_Liga`) |

No season is guessed: a query without a season or date that fits several seasons is ambiguous.

## Where to change things

| To change… | Go to |
|---|---|
| Weights, thresholds, margins, statistic weight | `PRESETS` in `evaluate.py`, or a flag on one run, e.g. `--w-name .5 --candidate-min .65` |
| Team nicknames | `ALIASES` and `FIXTURE_ALIASES` in `normalize.py` |
| Position words ("winger", "centre-back", …) | `position_family()` in `normalize.py` |
| Statistic relevance per position | `POSITION_RELEVANCE` in `stat_weighting.py` |
| Sensitivity values | `EXPERIMENTS` in `sweep.py` |
| The decision rule | `decide()` in `matching.py` |
| Test queries | the CSVs in `queries/`, or `--queries my_file.csv --expected-count 0` |

## Test queries

**56 curated queries** (`evaluation_queries_56_context.csv`): original presentation test queries to cover typos,
partial names, shared first names, missing seasons, wrong teams, aliases, position words and
fixtures. 
**100 generated queries** (`evaluation_queries_100.csv`): built from the data by
`make_queries.py` with templates and seed 764, using players and fixtures not in the 56. Every
expected answer comes from facts in the data, never from running a resolver. The CSV is the
test set used in the report. `make_queries.py` is included to show how it was made; it is not
needed to run the evaluation. Note: the version that generated the CSV picked position words
in an order that varied between runs, so rerunning the (now deterministic) script reproduces
97 of the 100 rows exactly and gives different position words for N021, N026 and N027.

## Data provenance

Season-level player and team records come from Understat exports (`data/raw/`), converted by
`data_adapter.py` in the earlier starter version. Fixture and per-match appearance files come
from xGTables' archive of historical Understat data (`fixture_extension.py` in the same version).

## AI assistance

Claude (Anthropic) was used as an assistant during this project. It helped implement parts of the code, including the matching methods, the evaluation and sensitivity scripts, and the generation of the 100 template-based test queries. The research idea, the problem setup, the design of the approach and the choice of methods were my own. I reviewed, ran and verified all code and results myself, and all reported numbers come from my own runs of the submitted code.
