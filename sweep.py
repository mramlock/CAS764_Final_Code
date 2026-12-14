"""Sensitivity sweeps for weights and thresholds (one factor at a time).

Each experiment starts from the `proposed` preset in evaluate.py and changes ONE
setting, so any change in the metrics can be attributed to that setting.
The data is loaded once and reused.

    python3 sweep.py                 # all experiments -> results/sweep_summary.md (overwritten each run)
    python3 sweep.py --only stat_weight margin

These are sensitivity checks on the test queries themselves, NOT tuning on a
held-out set: choosing the best value from this table and reporting its score
would overfit to the test queries.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import evaluate as ev

HERE = Path(__file__).parent
SWEEP_METHODS = ['fuzzy_all_fields', 'joint_stat']

# experiment name -> list of (label, overrides): a low value, the proposed value, a high value
EXPERIMENTS = {
    # (name, team, position) weights for the weighted evidence score
    'evidence_weights': [
        (f'{n:.2f}/{t:.2f}/{p:.2f}', dict(w_name=n, w_team=t, w_pos=p))
        for n, t, p in [(.25, .40, .35), (.40, .35, .25), (0.6, 0.25, 0.15)]],
    # fuzzy candidate cut-off on the name score
    'candidate_cutoff': [(f'{v:.2f}', dict(candidate_min=v)) for v in (.55, .70, .85)],
    # one acceptance threshold for all three stages
    'acceptance': [(f'{v:.2f}', dict(season_accept=v, fixture_accept=v, player_accept=v)) for v in (.65, .75, .85)],
    # one margin for all three stages; the stat guard needs weight < margin, so it is off at 0.05
    'margin': [(f'{v:.2f}', dict(season_margin=v, fixture_margin=v, player_margin=v, stat_guard=v > .06))
               for v in (.05, .10, .20)],
    # statistical weight; guard off so weights >= the 0.10 margin can be tested
    'stat_weight': [(f'{v:.2f}', dict(stat_weight=v, stat_guard=False)) for v in (0., .06, .20)],
}
METRICS = ['correct_decisions', 'decision_accuracy', 'entity_precision', 'entity_recall', 'entity_f1',
           'coverage', 'incorrect_answers', 'correct_ambiguity', 'mrr', 'mean_gold_gap', 'gold_gap_queries']


def run(only=None, queries=None, data_dir=None):
    data = ev.load_data(data_dir or HERE / 'data')
    cases = ev.load_cases(queries or HERE / 'queries' / 'evaluation_queries_56_context.csv', data)
    rows = []
    for exp, settings in EXPERIMENTS.items():
        if only and exp not in only:
            continue
        methods = ['joint_stat'] if exp == 'stat_weight' else SWEEP_METHODS
        for label, overrides in settings:
            cfg = dict(ev.PRESETS['proposed'], **overrides)
            ob = ev.outcome_breakdown(ev.evaluate(cases, data, cfg, methods))
            for _, r in ob.iterrows():
                rows.append(dict(experiment=exp, setting=label, method=r['method'], **{m: r[m] for m in METRICS}))
            print(f'{exp:17s} {label:24s} ' + '  '.join(
                f"{r['method']}={r['correct_decisions']}" for _, r in ob.iterrows()))
    return pd.DataFrame(rows)


def write_summary(df, path, n_queries=None):
    with open(path, 'w', encoding='utf-8') as out:
        n = f'{n_queries} queries' if n_queries else 'test queries'
        out.write(f'# Sensitivity sweeps ({n}, one factor at a time from the proposed preset)\n\n')
        for exp, g in df.groupby('experiment', sort=False):
            out.write(f'## {exp}\n\n')
            cols = ['setting', 'method', 'correct_decisions', 'entity_precision', 'entity_recall',
                    'entity_f1', 'coverage', 'incorrect_answers', 'mean_gold_gap']
            out.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
            for _, r in g.iterrows():
                out.write('| ' + ' | '.join(f'{r[c]:.3f}' if isinstance(r[c], float) else str(r[c]) for c in cols) + ' |\n')
            out.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='*', choices=list(EXPERIMENTS))
    p.add_argument('--out-prefix', default=str(HERE / 'results' / 'sweep'))
    p.add_argument('--queries', default=None, help='query CSV (default: the 56-query file)')
    p.add_argument('--csv', action='store_true', help='also write <prefix>_results.csv with every metric')
    a = p.parse_args()
    df = run(a.only, a.queries)
    stem = a.out_prefix
    if a.csv:
        df.to_csv(stem + '_results.csv', index=False)
    qpath = a.queries or HERE / 'queries' / 'evaluation_queries_56_context.csv'
    write_summary(df, stem + '_summary.md', len(pd.read_csv(qpath)))
    print('Saved:', stem + '_summary.md' + (' and ' + stem + '_results.csv' if a.csv else ''))


if __name__ == '__main__':
    main()
