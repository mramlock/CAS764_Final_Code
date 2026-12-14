"""CAS 764: three-method entity resolution evaluation on structured soccer queries.

Methods (every method receives the SAME structured query fields):
  exact_all_fields  Exact Matching: exact normalized names, no aliases, never abstains
  fuzzy_all_fields  Fuzzy Matching: fuzzy names + aliases, abstains only between different names
  joint_stat        Joint Method (proposed): fuzzy + aliases + surname guard + semantic positions
                    + weighted evidence + full abstention + weak statistical relevance
                    (S' = 0.94 S + 0.06 R, R = relevance of the player's position to the stat)

Presets:
  original  reproduces results_four_56 from CAS764_resolution_starter
            (team bonus S = 0.70 name + 0.30, candidate cut-off 0.55)
  proposed  (default) weighted evidence S = 0.40 name + 0.35 team + 0.25 position
            over the supplied attributes, candidate cut-off 0.70; league names are
            compared without spaces/underscores, so 'LaLiga' == 'La_Liga'

Usage:
  python3 evaluate.py                       # proposed preset, writes results/proposed_*
  python3 evaluate.py --preset original     # reproduces the 55/56 run, writes results/original_*

The query text is display-only: no natural-language parser is evaluated.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from normalize import norm, canon_team, normalized_club, league_key, position_family
from matching import (score_name, strong_full_name_identity, club_score, combine_evidence,
                      decide, decide_name_only)
from stat_weighting import infer_stat, position_index, adjust_candidates

HERE = Path(__file__).parent

METHODS = {
    'exact_all_fields': dict(name_mode='exact', context=True, temporal=True, abstain=False),
    'fuzzy_all_fields': dict(name_mode='fuzzy_max', context=True, temporal=True, abstain=False,
                             name_only_ambiguity=True),
    'joint_stat': dict(name_mode='fuzzy_max', context=True, temporal=True, abstain=True,
                       surname_guard=True, interpret_roles=True, use_stats=True),
}

COMMON = dict(
    stat_weight=.06, stat_guard=True, club_min=.65, surname_threshold=.75,
    season_accept=.74, season_margin=.10, fixture_accept=.83, fixture_margin=.08,
    player_accept=.80, player_margin=.08, player_min_plausible=.75,
    loose_league=False,
)
PRESETS = {
    'original': dict(COMMON, scoring='original', name_weight=.70, candidate_min=.55,
                     w_name=.40, w_team=.35, w_pos=.25),
    'proposed': dict(COMMON, scoring='weighted', name_weight=.70, candidate_min=.70, loose_league=True,
                     w_name=.40, w_team=.35, w_pos=.25,
                     season_accept=.75, fixture_accept=.75, player_accept=.75,
                     season_margin=.10, fixture_margin=.10, player_margin=.10),
}


# =============================================================== data
def load_data(data_dir):
    d = Path(data_dir)
    players = pd.read_csv(d / 'player_records.csv', dtype={'record_id': str}).fillna('')
    teams = pd.read_csv(d / 'team_records.csv', dtype={'record_id': str}).fillna('')
    for frame in (players, teams):
        frame['record_id'] = frame['record_id'].astype(str)
    fixtures = pd.read_csv(d / 'match_records.csv', dtype={'record_id': str})
    apps = pd.read_csv(d / 'match_appearances.csv', dtype={'fixture_id': str, 'player_id': str})
    rosters = pd.read_csv(d / 'match_players.csv', dtype={'player_id': str})
    data = dict(players=players, teams=teams, fixtures_df=fixtures, apps_df=apps, rosters_df=rosters)
    data['player_rows'] = players.to_dict('records')
    data['team_rows'] = teams.to_dict('records')
    data['fixtures'] = fixtures.to_dict('records')
    by_fix = defaultdict(list)
    for r in apps.to_dict('records'):
        by_fix[(str(r['fixture_id']), r['league'], r['season'])].append(r)
    data['apps'] = by_fix
    data['rosters'] = {(r['league'], r['season'], str(r['player_id'])): r['player']
                       for r in rosters.to_dict('records')}
    data['known_clubs'] = {normalized_club(n) for r in data['fixtures'] for n in (r['home'], r['away'])}
    data['known_teams'] = {canon_team(t) for t in players['team']} | {canon_team(t) for t in teams['team']}
    data['role_index'] = position_index(players)
    return data


def load_cases(path, data):
    """Read all queries; every resolved gold selector must match exactly one record."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    fields_ = ('player', 'team', 'team1', 'team2', 'season', 'date', 'venue', 'league', 'position')
    if raw['query_id'].duplicated().any():
        raise ValueError('query_id values must be unique')
    roster_name = {(str(r['league']), str(r['season']), str(r['player_id'])): str(r['player'])
                   for r in data['rosters_df'].to_dict('records') if pd.notna(r.get('player'))}
    app_rows = data['apps_df'].to_dict('records')
    cases = []
    for row in raw.to_dict('records'):
        qid, task, gold = str(row['query_id']), row['task'], row['expected_decision']
        if task not in ('season_player', 'season_team', 'match', 'player'):
            raise ValueError(f'Query {qid}: unknown task {task!r}')
        if gold not in ('resolved', 'ambiguous', 'no_match'):
            raise ValueError(f'Query {qid}: bad expected_decision {gold!r}')
        fields = {k: row[k] for k in fields_ if row[k].strip()}
        case = dict(query_id=qid, category=row['category'], task=task, query=row['query'],
                    fields=fields, gold=gold, gold_record_id='', gold_row=None,
                    expected_stats=None, expected_stage=row['expected_stage'],
                    difficulty=row.get('difficulty', ''),
                    entity='team' if task == 'season_team' else 'player')
        if gold == 'resolved':
            if task.startswith('season_'):
                rows = data['player_rows'] if task == 'season_player' else data['team_rows']
                m = [r for r in rows if str(r['season']) == row['gold_season']
                     and canon_team(r['team']) == canon_team(row['gold_team'])
                     and (task == 'season_team' or norm(r['player']) == norm(row['gold_player']))]
                if len(m) != 1:
                    raise ValueError(f'Query {qid}: expected one gold record, found {len(m)}')
                case['gold_row'], case['gold_record_id'] = m[0], str(m[0]['record_id'])
            else:
                m = [r for r in data['fixtures']
                     if normalized_club(r['home']) == normalized_club(row['gold_home'])
                     and normalized_club(r['away']) == normalized_club(row['gold_away'])
                     and str(r['date'])[:10] == row['gold_date']
                     and (not row['gold_league'] or norm(r['league']) == norm(row['gold_league']))]
                if len(m) != 1:
                    raise ValueError(f'Query {qid}: expected one gold fixture, found {len(m)}')
                fix = m[0]
                case['gold_record_id'] = str(fix['record_id'])
                if task == 'player':
                    fid = str(fix['record_id']).rsplit('|', 1)[-1]
                    a = [r for r in app_rows if str(r['fixture_id']) == fid
                         and str(r['league']) == str(fix['league']) and str(r['season']) == str(fix['season'])
                         and norm(roster_name.get((str(r['league']), str(r['season']), str(r['player_id'])), ''))
                         == norm(row['gold_player'])]
                    if len(a) != 1:
                        raise ValueError(f'Query {qid}: expected one gold appearance, found {len(a)}')
                    case['gold_record_id'] += f"|p:{a[0]['player_id']}"
                    case['expected_stats'] = {k: a[0].get(k) for k in ('goals', 'assists', 'minutes', 'xg', 'xa')}
        cases.append(case)
    return cases


# =============================================================== helpers
def equal_number(x, y):
    x, y = pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce')
    if pd.isna(x) or pd.isna(y):
        return pd.isna(x) and pd.isna(y)
    return abs(float(x) - float(y)) < 1e-5


def format_season_answer(row, entity):
    if row is None:
        return ''
    if entity == 'player':
        return (f"{row['player']} | {row['team']} | {row['season']} | Goals: {row.get('goals', '?')}, "
                f"Assists: {row.get('assists', '?')}, Games: {row.get('games', '?')}")
    return (f"{row['team']} | {row['season']} | League position: {row.get('position', '?')}, "
            f"Points: {row.get('pts', '?')}")


def team_similarity(wanted, found, known_teams):
    """Season-level team evidence: 1 after aliases, 0 for a different known club, else fuzzy."""
    a, b = canon_team(wanted), canon_team(found)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in known_teams:
        return 0.0
    return fuzz.ratio(a, b) / 100.0


def apply_stats(ranked, stat, season, cfg, data, margin):
    """Re-rank [(score, record, evidence)] with statistical relevance."""
    if not stat or cfg['stat_weight'] <= 0 or not ranked:
        return ranked, []
    by_season, by_name = data['role_index']
    inp = [{'score': s, 'player': r['player'], 'season': r.get('season', season),
            'record_id': r['record_id'], 'team': r.get('team', ''), '_record': r, '_ev': ev}
           for s, r, ev in ranked]
    out = adjust_candidates(
        inp, stat,
        lambda c: by_season.get((norm(c['player']), c['season']), by_name.get(norm(c['player']), '')),
        weight=cfg['stat_weight'], margin=margin, enforce_guard=cfg['stat_guard'])
    if not out:
        return ranked, []
    new = []
    for c in out:
        ev = dict(c['_ev'], base=c['base_score'], stat=stat, position=c['position'],
                  R=c['stat_relevance'], final=c['score'])
        new.append((c['score'], c['_record'], ev))
    brief = [{k: v for k, v in c.items() if k not in ('_record', '_ev')} for c in out[:3]]
    return new, brief


# =============================================================== stage 1: season records
def season_resolve(case, spec, cfg, data):
    entity, q, mode = case['entity'], case['fields'], spec['name_mode']
    rows = data['player_rows'] if entity == 'player' else data['team_rows']
    wanted = q.get('player', '') if entity == 'player' else q.get('team', '')
    wanted_norm = norm(wanted) if (entity == 'player' or mode == 'exact') else canon_team(wanted)
    if not wanted_norm:
        return dict(status='no_match', selected=None, score=0., gap=0., ranked=[], breakdown=[])
    weighted = cfg['scoring'] == 'weighted'
    ranked = []
    for r in rows:
        if spec['temporal'] and q.get('season') and str(r['season']) != str(q['season']):
            continue
        if spec['context'] and q.get('league') and \
                league_key(q['league'], cfg['loose_league']) != league_key(r['league'], cfg['loose_league']):
            continue
        ev = {}
        # ---- team (player queries)
        if entity == 'player' and spec['context'] and q.get('team'):
            if weighted and spec.get('interpret_roles'):
                s_team = team_similarity(q['team'], r['team'], data['known_teams'])
                if s_team < cfg['club_min']:
                    continue
            else:
                qt = norm(q['team']) if mode == 'exact' else canon_team(q['team'])
                rt = norm(r['team']) if mode == 'exact' else canon_team(r['team'])
                if qt != rt:
                    continue
                s_team = 1.0
            ev['team'] = s_team
        # ---- position
        if entity == 'player' and q.get('position'):
            if spec.get('interpret_roles'):
                desired, observed = position_family(q['position']), position_family(r.get('position', ''))
                if weighted:
                    if not desired or (observed and observed != desired):
                        continue          # contradiction -> excluded
                    s_pos = 1.0 if observed else 0.5   # unknown position is neutral
                else:
                    if not desired or not observed or desired != observed:
                        continue
                    s_pos = 1.0
            else:
                if norm(q['position']) != norm(r.get('position', '')):
                    continue
                s_pos = 1.0
            ev['position'] = s_pos
        # ---- name
        rec_name = r['player'] if entity == 'player' else r['team']
        cand = rec_name if (entity == 'player' or mode == 'exact') else canon_team(rec_name)
        s_name = score_name(wanted_norm, cand, mode)
        if mode == 'exact' and s_name != 1.:
            continue
        if mode != 'exact' and s_name < cfg['candidate_min']:
            continue
        if spec.get('surname_guard') and entity == 'player' and \
                not strong_full_name_identity(wanted, rec_name, cfg['surname_threshold']):
            continue
        ev['name'] = s_name
        # ---- combine
        if weighted:
            comps = {'name': s_name, 'team': ev.get('team'), 'position': ev.get('position')}
            score = combine_evidence(comps, {'name': cfg['w_name'], 'team': cfg['w_team'],
                                             'position': cfg['w_pos']})
        elif spec['context'] and entity == 'player' and q.get('team'):
            score = cfg['name_weight'] * s_name + (1. - cfg['name_weight']) * 1.
        else:
            score = s_name
        ev['S'] = round(score, 6)
        ranked.append((round(score, 6), r, ev))
    ranked.sort(key=lambda x: (-x[0], str(x[1]['record_id'])))
    breakdown = []
    if entity == 'player' and spec.get('use_stats'):
        ranked, breakdown = apply_stats(ranked, infer_stat(case['query']), q.get('season', ''),
                                        cfg, data, cfg['season_margin'])
    pairs = [(s, r) for s, r, _ in ranked]
    if spec.get('name_only_ambiguity'):
        k = 'player' if entity == 'player' else 'team'
        status, sel, score, gap = decide_name_only(pairs, cfg['season_accept'], cfg['season_margin'],
                                                   lambda r: norm(r[k]))
    else:
        status, sel, score, gap = decide(pairs, cfg['season_accept'], cfg['season_margin'],
                                         abstain=spec['abstain'])
    return dict(status=status, selected=sel, score=score, gap=gap, ranked=ranked,
                breakdown=breakdown)


# =============================================================== stage 2: fixtures
def match_resolve(case, spec, cfg, data):
    q, mode = case['fields'], spec['name_mode']
    a, b = q.get('team1', ''), q.get('team2', '')
    known = data['known_clubs']

    def club_sim(x, y):
        if mode == 'exact':
            return float(norm(x) == norm(y))
        return club_score(x, y, known)

    ranked = []
    for r in data['fixtures']:
        if spec['temporal'] and q.get('season') and str(r['season']) != str(q['season']):
            continue
        if spec['temporal'] and q.get('date') and str(r['date'])[:10] != str(q['date']):
            continue
        if spec['context'] and q.get('league') and \
                league_key(r['league'], cfg['loose_league']) != league_key(q['league'], cfg['loose_league']):
            continue
        sides = []
        if not spec['context'] or q.get('venue') != 'away':
            sides.append((club_sim(a, r['home']), club_sim(b, r['away'])))
        if not spec['context'] or q.get('venue') != 'home':
            sides.append((club_sim(a, r['away']), club_sim(b, r['home'])))
        sides = [(x, y) for x, y in sides if min(x, y) >= cfg['club_min']]
        if sides:
            x, y = max(sides, key=lambda p: p[0] + p[1])
            s = round((x + y) / 2, 6)
            ranked.append((s, r, {'team1': x, 'team2': y, 'S': s}))
    ranked.sort(key=lambda t: (-t[0], str(t[1]['record_id'])))
    pairs = [(s, r) for s, r, _ in ranked]
    if spec.get('name_only_ambiguity'):
        status, sel, score, gap = decide_name_only(
            pairs, cfg['fixture_accept'], cfg['fixture_margin'],
            lambda r: tuple(sorted((norm(r['home']), norm(r['away'])))))
    else:
        status, sel, score, gap = decide(pairs, cfg['fixture_accept'], cfg['fixture_margin'],
                                         abstain=spec['abstain'])
    return dict(status=status, selected=sel, score=score, gap=gap, ranked=ranked)


# =============================================================== stage 3: player in a fixture
def match_player_resolve(case, fixture, spec, cfg, data):
    q, mode = case['fields'], spec['name_mode']
    fid = str(fixture['record_id']).rsplit('|', 1)[-1]
    ranked = []
    for r in data['apps'].get((fid, fixture['league'], fixture['season']), []):
        name = data['rosters'].get((fixture['league'], fixture['season'], str(r['player_id'])), r.get('player', ''))
        if pd.isna(name) or not str(name).strip():
            continue
        s = score_name(q['player'], name, mode)
        if mode == 'exact' and s != 1.:
            continue
        if mode != 'exact' and s < cfg['candidate_min']:
            continue
        if spec.get('surname_guard') and not strong_full_name_identity(q['player'], name, cfg['surname_threshold']):
            continue
        rec = dict(r, player=name, record_id=f"{fixture['record_id']}|p:{r['player_id']}",
                   season=fixture['season'], team='')
        ranked.append((round(s, 6), rec, {'name': s, 'S': round(s, 6)}))
    ranked.sort(key=lambda t: (-t[0], str(t[1]['record_id'])))
    breakdown = []
    if spec.get('use_stats'):
        ranked, breakdown = apply_stats(ranked, infer_stat(case['query']), fixture['season'],
                                        cfg, data, cfg['player_margin'])
    pairs = [(s, r) for s, r, _ in ranked]
    if spec.get('name_only_ambiguity'):
        status, sel, score, gap = decide_name_only(pairs, cfg['player_accept'], cfg['player_margin'],
                                                   lambda r: norm(r['player']))
    else:
        status, sel, score, gap = decide(pairs, cfg['player_accept'], cfg['player_margin'],
                                         cfg['player_min_plausible'] if spec['abstain'] else None,
                                         abstain=spec['abstain'])
    return dict(status=status, selected=sel, score=score, gap=gap, ranked=ranked, breakdown=breakdown)


# =============================================================== evaluation
def describe(rec, kind):
    if kind == 'fixture':
        return f"{rec['home']} vs {rec['away']} ({str(rec['date'])[:10]})"
    if kind == 'team':
        return f"{rec['team']} {rec['season']}"
    team = f", {rec['team']}" if rec.get('team') else ''
    return f"{rec['player']}{team}{', ' + str(rec['season']) if kind == 'season_player' else ''}"


def clarification_options(ranked, kind, k=3):
    """Distinct top candidates to show as 'Which one did you mean?' options."""
    out, seen = [], set()
    if not ranked:
        return out
    top = ranked[0][0]
    for s, r, _ in ranked:
        if top - s > .15:   # only candidates close to the best one
            break
        label = describe(r, kind)
        if label not in seen:
            seen.add(label)
            out.append(label)
        if len(out) == k:
            break
    return out


def gold_gap(ranked, gold_id):
    """Gold score minus the best competing score.

    None when the gold record is not ranked or has no competitor (a lone
    candidate says nothing about ranking quality).
    """
    gold = [s for s, r, _ in ranked if str(r['record_id']) == gold_id]
    if not gold:
        return None
    others = [s for s, r, _ in ranked if str(r['record_id']) != gold_id]
    return round(gold[0] - max(others), 6) if others else None


def rank_of_gold(ranked, gold_id):
    """Tie-aware rank of the gold record (ties share the average position). 0 if absent."""
    for s, r, _ in ranked:
        if str(r['record_id']) == gold_id:
            higher = sum(1 for t, _, _ in ranked if t > s)
            ties = sum(1 for t, _, _ in ranked if t == s) - 1
            return 1 + higher + ties / 2
    return 0


def evaluate(cases, data, cfg, methods=None):
    if cfg['stat_guard'] and not (0 <= cfg['stat_weight'] < min(cfg['season_margin'], cfg['player_margin'])):
        raise ValueError('stat weight must be smaller than the season and player margins '
                         '(use stat_guard=False only for the sweep)')
    rows = []
    for case in cases:
        for method in (methods or METHODS):
            spec = METHODS[method]
            fixture_trace, failure_stage, result, sel, stats_ok = '', '', '', None, None
            breakdown = []
            if case['task'].startswith('season_'):
                res = season_resolve(case, spec, cfg, data)
                status, sel, score, gap, ranked = res['status'], res['selected'], res['score'], res['gap'], res['ranked']
                breakdown = res['breakdown']
                kind = 'team' if case['entity'] == 'team' else 'season_player'
                if status != 'resolved':
                    failure_stage = 'entity'
                if sel is not None:
                    result = format_season_answer(sel, case['entity'])
                expected = (format_season_answer(case['gold_row'], case['entity'])
                            if case['gold'] == 'resolved' else case['gold'])
            else:
                fx = match_resolve(case, spec, cfg, data)
                status, score, gap, ranked, kind = fx['status'], fx['score'], fx['gap'], fx['ranked'], 'fixture'
                fixture_trace = f"{fx['status']} (S={fx['score']:.3f}, gap={fx['gap']:.3f}, {len(fx['ranked'])} candidates)"
                if case['task'] == 'player' and fx['status'] == 'resolved':
                    pl = match_player_resolve(case, fx['selected'], spec, cfg, data)
                    status, sel, score, gap, ranked = pl['status'], pl['selected'], pl['score'], pl['gap'], pl['ranked']
                    breakdown, kind = pl['breakdown'], 'player'
                    if status != 'resolved':
                        failure_stage = 'player'
                elif fx['status'] == 'resolved':
                    sel = fx['selected']
                else:
                    failure_stage = 'fixture'
                if status == 'resolved' and sel is not None:
                    if case['task'] == 'match':
                        result = f"{sel['home']} {sel['score']} {sel['away']} ({sel['date']})"
                    else:
                        result = (f"{sel['player']} | Goals: {sel.get('goals')}, Assists: {sel.get('assists')}, "
                                  f"Minutes: {sel.get('minutes')}, xG: {sel.get('xg')}, xA: {sel.get('xa')}")
                if case['gold'] == 'resolved':
                    if case['task'] == 'match':
                        g = next((r for r in data['fixtures'] if str(r['record_id']) == case['gold_record_id']), None)
                        expected = f"{g['home']} {g['score']} {g['away']} ({g['date']})" if g else case['gold_record_id']
                    else:
                        expected = case['gold_record_id'] + ' | ' + str(case.get('expected_stats'))
                else:
                    expected = case['gold']
            pred_id = str(sel['record_id']) if (status == 'resolved' and sel is not None) else ''
            correct = int(status == case['gold'] and (status != 'resolved' or pred_id == case['gold_record_id']))
            stage_ok = int(bool(correct) and (case['gold'] == 'resolved' or failure_stage == case['expected_stage']))
            if case['task'] == 'player' and case['gold'] == 'resolved':
                stats_ok = int(bool(correct) and all(equal_number((sel or {}).get(k), (case['expected_stats'] or {}).get(k))
                                                     for k in ('goals', 'assists', 'minutes', 'xg', 'xa')))
            gold_rank = rank_of_gold(ranked, case['gold_record_id']) if case['gold'] == 'resolved' else None
            top3 = [dict(ev, candidate=describe(r, kind)) for _, r, ev in ranked[:3]]
            rows.append(dict(
                query_id=case['query_id'], category=case['category'], difficulty=case.get('difficulty', ''),
                task=case['task'], query=case['query'],
                method=method, gold_status=case['gold'], expected_stage=case['expected_stage'], pred_status=status,
                gold_record_id=case['gold_record_id'], pred_record_id=pred_id, correct=correct,
                stage_correct=stage_ok,
                safe_abstention=int(case['gold'] in ('ambiguous', 'no_match') and status != 'resolved'),
                failure_stage=failure_stage, score=round(score, 4), margin=round(gap, 4),
                stats_correct=stats_ok, selected_result=result, expected_result=expected,
                fixture_stage=fixture_trace,
                gold_rank=gold_rank,
                gold_gap=gold_gap(ranked, case['gold_record_id']) if case['gold'] == 'resolved' else None,
                candidate_count=len(ranked),
                clarification=' | '.join(clarification_options(ranked, kind)) if status == 'ambiguous' else '',
                score_breakdown=repr(top3), stat_breakdown=repr(breakdown),
                alternatives=repr([{'score': s, 'record_id': r['record_id']} for s, r, _ in ranked[:5]])))
    return pd.DataFrame(rows)


# =============================================================== metrics
def outcome_breakdown(df):
    """Per-method decision accuracy plus entity-level precision/recall/F1.

    precision = correct automatic answers / automatic answers
    recall    = correct automatic answers / queries whose gold decision is resolved
    MRR       = mean of 1/rank of the gold record over gold-resolved queries (tie-aware; 0 if absent)
    mean_gold_gap = mean of (gold score - best competing score) over gold-resolved queries where
                    the gold record is ranked against at least one competitor (gold_gap_queries);
                    larger means the correct record is separated more clearly
    """
    out = []
    for m, g in df.groupby('method', sort=False):
        answered = g.pred_status.eq('resolved')
        right = answered & g.correct.eq(1)
        gold_res = g.gold_status.eq('resolved')
        p = right.sum() / answered.sum() if answered.sum() else float('nan')
        r = right.sum() / gold_res.sum() if gold_res.sum() else float('nan')
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        ranks = g.loc[gold_res, 'gold_rank'].astype(float)
        out.append(dict(
            method=m, queries=len(g), correct_decisions=int(g.correct.sum()),
            decision_accuracy=round(g.correct.mean(), 4), stage_aware_accuracy=round(g.stage_correct.mean(), 4),
            automatic_answers=int(answered.sum()), correct_answers=int(right.sum()),
            incorrect_answers=int((answered & g.correct.eq(0)).sum()),
            correct_ambiguity=int((g.pred_status.eq('ambiguous') & g.gold_status.eq('ambiguous')).sum()),
            correct_no_match=int((g.pred_status.eq('no_match') & g.gold_status.eq('no_match')).sum()),
            coverage=round(answered.mean(), 4), entity_precision=round(p, 4), entity_recall=round(r, 4),
            entity_f1=round(f1, 4),
            top1_rate=round(float((ranks == 1).mean()), 4),
            mrr=round(float(ranks.map(lambda x: 1 / x if x else 0).mean()), 4),
            mean_gold_gap=round(float(g.loc[gold_res, 'gold_gap'].astype(float).mean()), 4),
            gold_gap_queries=int(g.loc[gold_res, 'gold_gap'].notna().sum())))
    return pd.DataFrame(out)


def summary_by_task(df):
    rows = []
    for (task, m), g in df.groupby(['task', 'method'], sort=False):
        gold, pred = g.gold_status == 'resolved', g.pred_status == 'resolved'
        tp = int((gold & pred & (g.correct == 1)).sum())
        fp = int((pred & (g.correct != 1)).sum())
        fn = int((gold & (g.correct != 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.
        r = tp / (tp + fn) if tp + fn else 0.
        rows.append(dict(task=task, method=m, queries=len(g), accuracy=round(float(g.correct.mean()), 4),
                         precision=round(p, 4), recall=round(r, 4),
                         f1=round(2 * p * r / (p + r), 4) if p + r else 0.,
                         auto_coverage=round(float(pred.mean()), 4)))
    return pd.DataFrame(rows)


def write_outputs(df, cfg, stem, examples=True, all_outputs=False):
    """Write the report outputs, overwriting any earlier run with the same prefix.

    Always: <stem>_outcome_breakdown.csv.  With examples: <stem>_example_results.txt.
    With all_outputs: also the per-query details, per-type summary and by-difficulty tables.
    """
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    ob = outcome_breakdown(df)
    ob.to_csv(stem + '_outcome_breakdown.csv', index=False)
    if all_outputs:
        df.to_csv(stem + '_details.csv', index=False)
        summary_by_task(df).to_csv(stem + '_summary.csv', index=False)
        if df['difficulty'].astype(str).str.len().gt(0).any():
            (df.pivot_table(index='difficulty', columns='method', values='correct', aggfunc='sum')
               .join(df.groupby('difficulty').query_id.nunique().rename('queries'))
               .to_csv(stem + '_by_difficulty.csv'))
    if not examples:
        return ob
    with open(stem + '_example_results.txt', 'w', encoding='utf-8') as out:
        out.write(f'CAS 764 | three-method comparison | {df.query_id.nunique()} queries\n')
        out.write('Config: ' + ', '.join(f'{k}={v}' for k, v in cfg.items()) + '\n')
        out.write('Structured query fields are supplied; natural-language parsing is not tested.\n')
        for qid, g in sorted(df.groupby('query_id'), key=lambda x: (0, int(x[0])) if str(x[0]).isdigit() else (1, str(x[0]))):
            f = g.iloc[0]
            out.write('\n' + '=' * 85 + f"\nQUERY {qid}: {f['query']}\nCATEGORY: {f['category']} | TYPE: {f['task']}\n"
                      f"EXPECTED DECISION: {f['gold_status']}\nEXPECTED ANSWER: {f['expected_result']}\n" + '-' * 85 + '\n')
            for _, r in g.iterrows():
                out.write(f"\nMETHOD: {r['method']}\nDecision: {r['pred_status']}\n")
                if r['fixture_stage']:
                    out.write(f"Fixture stage: {r['fixture_stage']}\n")
                if r['failure_stage']:
                    out.write(f"Unresolved stage: {r['failure_stage']}\n")
                out.write(f"Retrieved result: {r['selected_result'] or 'No automatic answer'}\n"
                          f"Score: {r['score']:.3f} | Margin: {r['margin']:.3f} | Candidates: {r['candidate_count']}\n"
                          f"Correct final decision: {'YES' if r['correct'] else 'NO'}\n")
                if r['clarification']:
                    out.write(f"Clarification: Which one did you mean? {r['clarification']}\n")
                if r['method'].startswith('joint'):
                    out.write(f"Score breakdown (top 3): {r['score_breakdown']}\n")
    return ob


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--preset', choices=list(PRESETS), default='proposed')
    p.add_argument('--queries', default=str(HERE / 'queries' / 'evaluation_queries_56_context.csv'))
    p.add_argument('--data-dir', default=str(HERE / 'data'))
    p.add_argument('--out-prefix', default=None, help='default: results/<preset>; earlier files with this prefix are overwritten')
    p.add_argument('--no-examples', action='store_true', help='skip <prefix>_example_results.txt')
    p.add_argument('--all-outputs', action='store_true', help='also write details, per-type summary and by-difficulty CSVs')
    p.add_argument('--expected-count', type=int, default=56)
    p.add_argument('--only-method', choices=list(METHODS))
    for k in ('stat_weight', 'name_weight', 'w_name', 'w_team', 'w_pos', 'candidate_min', 'club_min',
              'surname_threshold', 'season_accept', 'season_margin', 'fixture_accept', 'fixture_margin',
              'player_accept', 'player_margin', 'player_min_plausible'):
        p.add_argument('--' + k.replace('_', '-'), type=float, default=None)
    return p.parse_args(argv)


def config_from_args(a):
    cfg = dict(PRESETS[a.preset])
    for k in list(cfg):
        v = getattr(a, k, None)
        if v is not None and not isinstance(v, bool):
            cfg[k] = v
    return cfg


def main(argv=None):
    a = parse_args(argv)
    cfg = config_from_args(a)
    data = load_data(a.data_dir)
    cases = load_cases(a.queries, data)
    if a.expected_count and len(cases) != a.expected_count:
        raise ValueError(f'Expected {a.expected_count} queries, found {len(cases)}')
    df = evaluate(cases, data, cfg, [a.only_method] if a.only_method else None)
    stem = a.out_prefix or str(HERE / 'results' / a.preset)
    ob = write_outputs(df, cfg, stem, examples=not a.no_examples, all_outputs=a.all_outputs)
    print(f"Preset: {a.preset} | {len(cases)} queries | scoring={cfg['scoring']} | cut-off={cfg['candidate_min']}")
    print(ob[['method', 'correct_decisions', 'decision_accuracy', 'entity_precision', 'entity_recall',
              'entity_f1', 'coverage', 'incorrect_answers', 'mrr']].to_string(index=False))
    saved = ['_outcome_breakdown.csv'] + ([] if a.no_examples else ['_example_results.txt'])
    if a.all_outputs:
        saved += ['_details.csv', '_summary.csv', '_by_difficulty.csv']
    print('Saved:', ', '.join(stem + x for x in saved))


if __name__ == '__main__':
    main()
