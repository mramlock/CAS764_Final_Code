"""Generate a new test set of 100 structured queries from the data (seeded, reproducible).

Every gold label comes from facts in the data files, never from running the
resolver: e.g. a query is 'ambiguous' because two or more records really satisfy
its fields, and 'no_match' because no record does. The weights and thresholds
were fixed before these queries were generated, so this set acts as a held-out
check of the proposed method.

    python3 make_queries.py                    # -> queries/evaluation_queries_100.csv
    python3 make_queries.py --seed 7 --out queries/other.csv

Categories and difficulty (easy / medium / hard) are written to each row.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from normalize import norm, canon_team, normalized_club, position_family

HERE = Path(__file__).parent
COLUMNS = ['query_id', 'category', 'difficulty', 'task', 'query', 'player', 'team', 'team1', 'team2', 'season',
           'date', 'venue', 'league', 'position', 'expected_decision', 'expected_stage', 'gold_player', 'gold_team',
           'gold_season', 'gold_home', 'gold_away', 'gold_date', 'gold_league']
POS_WORD = {'D': 'defender', 'M': 'midfielder', 'F': 'forward', 'G': 'goalkeeper'}
TEAM_ALIAS_WORDS = {'Barcelona': 'Barca', 'Manchester City': 'Man City', 'Manchester United': 'Man Utd',
                    'Tottenham': 'Spurs', 'Paris Saint Germain': 'PSG', 'Inter': 'Inter Milan'}
SEASONS = ['2021/22', '2022/23', '2023/24', '2024/25']


def typo(word, rng):
    """Delete one inner letter: 'Martinelli' -> 'Martineli'."""
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + word[i + 1:]


def ascii_lower(name):
    return norm(name)   # 'Ødegaard' -> 'odegaard' style input with accents removed


class Builder:
    def __init__(self, data_dir, seed):
        self.rng = random.Random(seed)
        d = Path(data_dir)
        self.p = pd.read_csv(d / 'player_records.csv', dtype=str, keep_default_na=False)
        self.t = pd.read_csv(d / 'team_records.csv', dtype=str, keep_default_na=False)
        self.m = pd.read_csv(d / 'match_records.csv', dtype=str, keep_default_na=False)
        apps = pd.read_csv(d / 'match_appearances.csv', dtype=str, keep_default_na=False,
                           usecols=['fixture_id', 'league', 'season', 'player_id'])
        roster = pd.read_csv(d / 'match_players.csv', dtype=str, keep_default_na=False)
        names = {(r['league'], r['season'], r['player_id']): r['player'] for r in roster.to_dict('records')}
        self.apps = defaultdict(list)
        for r in apps.to_dict('records'):
            n = names.get((r['league'], r['season'], r['player_id']), '')
            if n.strip():
                self.apps[(r['fixture_id'], r['league'], r['season'])].append(n)
        self.p['fam'] = self.p['position'].map(position_family)
        self.p['n'] = self.p['player'].map(norm)
        # first name = first whitespace-separated word, so 'Jean-Charles' stays one name
        self.p['first'] = self.p['player'].map(lambda x: norm(x.split()[0]) if x.split() else '')
        self.p['ntok'] = self.p['n'].str.split().str.len()
        self.groups = {k: g for k, g in self.p.groupby(['team', 'season'])}
        self.m['date10'] = self.m['date'].str[:10]
        self.rows, self.used = [], set()

    # ------------------------------------------------------------ helpers
    def add(self, category, difficulty, task, query, decision, stage, **f):
        row = {c: '' for c in COLUMNS}
        row.update(category=category, difficulty=difficulty, task=task, query=query,
                   expected_decision=decision, expected_stage=stage, **f)
        self.rows.append(row)

    def pick(self, frame, k, key):
        """k random rows, never reusing an entity already used by another query."""
        idx = list(frame.index)
        self.rng.shuffle(idx)
        out = []
        for i in idx:
            r = frame.loc[i]
            kk = key(r)
            if kk in self.used:
                continue
            self.used.add(kk)
            out.append(r)
            if len(out) == k:
                break
        if len(out) < k:
            raise RuntimeError(f'only {len(out)} candidates available')
        return out

    def unique_name_in_group(self, r):
        g = self.groups[(r['team'], r['season'])]
        return (g['n'] == r['n']).sum() == 1

    def stat_q(self, name, team, season=None):
        s = f' in {season}' if season else ''
        return self.rng.choice([f'How many goals did {name} score for {team}{s}?',
                                f'What were {name}\'s stats for {team}{s}?',
                                f'How many assists did {name} have for {team}{s}?',
                                f'How many games did {name} play for {team}{s}?'])

    # ------------------------------------------------------------ season players
    def season_players(self):
        P = self.p
        multi = P[(P['ntok'] >= 2) & P.apply(self.unique_name_in_group, axis=1)]
        key = lambda r: ('p', r['n'])
        for r in self.pick(multi, 4, key):
            self.add('season_exact_name', 'easy', 'season_player', self.stat_q(r['player'], r['team'], r['season']),
                     'resolved', 'entity', player=r['player'], team=r['team'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])
        long_surname = multi[multi['player'].str.split().str[-1].str.len() >= 6]
        for r in self.pick(long_surname, 6, key):
            parts = r['player'].split()
            wrong = ' '.join(parts[:-1] + [typo(parts[-1], self.rng)])
            self.add('season_typo', 'medium', 'season_player', self.stat_q(wrong, r['team'], r['season']),
                     'resolved', 'entity', player=wrong, team=r['team'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])

        def surname_unique(r):
            sur = r['n'].split()[-1]
            g = self.groups[(r['team'], r['season'])]
            return len(sur) >= 4 and sum(sur in n.split() for n in g['n']) == 1
        for r in self.pick(multi[multi.apply(surname_unique, axis=1)], 5, key):
            sur = r['player'].split()[-1]
            self.add('season_surname_only', 'medium', 'season_player', self.stat_q(sur, r['team'], r['season']),
                     'resolved', 'entity', player=sur, team=r['team'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])
        accented = multi[multi['player'] != multi['player'].map(lambda x: x.encode('ascii', 'ignore').decode())]
        for r in self.pick(accented, 3, key):
            plain = ' '.join(w.capitalize() for w in ascii_lower(r['player']).split())
            self.add('season_no_accents', 'easy', 'season_player', self.stat_q(plain, r['team'], r['season']),
                     'resolved', 'entity', player=plain, team=r['team'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])

        # groups of players sharing a first name in the same team-season
        shared = []
        for (team, season), g in self.groups.items():
            for first, h in g.groupby('first'):
                if len(h) >= 2 and len(first) >= 3:
                    shared.append((team, season, first, h))
        self.rng.shuffle(shared)
        pos_res, amb, amb_pos = 0, 0, 0
        for team, season, first, h in shared:
            k = ('g', team, season, first)
            if k in self.used:
                continue
            fams = list(h['fam'])
            raw_first = h.iloc[0]['player'].split()[0]
            if pos_res < 5 and all(fams):
                single = [f for f in sorted(set(fams)) if fams.count(f) == 1]
                if single:
                    fam = self.rng.choice(single)
                    r = h[h['fam'] == fam].iloc[0]
                    word = POS_WORD[fam]
                    self.add('season_position_disambiguates', 'hard', 'season_player',
                             f"What were {word} {raw_first}'s stats for {team} in {season}?", 'resolved', 'entity',
                             player=raw_first, team=team, season=season, position=word,
                             gold_player=r['player'], gold_team=team, gold_season=season)
                    pos_res += 1
                    self.used.add(k)
                    continue
            if amb_pos < 3 and all(fams):
                dup = [f for f in sorted(set(fams)) if fams.count(f) >= 2]
                if dup:
                    word = POS_WORD[dup[0]]
                    self.add('season_position_still_ambiguous', 'hard', 'season_player',
                             f'How many goals did {word} {raw_first} score for {team} in {season}?', 'ambiguous',
                             'entity', player=raw_first, team=team, season=season, position=word)
                    amb_pos += 1
                    self.used.add(k)
                    continue
            if amb < 5:
                self.add('season_shared_first_name', 'hard', 'season_player',
                         self.stat_q(raw_first, team, season), 'ambiguous', 'entity',
                         player=raw_first, team=team, season=season)
                amb += 1
                self.used.add(k)
            if pos_res == 5 and amb == 5 and amb_pos == 3:
                break
        assert (pos_res, amb, amb_pos) == (5, 5, 3), (pos_res, amb, amb_pos)

        # same player and team in several seasons, season missing -> ambiguous
        pt = P.groupby(['n', 'team'])
        multi_season = [(n, t) for (n, t), g in pt if g['season'].nunique() >= 2 and len(n.split()) >= 2]
        one_season = [(n, t) for (n, t), g in pt if len(g) == 1 and len(n.split()) >= 2
                      and P[P['n'] == n]['team'].nunique() >= 2]
        self.rng.shuffle(multi_season)
        self.rng.shuffle(one_season)
        c = 0
        for n, t in multi_season:
            if ('p', n) in self.used:
                continue
            self.used.add(('p', n))
            name = P[(P['n'] == n) & (P['team'] == t)].iloc[0]['player']
            self.add('season_missing_season', 'medium', 'season_player', self.stat_q(name, t), 'ambiguous', 'entity',
                     player=name, team=t)
            c += 1
            if c == 3:
                break
        c = 0
        for n, t in one_season:
            if ('p', n) in self.used:
                continue
            r = P[(P['n'] == n) & (P['team'] == t)].iloc[0]
            if not self.unique_name_in_group(r):
                continue
            self.used.add(('p', n))
            self.add('season_transfer_team_pins_season', 'medium', 'season_player', self.stat_q(r['player'], t),
                     'resolved', 'entity', player=r['player'], team=t,
                     gold_player=r['player'], gold_team=t, gold_season=r['season'])
            c += 1
            if c == 3:
                break
        # wrong team -> no_match
        for r in self.pick(multi, 3, key):
            league_teams = sorted(set(P[(P['league'] == r['league']) & (P['season'] == r['season'])]['team']))
            played = set(P[(P['n'] == r['n']) & (P['season'] == r['season'])]['team'])
            other = self.rng.choice([t for t in league_teams if t not in played])
            self.add('season_wrong_team', 'hard', 'season_player', self.stat_q(r['player'], other, r['season']),
                     'no_match', 'entity', player=r['player'], team=other, season=r['season'])

        # ---- harder name variations
        longer = multi[multi['player'].str.split().str[-1].str.len() >= 7]
        for r in self.pick(longer, 3, key):
            parts = r['player'].split()
            wrong = ' '.join(parts[:-1] + [typo(typo(parts[-1], self.rng), self.rng)])
            self.add('season_double_typo', 'hard', 'season_player', self.stat_q(wrong, r['team'], r['season']),
                     'resolved', 'entity', player=wrong, team=r['team'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])
        for r in self.pick(long_surname, 2, key):
            parts = r['player'].split()
            w = parts[-1]
            i = self.rng.randrange(1, len(w) - 2)
            swapped = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            if swapped == w:
                swapped = typo(w, self.rng)
            wrong = ' '.join(parts[:-1] + [swapped])
            self.add('season_transposed_letters', 'medium', 'season_player',
                     self.stat_q(wrong, r['team'], r['season']), 'resolved', 'entity', player=wrong,
                     team=r['team'], season=r['season'], gold_player=r['player'], gold_team=r['team'],
                     gold_season=r['season'])
        season_unique = multi[multi.apply(lambda r: ((P['n'] == r['n']) & (P['season'] == r['season'])).sum() == 1,
                                          axis=1)]
        for r in self.pick(season_unique, 2, key):
            self.add('season_no_team', 'hard', 'season_player',
                     f"How many goals did {r['player']} score in {r['season']}?", 'resolved', 'entity',
                     player=r['player'], season=r['season'],
                     gold_player=r['player'], gold_team=r['team'], gold_season=r['season'])
        firsts_by_season = P[P['first'].str.len() >= 4].groupby(['first', 'season'])['team'].nunique()
        common = [(f, s) for (f, s), n in firsts_by_season.items() if n >= 3]
        f, season = self.rng.choice(sorted(common))
        raw = P[(P['first'] == f) & (P['season'] == season)].iloc[0]['player'].split()[0]
        self.add('season_first_name_no_team', 'hard', 'season_player',
                 f'How many goals did {raw} score in {season}?', 'ambiguous', 'entity', player=raw, season=season)
        # surname typo while a teammate shares the first name
        typo_shared = []
        for (team, season), g in self.groups.items():
            for first, h in g.groupby('first'):
                if len(h) >= 2:
                    for _, r in h.iterrows():
                        if r['ntok'] >= 2 and len(r['player'].split()[-1]) >= 6 and self.unique_name_in_group(r):
                            typo_shared.append(r)
        self.rng.shuffle(typo_shared)
        c = 0
        for r in typo_shared:
            if ('p', r['n']) in self.used:
                continue
            self.used.add(('p', r['n']))
            parts = r['player'].split()
            wrong = ' '.join(parts[:-1] + [typo(parts[-1], self.rng)])
            self.add('season_typo_with_shared_first_name', 'hard', 'season_player',
                     self.stat_q(wrong, r['team'], r['season']), 'resolved', 'entity', player=wrong,
                     team=r['team'], season=r['season'], gold_player=r['player'], gold_team=r['team'],
                     gold_season=r['season'])
            c += 1
            if c == 2:
                break

    # ------------------------------------------------------------ teams
    def season_teams(self):
        T = self.t
        for team in self.rng.sample(sorted(TEAM_ALIAS_WORDS), 4):
            season = self.rng.choice(SEASONS)
            alias = TEAM_ALIAS_WORDS[team]
            self.add('team_alias', 'easy', 'season_team', f'How many points did {alias} finish with in {season}?',
                     'resolved', 'entity', team=alias, season=season, gold_team=team, gold_season=season)
        names = sorted({t for t in T['team'] if len(t) >= 7 and ' ' not in t and t not in TEAM_ALIAS_WORDS})
        for team in self.rng.sample(names, 3):
            season = self.rng.choice(sorted(T[T['team'] == team]['season']))
            wrong = typo(team, self.rng)
            self.add('team_typo', 'medium', 'season_team', f'Where did {wrong} finish in the league in {season}?',
                     'resolved', 'entity', team=wrong, season=season, gold_team=team, gold_season=season)
        fmt = {'2021/22': '2021-2022', '2022/23': '22/23', '2023/24': '2023-24', '2024/25': '2024/2025'}
        full = sorted(t for t, g in T.groupby('team') if g['season'].nunique() == 4)
        for team in self.rng.sample(full, 6)[:2]:
            season = self.rng.choice(SEASONS)
            self.add('team_season_format', 'easy', 'season_team', f'How many points did {team} get in {fmt[season]}?',
                     'resolved', 'entity', team=team, season=season, gold_team=team, gold_season=season)
        for team in self.rng.sample([t for t in full if t not in TEAM_ALIAS_WORDS], 4):
            self.add('team_missing_season', 'medium', 'season_team', f'How many points did {team} earn?',
                     'ambiguous', 'entity', team=team)
        for team, season in [(self.rng.choice(full), '2025/26'), (self.rng.choice(full), '2019/20')]:
            self.add('team_out_of_scope', 'easy', 'season_team', f'How many points did {team} earn in {season}?',
                     'no_match', 'entity', team=team, season=season)

    # ------------------------------------------------------------ fixtures
    def fixtures(self):
        M = self.m
        pair_count = M.groupby(['home', 'away', 'season']).size()
        meets = M.assign(k=M.apply(lambda r: tuple(sorted((r['home'], r['away']))), axis=1))
        per_season = meets.groupby(['k', 'season']).size()
        key = lambda r: ('f', r['record_id'])
        out = lambda r, **f: dict(gold_home=r['home'], gold_away=r['away'], gold_date=r['date10'],
                                  gold_league=r['league'], **f)
        for r in self.pick(M, 4, key):
            self.add('fixture_by_date', 'easy', 'match', f"What was the score when {r['home']} hosted {r['away']} "
                     f"on {r['date10']}?", 'resolved', 'fixture', team1=r['home'], team2=r['away'],
                     date=r['date10'], venue='home', league=r['league'], **out(r))
        unique_home = M[M.apply(lambda r: pair_count[(r['home'], r['away'], r['season'])] == 1, axis=1)]
        for r in self.pick(unique_home, 4, key):
            self.add('fixture_season_venue', 'medium', 'match', f"What was the score when {r['home']} hosted "
                     f"{r['away']} in {r['season']}?", 'resolved', 'fixture', team1=r['home'], team2=r['away'],
                     season=r['season'], venue='home', league=r['league'], **out(r))
        alias_rows = unique_home[unique_home['home'].isin(TEAM_ALIAS_WORDS) | unique_home['away'].isin(TEAM_ALIAS_WORDS)]
        for r in self.pick(alias_rows, 3, key):
            h, a = TEAM_ALIAS_WORDS.get(r['home'], r['home']), TEAM_ALIAS_WORDS.get(r['away'], r['away'])
            self.add('fixture_alias', 'medium', 'match', f"What was the score when {h} hosted {a} in {r['season']}?",
                     'resolved', 'fixture', team1=h, team2=a, season=r['season'], venue='home', league=r['league'],
                     **out(r))
        twice = M[M.apply(lambda r: per_season[(tuple(sorted((r['home'], r['away']))), r['season'])] >= 2, axis=1)]
        for r in self.pick(twice, 4, key):
            self.add('fixture_no_venue', 'medium', 'match', f"What was the score between {r['home']} and "
                     f"{r['away']} in {r['season']}?", 'ambiguous', 'fixture', team1=r['home'], team2=r['away'],
                     season=r['season'], league=r['league'])
        for r in self.pick(twice, 2, key):
            self.add('fixture_no_season', 'hard', 'match', f"What was the score in {r['home']} vs {r['away']}?",
                     'ambiguous', 'fixture', team1=r['home'], team2=r['away'], league=r['league'])
        played = set(zip(M['home'], M['away'], M['date10']))
        for r in self.pick(M, 2, key):
            day = (pd.Timestamp(r['date10']) + pd.Timedelta(days=3)).strftime('%Y-%m-%d')
            assert (r['home'], r['away'], day) not in played and (r['away'], r['home'], day) not in played
            self.add('fixture_invalid_date', 'easy', 'match', f"What was the score when {r['home']} hosted "
                     f"{r['away']} on {day}?", 'no_match', 'fixture', team1=r['home'], team2=r['away'],
                     date=day, venue='home', league=r['league'])
        r = self.pick(unique_home[unique_home['league'] == 'EPL'], 1, key)[0]
        self.add('fixture_wrong_league', 'medium', 'match', f"What was the score when {r['home']} hosted "
                 f"{r['away']} in Serie A in {r['season']}?", 'no_match', 'fixture', team1=r['home'],
                 team2=r['away'], season=r['season'], venue='home', league='Serie_A')

    # ------------------------------------------------------------ players in a fixture
    def match_players(self):
        M = self.m
        pair_count = M.groupby(['home', 'away', 'season']).size()
        pool = M[M.apply(lambda r: pair_count[(r['home'], r['away'], r['season'])] == 1, axis=1)].copy()
        rows = list(pool.index)
        self.rng.shuffle(rows)
        need = {'exact': 4, 'typo': 4, 'surname': 3, 'shared': 3, 'absent': 1}

        def base(r, name):
            return dict(player=name, team1=r['home'], team2=r['away'], season=r['season'], venue='home',
                        league=r['league'])

        def gold(r, name):
            return dict(gold_player=name, gold_home=r['home'], gold_away=r['away'], gold_date=r['date10'],
                        gold_league=r['league'])

        def q(name, r):
            return self.rng.choice([f"How many goals did {name} score when {r['home']} hosted {r['away']} in {r['season']}?",
                                    f"What were {name}'s stats when {r['home']} hosted {r['away']} in {r['season']}?",
                                    f"How many minutes did {name} play when {r['home']} hosted {r['away']} in {r['season']}?"])
        for i in rows:
            if not any(need.values()):
                break
            r = pool.loc[i]
            if ('f', r['record_id']) in self.used:
                continue
            fid = r['record_id'].rsplit('|', 1)[-1]
            names = self.apps.get((fid, r['league'], r['season']), [])
            if len(names) < 22:
                continue
            nn = [norm(n) for n in names]
            firsts = defaultdict(list)
            for raw in names:
                firsts[norm(raw.split()[0])].append(raw)
            uniq = [raw for n, raw in zip(nn, names) if nn.count(n) == 1 and len(n.split()) >= 2]
            order = [k for k in need if need[k]]
            self.rng.shuffle(order)
            done = None
            for kind in order:
                if self.try_player_query(kind, r, names, nn, firsts, uniq, q, base, gold):
                    done = kind
                    break
            if done is None:
                continue
            need[done] -= 1
            self.used.add(('f', r['record_id']))
        assert not any(need.values()), need

    def try_player_query(self, kind, r, names, nn, firsts, uniq, q, base, gold):
        if kind == 'shared':
            grp = [v for f, v in firsts.items() if len(v) >= 2 and len(f) >= 3]
            if not grp:
                return False
            first = grp[0][0].split()[0]
            self.add('player_shared_first_name', 'hard', 'player', q(first, r), 'ambiguous', 'player',
                     **base(r, first))
        elif kind == 'surname':
            cands = [raw for raw in uniq if len(norm(raw).split()[-1]) >= 4
                     and sum(norm(raw).split()[-1] in n.split() for n in nn) == 1]
            if not cands:
                return False
            raw = self.rng.choice(cands)
            sur = raw.split()[-1]
            self.add('player_surname_only', 'medium', 'player', q(sur, r), 'resolved', 'player',
                     **base(r, sur), **gold(r, raw))
        elif kind == 'typo':
            cands = [raw for raw in uniq if len(raw.split()[-1]) >= 6]
            if not cands:
                return False
            raw = self.rng.choice(cands)
            parts = raw.split()
            wrong = ' '.join(parts[:-1] + [typo(parts[-1], self.rng)])
            self.add('player_typo', 'medium', 'player', q(wrong, r), 'resolved', 'player',
                     **base(r, wrong), **gold(r, raw))
        elif kind == 'exact':
            if not uniq:
                return False
            raw = self.rng.choice(uniq)
            self.add('player_exact_name', 'easy', 'player', q(raw, r), 'resolved', 'player',
                     **base(r, raw), **gold(r, raw))
        else:
            others = self.p[(self.p['league'] == r['league']) & (self.p['season'] == r['season'])
                            & ~self.p['team'].isin([r['home'], r['away']]) & (self.p['ntok'] >= 2)]
            o = others.iloc[self.rng.randrange(len(others))]
            if o['n'] in nn or any(o['n'].split()[-1] in n.split() for n in nn):
                return False
            self.add('player_not_in_match', 'hard', 'player', q(o['player'], r), 'no_match', 'player',
                     **base(r, o['player']))
        return True

    def build(self):
        self.season_players()
        self.season_teams()
        self.fixtures()
        self.match_players()
        df = pd.DataFrame(self.rows, columns=COLUMNS)
        df['query_id'] = [f'N{i:03d}' for i in range(1, len(df) + 1)]
        return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=764)
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--out', default=str(HERE / 'queries' / 'evaluation_queries_100.csv'))
    a = ap.parse_args()
    df = Builder(a.data_dir, a.seed).build()
    df.to_csv(a.out, index=False)
    print(f'{len(df)} queries -> {a.out}')
    print(pd.crosstab([df['task']], df['expected_decision'], margins=True))
    print(df['difficulty'].value_counts().to_string())


if __name__ == '__main__':
    main()
