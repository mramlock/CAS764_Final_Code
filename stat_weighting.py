"""Statistical relevance: a weak ranking signal, not identity evidence.

S' = (1 - w) * S + w * R, where R is the relevance of the candidate's
position to the requested statistic (for goals: F 1.00, M 0.55, D 0.15, G 0.00).
Only position metadata is used, never goals or assists from the queried
season or match.
"""
from __future__ import annotations

from collections import defaultdict

from normalize import norm, position_family

# Hand-set heuristics, not fitted to the test queries.
POSITION_RELEVANCE = {
    'goals':   {'F': 1.00, 'M': 0.55, 'D': 0.15, 'G': 0.00},
    'xg':      {'F': 1.00, 'M': 0.55, 'D': 0.15, 'G': 0.00},
    'assists': {'F': 0.85, 'M': 1.00, 'D': 0.30, 'G': 0.00},
    'xa':      {'F': 0.85, 'M': 1.00, 'D': 0.30, 'G': 0.00},
}
UNKNOWN_POSITION_RELEVANCE = 0.5   # neutral when a player's position is unknown


def infer_stat(text) -> str:
    """Requested statistic from query keywords ('' when none)."""
    s = norm(text)
    if any(t in s.split() for t in ('assists', 'assist')):
        return 'assists'
    if 'expected assists' in s or ' x a ' in ' ' + s + ' ':
        return 'xa'
    if 'expected goals' in s or ' x g ' in ' ' + s + ' ':
        return 'xg'
    if any(t in s.split() for t in ('goals', 'goal', 'scored', 'scoring')):
        return 'goals'
    return ''


def position_index(players):
    """(by (name, season), by name) -> single position family; ambiguous labels dropped."""
    by_ns, by_n = defaultdict(set), defaultdict(set)
    if 'position' not in players.columns:
        return {}, {}
    for r in players[['player', 'season', 'position']].to_dict('records'):
        fam = position_family(r.get('position'))
        if not fam:
            continue
        name = norm(r['player'])
        by_ns[(name, str(r['season']))].add(fam)
        by_n[name].add(fam)

    def single(d):
        return {k: next(iter(v)) for k, v in d.items() if len(v) == 1}
    return single(by_ns), single(by_n)


def relevance(stat, position):
    return POSITION_RELEVANCE.get(stat, {}).get(position_family(position), UNKNOWN_POSITION_RELEVANCE)


def adjust_candidates(candidates, stat, role_lookup, *, weight=.06, margin=.10, enforce_guard=True):
    """Blend each candidate's base score S with its position relevance R.

    enforce_guard (default) requires weight < margin, so statistical evidence
    alone can never separate two candidates with identical base scores.
    The sweep turns it off only to show what happens when that guard is removed.
    Returns the re-ranked candidates, or None when no statistic was requested.
    """
    if enforce_guard and not (0 <= weight < margin):
        raise ValueError('weight must be smaller than the abstention margin')
    if not stat or stat not in POSITION_RELEVANCE:
        return None
    items = []
    for c in candidates:
        base = float(c.get('base_score', c.get('score', 0.0)))
        role = role_lookup(c) or ''
        rel = relevance(stat, role)
        items.append(dict(c, base_score=round(base, 4), position=role or 'unknown',
                          stat_relevance=round(rel, 4), stat_bonus=round(weight * rel, 4),
                          score=round((1.0 - weight) * base + weight * rel, 6)))
    if not items:
        return None
    items.sort(key=lambda x: (-x['score'], str(x.get('record_id', ''))))
    return items
