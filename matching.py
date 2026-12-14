"""Name similarity, club similarity, evidence weighting and the decision rule.

Merged from evaluate_queries_four_methods.py, realistic_experiments_tunable.py
and match_resolver.py in CAS764_resolution_starter.
"""
from __future__ import annotations

from rapidfuzz import fuzz

from normalize import norm, normalized_club


# ---------------------------------------------------------------- names
def score_name(query, candidate, mode) -> float:
    """Name similarity in [0, 1].

    exact    : 1 if the normalized strings are equal, else 0.
    fuzzy_max: 2+ query tokens -> max(ratio, token_sort_ratio)
               1 query token   -> max(ratio, token_set_ratio, best ratio vs one candidate token)
    ratio is RapidFuzz's normalized Indel similarity: 1 - d_indel(a, b) / (|a| + |b|).
    """
    a, b = norm(query), norm(candidate)
    if not a or not b:
        return 0.0
    if mode == 'exact':
        return float(a == b)
    if mode != 'fuzzy_max':
        raise ValueError(f'Unknown name mode: {mode}')
    full = fuzz.ratio(a, b) / 100.0
    if len(a.split()) >= 2:
        return max(full, fuzz.token_sort_ratio(a, b) / 100.0)
    token_set = fuzz.token_set_ratio(a, b) / 100.0
    single = max((fuzz.ratio(a, t) / 100.0 for t in b.split()), default=0.0)
    return max(full, token_set, single)


def strong_full_name_identity(query_name, candidate_name, surname_threshold=.75) -> bool:
    """Surname guard for multi-token player queries (Joint methods only).

    The query's last token must reach `surname_threshold` similarity with one of
    the candidate's non-first tokens, so 'Gabriel Jesus' cannot match
    'Gabriel Martinelli' on the shared first name.
    """
    q, c = norm(query_name).split(), norm(candidate_name).split()
    if len(q) < 2:
        return True
    if len(c) < 2:
        return False
    return max(fuzz.ratio(q[-1], t) / 100.0 for t in c[1:]) >= surname_threshold


# ---------------------------------------------------------------- clubs
def club_score(wanted, found, known_clubs=None) -> float:
    """1 for the same club after aliases; 0 if `wanted` is a different known club;
    otherwise fuzzy ratio (for typos such as 'Arsnal')."""
    a, b = normalized_club(wanted), normalized_club(found)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if known_clubs is not None and a in known_clubs:
        return 0.0
    return fuzz.ratio(a, b) / 100.0


# ---------------------------------------------------------------- evidence
def combine_evidence(components: dict, weights: dict) -> float:
    """Weighted evidence score over the attributes the query actually supplied.

    components maps 'name'/'team'/'position' to a score in [0, 1], or None when
    the query did not mention that attribute. Missing attributes are left out
    and the remaining weights are renormalized, so a name-only query gets
    S = s_name and a name + team query gets (w_n s_name + w_t s_team) / (w_n + w_t).
    """
    present = {k: v for k, v in components.items() if v is not None}
    den = sum(weights[k] for k in present)
    if den <= 0:
        return 0.0
    return sum(weights[k] * v for k, v in present.items()) / den


# ---------------------------------------------------------------- decisions
def decide(items, accept, margin, min_plausible=None, *, abstain=True):
    """items: [(score, record)] sorted best first.

    no_match : no candidates, or best score below min_plausible
    ambiguous: best < accept, or best - second < margin   (only if abstain)
    resolved : otherwise (best record returned)
    """
    if not items:
        return 'no_match', None, 0., 0.
    score, record = items[0]
    gap = score - items[1][0] if len(items) > 1 else score
    if min_plausible is not None and score < min_plausible:
        return 'no_match', None, score, gap
    if abstain and (score < accept or gap < margin):
        return 'ambiguous', None, score, gap
    return 'resolved', record, score, gap


def decide_name_only(items, accept, margin, identity):
    """Fuzzy baseline: ambiguity only between DIFFERENT names.

    Several seasons/fixtures of the same identity are not treated as ambiguous;
    the first in ranking order is returned. A best score below accept is no_match.
    """
    if not items:
        return 'no_match', None, 0., 0.
    score, record = items[0]
    best = {}
    for s, r in items:
        k = identity(r)
        if k not in best or s > best[k]:
            best[k] = s
    distinct = sorted(best.values(), reverse=True)
    gap = score - distinct[1] if len(distinct) > 1 else score
    if score < accept:
        return 'no_match', None, score, gap
    if len(distinct) > 1 and gap < margin:
        return 'ambiguous', None, score, gap
    return 'resolved', record, score, gap
