"""Text normalization, team aliases, seasons and position families.

Everything in this module is a deterministic preprocessing step that turns a
raw string (from the query or from a record) into a comparable form.
Merged from realistic_experiments(_tunable).py, match_resolver.py,
data_adapter.py and stat_weighting.py in CAS764_resolution_starter.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd


def norm(value) -> str:
    """Lowercase, strip accents, turn punctuation into spaces, collapse spaces.

    'Gabriel Magalhães' -> 'gabriel magalhaes', 'La_Liga' -> 'la liga'.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ''
    s = unicodedata.normalize('NFKD', str(value).lower())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', s)).strip()


# Season-level alias table (applied to player-team and team-season records).
ALIASES = {
    'barca': 'Barcelona', 'barcelona fc': 'Barcelona',
    'psg': 'Paris Saint Germain',
    'man city': 'Manchester City', 'man utd': 'Manchester United',
    'spurs': 'Tottenham', 'inter milan': 'Inter',
}

# Extra fixture-level aliases. Match archives spell some clubs differently from
# the season-level exports, so fixtures apply ALIASES first and then this table.
FIXTURE_ALIASES = {
    'man city': 'manchester city', 'man utd': 'manchester united',
    'man united': 'manchester united', 'psg': 'paris saint germain',
    'barca': 'barcelona', 'spurs': 'tottenham', 'rb leipzig': 'rasenballsport leipzig',
}


def canon_team(value) -> str:
    """Normalized team name after the season-level alias table."""
    return norm(ALIASES.get(norm(value), value))


def normalized_club(value) -> str:
    """Normalized club name used for fixtures (both alias tables)."""
    v = canon_team(value)
    return norm(FIXTURE_ALIASES.get(v, v))


def league_key(value, loose: bool = False) -> str:
    """League comparison key.

    loose=True (the proposed preset's standard): norm() and then spaces removed,
    so 'LaLiga' and 'La_Liga' both become 'laliga'. This fixes Q30.
    loose=False (original preset only): norm() alone, so 'laliga' != 'la liga',
    which reproduces the original 55/56 run.
    """
    k = norm(value)
    return k.replace(' ', '') if loose else k


def canonical_season(value) -> str:
    """Convert 2022/23, 2022-2023, 22/23 and 2022 to '2022/23'. Empty stays empty."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ''
    s = str(value).strip()
    if not s:
        return ''
    m = re.fullmatch(r'(20\d{2})[/-](20)?(\d{2})', s)
    if m:
        start, end = int(m.group(1)), int(m.group(3))
        if end != (start + 1) % 100:
            raise ValueError(f'Inconsistent season: {s}')
        return f'{start}/{end:02d}'
    m = re.fullmatch(r'(\d{2})[/-](\d{2})', s)
    if m:
        return canonical_season(f'{2000 + int(m.group(1))}/{m.group(2)}')
    if re.fullmatch(r'20\d{2}', s):
        y = int(s)
        return f'{y}/{(y + 1) % 100:02d}'
    raise ValueError(f'Unrecognized season: {s!r}')


# Multi-word position phrases are checked first, so 'centre forward' is F, not D.
POSITION_PHRASES = {
    'centre back': 'D', 'center back': 'D', 'full back': 'D', 'left back': 'D', 'right back': 'D',
    'wing back': 'D', 'centre forward': 'F', 'center forward': 'F',
    'central midfielder': 'M', 'centre midfielder': 'M', 'center midfielder': 'M',
}
POSITION_WORDS = {
    'G': ('gk', 'goalkeeper', 'keeper', 'goalie', 'g'),
    'F': ('fw', 'forward', 'striker', 'attacker', 'winger', 'wing', 'st', 'cf', 'lw', 'rw', 'f'),
    'M': ('mf', 'midfielder', 'midfield', 'cm', 'dm', 'am', 'm'),
    'D': ('df', 'defender', 'defence', 'defense', 'back', 'cb', 'lb', 'rb', 'd'),
}


def position_family(value) -> str:
    """Map a position word or code to G, F, M or D ('' when unknown).

    'defender' -> D, 'centre-back' -> D, 'winger' -> F, 'keeper' -> G.
    Words like 'attacking' or 'defensive' are ignored, so 'defensive midfielder' -> M.
    Understat's 'S' (substitute) has no family and is treated as unknown.
    Wingers are mapped to F as an approximation: Understat's coarse labels
    list some wingers as midfielders.
    """
    text = norm(value)
    for phrase, family in POSITION_PHRASES.items():
        if f' {phrase} ' in f' {text} ':
            return family
    for t in text.split():
        for family, words in POSITION_WORDS.items():
            if t in words:
                return family
    return ''
