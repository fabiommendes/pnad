"""Codes of the states, which changed over time and are common to all files."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..enums import State
from ..surveys import select_by_year
from .columns import Columns

S = State

#: Codes used by IBGE until today.
CURRENT = {
    11: S.RO,
    12: S.AC,
    13: S.AM,
    14: S.RR,
    15: S.PA,
    16: S.AP,
    17: S.TO,
    21: S.MA,
    22: S.PI,
    23: S.CE,
    24: S.RN,
    25: S.PB,
    26: S.PE,
    27: S.AL,
    28: S.SE,
    29: S.BA,
    31: S.MG,
    32: S.ES,
    33: S.RJ,
    35: S.SP,
    41: S.PR,
    42: S.SC,
    43: S.RS,
    50: S.MS,
    51: S.MT,
    52: S.GO,
    53: S.DF,
}

_SHARED = {
    32: S.SC,
    33: S.RS,
    41: S.MG,
    43: S.ES,
    51: S.MA,
    52: S.PI,
    53: S.CE,
    54: S.RN,
    55: S.PB,
    56: S.PE,
    57: S.AL,
    58: S.SE,
    59: S.BA,
    61: S.DF,
    71: S.RO,
    72: S.AC,
    73: S.AM,
    74: S.RR,
    75: S.PA,
    76: S.AP,
}

#: 1976 to 1979.
OLD = _SHARED | {11: S.RJ, 21: S.SP, 31: S.PR, 77: S.MT, 78: S.GO}

#: 1981 to 1990. Large states have several codes, one for each region.
REGIONS = _SHARED | {
    **dict.fromkeys(range(11, 15), S.RJ),
    **dict.fromkeys(range(20, 30), S.SP),
    **dict.fromkeys((30, 31, 37), S.PR),
    **dict.fromkeys((34, 35), S.RS),
    42: S.MG,
    60: S.BA,
    81: S.MS,
    82: S.MT,
    83: S.GO,
}


def state_codes(table: Columns) -> pd.Categorical:
    """State column of the annual survey."""
    name = select_by_year(
        table.year,
        {
            1976: "V3",
            1977: "V2",
            1978: "V6",
            1979: "V17",
            (1981, 1990): "V10",
            (1992, ...): "UF",
        },
    )
    assert name is not None
    codes = OLD if table.year < 1981 else REGIONS if table.year < 1992 else CURRENT
    return decode_states(table.raw(name), codes)


def decode_states(values: np.ndarray, codes: Mapping[int, State]) -> pd.Categorical:
    """Convert the codes of IBGE. Every record has a state, so an unknown code is an error."""
    states = pd.Series(values).map(codes)
    if states.isna().any():
        raise ValueError(f"unknown state codes: {np.unique(values[states.isna()])}")
    return State.categorical(states.to_numpy())
