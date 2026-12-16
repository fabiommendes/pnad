"""Columns of the household files. There is no household file in 1977."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .columns import Income, Values, Variable, column
from .identity import HouseholdIdentity
from .state import state_codes


class Household(HouseholdIdentity):
    weight = Variable(
        {
            1976: "V1997",
            1978: "V1995",
            1979: "V1997",
            (1981, 1989): "V9981",  # V9991 is empty in these files
            1990: "V1091",
            (1992, ...): "V4611",
        },
        "Number of households that the household represents. IBGE revised it after the 1991 "
        "census in 1984, 1986, 1987 and 1989, so it matches `weight_census91` of the people",
        dtype=np.int32,
    )

    @column
    def state(self) -> Values:
        """State. Before 1981, MT includes MS. Before 1992, GO includes TO"""
        return state_codes(self)

    residents = Variable(
        {
            1976: "V1009",
            (1978, 1979): "V1105",
            (1981, 1990): "V107",
            (1992, ...): "V0105",
        },
        "Number of residents",
        dtype=np.float32,
    )
    income = Income(
        {1978: "V1751", 1979: "V1542", (1981, 1990): "V410", (1992, ...): "V4614"},
        "Total monthly income of the residents, in the currency of the year, as computed by IBGE",
        undeclared={(1978, 1979): 999_999},
    )


def interviewed(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """The raw records of households that answered. The files also list vacant houses and refusals."""
    residents = Household.residents.name_in(year)
    return raw[raw[residents].fillna(0) > 0].reset_index(drop=True)
