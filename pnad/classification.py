"""Names and groups of the occupation codes, which changed in 1981, 1992 and 2002.

Each file in `occupation_codes` has the codes of one classification. The names come from the
lists of IBGE, and the groups are the major groups of ISCO-08, the standard of the ILO. IBGE
built the classification of PNAD Contínua from ISCO-08, so the first digit of its codes is the
group. In the other years we chose the group of each code, or kept the one of IBGE.
"""

from __future__ import annotations

import functools
from importlib import resources

import pandas as pd

from .loader import DataNotFound
from .surveys import (
    ANNUAL_YEARS,
    CONTINUOUS_YEARS,
    Survey,
    YearRange,
    default_survey,
    select_by_year,
)

#: Major groups of ISCO-08. The position of each one is its number.
CATEGORIES = (
    "Armed forces occupations",
    "Managers",
    "Professionals",
    "Technicians and associate professionals",
    "Clerical support workers",
    "Service and sales workers",
    "Skilled agricultural, forestry and fishery workers",
    "Craft and related trades workers",
    "Plant and machine operators, and assemblers",
    "Elementary occupations",
)

#: Skill level of each major group, from 1 to 4. ISCO-08 gives more than one level to the armed
#: forces and to the managers, so they are left out.
SKILL_LEVELS = {2: 4, 3: 3, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 1}

#: The file with the codes of each year of the annual survey.
ANNUAL_FILES: dict[YearRange, str] = {
    (1976, 1979): "1976",
    (1981, 1990): "1981",
    (1992, 2001): "1992",
    (2002, 2015): "2002",
}


def occupations(year: int, *, survey: Survey | None = None) -> pd.DataFrame:
    """Describe the codes of the columns `occupation_*` in a year.

    The index has the codes, and the columns are:

    - `name`: the name that IBGE gives to the code, in Portuguese.
    - `description`: the occupations that IBGE lists under the code, separated by semicolons.
      It is empty in the years without such a list, which are the ones before 1992 and the
      ones of PNAD Contínua.
    - `category`: major group of ISCO-08. Missing for ill-defined occupations.
    - `skill_level`: level of ISCO-08, from 1 to 4. Missing for managers and armed forces,
      because their groups have more than one level.
    - `category_source`: "ibge" if the category is the group that IBGE gives to the code, or
      "pnad" if it is a choice of this package.

    Args:
        year: Year of the survey.
        survey: The same of `pnad.load`.

    Raises:
        DataNotFound: If there was no survey in the year.

    >>> occupations(2012).loc[2231, ["name", "category"]].tolist()
    ['Médicos', 'Professionals']
    """
    survey = survey or default_survey(year)
    if year not in (ANNUAL_YEARS if survey == "annual" else CONTINUOUS_YEARS):
        raise DataNotFound(f"there was no {survey} survey in {year}")
    name = "continuous" if survey == "continuous" else select_by_year(year, ANNUAL_FILES)
    assert name is not None
    return _read_codes(name).copy()


@functools.cache
def _read_codes(name: str) -> pd.DataFrame:
    path = resources.files(__package__) / "occupation_codes" / f"{name}.csv"
    with path.open(encoding="utf-8") as fd:
        table = pd.read_csv(
            fd,
            index_col="code",
            dtype={"name": str, "description": str, "group": "Int8", "source": str},
            keep_default_na=False,
            na_values={"group": [""], "source": [""]},
        )
    group = table["group"]
    return pd.DataFrame(
        {
            "name": table["name"],
            "description": table["description"],
            "category": pd.Categorical(
                group.map(dict(enumerate(CATEGORIES))), categories=list(CATEGORIES)
            ),
            "skill_level": group.map(SKILL_LEVELS).astype("Int8"),
            "category_source": table["source"],
        },
        index=table.index,
    )
