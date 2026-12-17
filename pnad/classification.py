"""Names and groups of the occupation codes, which changed in 1981, 1992 and 2002.

Each file in `occupation_codes` has the codes of one classification. The names come from the
lists of IBGE, and the groups are the major groups of ISCO-08, the standard of the ILO. IBGE
built the classification of PNAD Contínua from ISCO-08, so the first digit of its codes is the
group. In the other years we chose the group of each code, or kept the one of IBGE.

The files also give the ISCO-08 code of each occupation. `isco08.csv` has what depends only on
that code: the scales ISEI and SIOPS, and the EGP class for each position in employment. They
come from the conversion tools of Ganzeboom and Treiman, with these changes in the EGP class:

- Supervisors in mining, manufacturing and construction (312x) are in class V. The original
  tools turn them into managers.
- Street and door to door vendors (5212, 5243, 5244 and 9520) have the class of the vendors
  in stalls, and the elementary workers without a better code (9100, 9400, 9500, 9600 and 9629)
  the one of the cleaners. The original puts them in class IIIa, even without employees.
- Commissioned officers (0110) are in class I, the other ranks in class VI, and armed forces
  without a rank in class V. The original has no class for them.

Harry B.G. Ganzeboom and Donald J. Treiman, "International Stratification and Mobility File:
Conversion Tools", http://www.harryganzeboom.nl/ismf/index.htm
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

#: The cases that have their own EGP class in `isco08.csv`.
EGP_CASES = ("employee", "own_account", "employer", "large_employer")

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
    - `isco`: code of ISCO-08, as a text with four digits. It is a group of occupations, such as
      8300, where the code of IBGE is too broad. Missing for ill-defined occupations.
    - `isco_name`: name of the ISCO-08 code, in English.
    - `isco_source`: "ibge" if the code of IBGE is the one of ISCO-08, or "pnad" if we chose it.
    - `isei`: International Socio-Economic Index (ISEI-08), from 11 to 89.
    - `siops`: Standard International Occupational Prestige Scale (SIOPS-08).

    Args:
        year: Year of the survey.
        survey: The same of `pnad.load`.

    Raises:
        DataNotFound: If there was no survey in the year.

    >>> occupations(2012).loc[2231, ["name", "category", "isco"]].tolist()
    ['Médicos', 'Professionals', '2210']
    """
    return _codes_of(year, survey).copy()


def social_classes(year: int, *, survey: Survey | None = None) -> pd.DataFrame:
    """EGP class of each occupation code in a year, for each position in employment.

    The columns are `employee`, `own_account`, `employer` and `large_employer`, which is the one
    with more than ten employees. They have the names of the members of `SocialClass`, and
    "UNKNOWN" for ill-defined occupations.

    Raises:
        DataNotFound: If there was no survey in the year.
    """
    table = read_isco()
    classes = pd.DataFrame({name: table[f"egp_{name}"] for name in EGP_CASES})
    codes = _codes_of(year, survey)["isco"]
    return classes.reindex(codes).set_axis(codes.index).fillna("UNKNOWN")


def _codes_of(year: int, survey: Survey | None) -> pd.DataFrame:
    survey = survey or default_survey(year)
    if year not in (ANNUAL_YEARS if survey == "annual" else CONTINUOUS_YEARS):
        raise DataNotFound(f"there was no {survey} survey in {year}")
    name = "continuous" if survey == "continuous" else select_by_year(year, ANNUAL_FILES)
    assert name is not None
    return _read_codes(name)


@functools.cache
def read_isco() -> pd.DataFrame:
    """The scales and classes of each ISCO-08 code."""
    path = resources.files(__package__) / "occupation_codes" / "isco08.csv"
    with path.open(encoding="utf-8") as fd:
        table = pd.read_csv(fd, index_col="code", dtype={"code": str})
    for name in EGP_CASES:
        table[f"egp_{name}"] = table[f"egp_{name}"].str.upper()
    return table


@functools.cache
def _read_codes(name: str) -> pd.DataFrame:
    path = resources.files(__package__) / "occupation_codes" / f"{name}.csv"
    texts = ("name", "description", "source", "isco", "isco_source")
    with path.open(encoding="utf-8") as fd:
        table = pd.read_csv(
            fd,
            index_col="code",
            dtype={"group": "Int8"} | dict.fromkeys(texts, str),
            keep_default_na=False,
            na_values={name: [""] for name in ("group", "source", "isco", "isco_source")},
        )
    group = table["group"]
    isco = table["isco"]
    scales = read_isco().reindex(isco).set_axis(isco.index)
    return pd.DataFrame(
        {
            "name": table["name"],
            "description": table["description"],
            "category": pd.Categorical(
                group.map(dict(enumerate(CATEGORIES))), categories=list(CATEGORIES)
            ),
            "skill_level": group.map(SKILL_LEVELS).astype("Int8"),
            "category_source": table["source"],
            "isco": isco,
            "isco_name": scales["name"],
            "isco_source": table["isco_source"],
            "isei": scales["isei"],
            "siops": scales["siops"],
        },
        index=table.index,
    )
