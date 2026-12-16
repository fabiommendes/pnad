"""Compare the built files with numbers that IBGE published or computed.

These tests only run if PNAD_DATA is the directory with the Parquet files.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import pnad
from pnad import EmploymentPosition, State
from pnad.build.layout import load_layout
from pnad.build.person import Person
from pnad.surveys import ANNUAL_YEARS, CONTINUOUS_YEARS

pytestmark = pytest.mark.skipif("PNAD_DATA" not in os.environ, reason="PNAD_DATA is not set")

#: Records in the original file, as stated in the IBGE dictionaries.
RECORDS = {
    1976: 493_031,
    1977: 498_679,
    1979: 526_539,
    1981: 586_572,
    1982: 619_039,
    1983: 626_202,
    1984: 631_275,
    1985: 643_283,
    1987: 368_443,
    1988: 367_434,
    1989: 372_146,
    1990: 379_693,
}

#: Residents of the area of the survey, in millions.
POPULATION = {
    1977: 106.7,
    1978: 110.3,
    1979: 113.5,
    1981: 119.7,
    1990: 141.6,
    1992: 146.0,
    2001: 172.7,
    2012: 199.7,
}

#: Variables where IBGE stored the total of all income, and the minimum share of people for
#: whom our total must be the same. IBGE does not explain the differences of 1977 and 1978.
INCOME_TOTALS = {
    1976: ("V2954", 0.999),
    1977: ("V131", 0.99),
    1978: ("V2541", 0.995),
    1979: ("V2517", 0.999),
    **{year: ("V602", 0.999) for year in range(1981, 1991)},
    **{year: ("V4720", 0.999) for year in ANNUAL_YEARS if year >= 1992 and year != 2001},
}


def path_of(name: str) -> Path:
    return Path(os.environ["PNAD_DATA"]) / f"{name}.parquet"


@pytest.mark.parametrize(("year", "records"), RECORDS.items())
def test_number_of_records(year, records):
    names = [f"raw-person-{year}", f"raw-household-{year}"]
    rows = sum(pq.read_metadata(path_of(name)).num_rows for name in names if path_of(name).exists())
    assert rows == records


@pytest.mark.parametrize("year", [year for year in ANNUAL_YEARS if year != 1977])
def test_no_block_of_the_household_file_is_repeated(year):
    """A damaged copy of the 1976 file had blocks of records in the place of others."""
    household = pd.read_parquet(path_of(f"raw-household-{year}"))
    assert household.duplicated().mean() < 0.01


@pytest.mark.parametrize(("year", "millions"), POPULATION.items())
def test_weights_add_to_the_population(year, millions):
    weight = pd.read_parquet(path_of(f"person-{year}"), columns=["weight"])["weight"]
    assert weight.sum() / 1e6 == pytest.approx(millions, abs=0.1)


@pytest.mark.parametrize("year", ANNUAL_YEARS)
def test_demography_is_plausible(year):
    person = pd.read_parquet(path_of(f"person-{year}"))

    assert person["weight"].between(1, 10_000).all()
    assert 0.49 < (person["gender"] == "FEMALE").mean() < 0.53
    assert (person["gender"] == "UNKNOWN").mean() < 1e-3
    assert 20 < person["age"].mean() < 37
    assert person["age"].max() <= 130
    assert person["education_years"].dropna().between(0, 15).all()

    states = set(person["state"])
    absent = {"MS", "TO"} if year < 1981 else {"TO"} if year < 1992 else set()
    assert states == {state.name for state in State.categories()} - absent


@pytest.mark.parametrize("year", [year for year in ANNUAL_YEARS if year >= 1987])
def test_almost_everybody_has_a_race(year):
    race = pd.read_parquet(path_of(f"person-{year}"), columns=["race"])["race"]
    assert (race == "UNKNOWN").mean() < 0.01
    assert 0.35 < (race == "WHITE").mean() < 0.60


@pytest.mark.parametrize(("year", "expected"), INCOME_TOTALS.items())
def test_income_is_the_total_of_ibge(year, expected):
    name, share = expected
    size = load_layout(year, "person")[name].size
    total = pd.read_parquet(path_of(f"raw-person-{year}"), columns=[name])[name].to_numpy(
        dtype=float, na_value=np.nan
    )
    income = pd.read_parquet(path_of(f"person-{year}"), columns=["income"])["income"].to_numpy()

    both = ~np.isnan(income) & (total < 10**size - 1) & (total > 0)
    assert both.mean() > 0.25
    assert (income[both] == total[both]).mean() > share


@pytest.mark.parametrize("year", [year for year in ANNUAL_YEARS if year != 1977])
def test_households_and_people_describe_the_same_population(year):
    household = pd.read_parquet(path_of(f"household-{year}"))
    person = pd.read_parquet(path_of(f"person-{year}"))
    weight = person.get("weight_census91", person["weight"])

    residents = (household["weight"] * household["residents"]).sum()
    assert residents == pytest.approx(weight.sum(), rel=0.02)


@pytest.mark.parametrize("year", [year for year in ANNUAL_YEARS if year not in (1976, 1977)])
def test_income_of_households_is_the_income_of_their_people(year):
    household = pd.read_parquet(path_of(f"household-{year}"))
    person = pd.read_parquet(path_of(f"person-{year}"), columns=["income", "weight"])
    household = household[household["income"].notna()]

    total = (household["income"] * household["weight"]).sum()
    per_capita = total / (household["residents"] * household["weight"]).sum()
    expected = (person["income"] * person["weight"]).sum() / person["weight"].sum()
    assert per_capita == pytest.approx(expected, rel=0.1)


#
# Households
#
#: The person and household files of each survey. 1977 has no household file.
PAIRS = [
    *[(f"person-{y}", f"household-{y}") for y in ANNUAL_YEARS if y != 1977],
    *[(f"continuous-person-{y}", f"continuous-household-{y}") for y in CONTINUOUS_YEARS],
]
ROLES_THAT_IBGE_LEAVES_OUT = ["BOARDER", "DOMESTIC_WORKER", "WORKER_RELATIVE", "NON_RESIDENT"]


YEARS_WITH_ROLES = [*ANNUAL_YEARS, *CONTINUOUS_YEARS]
PAIR_IDS = [person.removeprefix("person-") for person, _ in PAIRS]


@pytest.mark.parametrize(("person_name", "household_name"), PAIRS, ids=PAIR_IDS)
def test_households_are_unique_and_have_the_number_of_residents(person_name, household_name):
    people = pd.read_parquet(path_of(person_name), columns=["household_id"])["household_id"]
    household = pd.read_parquet(path_of(household_name), columns=["household_id", "residents"])

    assert people.dtype == household["household_id"].dtype == "int64"
    assert household["household_id"].is_unique
    counted = household["household_id"].map(people.value_counts())
    # In 2007, two households have one more person in the file than IBGE counted.
    assert (counted.dropna() == household["residents"][counted.notna()]).mean() > 0.9999


@pytest.mark.parametrize(
    ("person_name", "household_name"),
    [pair for pair in PAIRS if pair[0] not in ("person-1976", "person-1978")],
    ids=[p.removeprefix("person-") for p, _ in PAIRS if p not in ("person-1976", "person-1978")],
)
def test_every_person_has_a_household_from_1981_on(person_name, household_name):
    people = pd.read_parquet(path_of(person_name), columns=["household_id"])["household_id"]
    household = pd.read_parquet(path_of(household_name), columns=["household_id"])
    assert people.isin(household["household_id"]).all()


def test_the_household_file_of_1978_lacks_a_few_households():
    """IBGE left 705 households out of the file, so 2,981 people have no record."""
    people = pd.read_parquet(path_of("person-1978"), columns=["household_id"])["household_id"]
    household = pd.read_parquet(path_of("household-1978"), columns=["household_id"])
    assert (~people.isin(household["household_id"])).sum() == 2981
    assert people[~people.isin(household["household_id"])].nunique() == 705


@pytest.mark.parametrize("year", YEARS_WITH_ROLES)
def test_households_have_one_head(year):
    """The ones that do not are the households of 1977 and 1978 where only visitors were."""
    name = f"person-{year}" if year in ANNUAL_YEARS else f"continuous-person-{year}"
    people = pd.read_parquet(path_of(name), columns=["household_id", "household_role"])
    heads = (people["household_role"] == "HEAD").groupby(people["household_id"]).sum()
    assert (heads == 1).mean() > 0.995
    assert heads.max() == 1
    assert (people["household_role"] == "UNKNOWN").mean() < 1e-3


def role_shares(name: str) -> pd.Series:
    roles = pd.read_parquet(path_of(name), columns=["household_role"])["household_role"]
    return roles.value_counts(normalize=True).reindex(roles.cat.categories, fill_value=0)


@pytest.mark.parametrize(
    ("years", "name"),
    [
        ([y for y in ANNUAL_YEARS if y >= 1977], "person-{}"),
        (list(CONTINUOUS_YEARS), "continuous-person-{}"),
    ],
    ids=["annual", "continuous"],
)
def test_shares_of_the_roles_do_not_jump_between_neighbouring_years(years, name):
    """The share of each role changes slowly. A wrong mapping of a year makes a jump.

    The share of 1976 is left out: the other relatives are 5% of the people, and 8% in 1977.
    IBGE does not explain it. The visitors of the seventies are left out as well.
    """
    shares = pd.DataFrame({year: role_shares(name.format(year)) for year in years}).T
    shares = shares.drop(columns="NON_RESIDENT")
    assert (shares.diff().abs().dropna().max() < 0.015).all()


@pytest.mark.parametrize("year", YEARS_WITH_ROLES)
def test_shares_of_the_roles_are_plausible(year):
    name = f"person-{year}" if year in ANNUAL_YEARS else f"continuous-person-{year}"
    share = role_shares(name)

    assert 0.20 < share["HEAD"] < 0.38
    assert 0.15 < share["SPOUSE"] < 0.22
    assert 0.30 < share["CHILD"] < 0.55
    assert 0.04 < share["OTHER_RELATIVE"] < 0.12
    assert 0.003 < share["NON_RELATIVE"] < 0.015
    assert share[["BOARDER", "DOMESTIC_WORKER", "WORKER_RELATIVE"]].sum() < 0.02
    assert (share["NON_RESIDENT"] > 0) == (year <= 1979 and year in ANNUAL_YEARS)


def share_of_households_with_the_income_of_ibge(
    person_name: str, household_name: str, leave_out: list[str]
) -> float:
    """Households where our total of the income of the people is the one of IBGE.

    IBGE leaves the total missing if some person did not declare an income, so only
    households that have it are compared.
    """
    people = pd.read_parquet(
        path_of(person_name), columns=["household_id", "household_role", "income"]
    )
    household = pd.read_parquet(path_of(household_name), columns=["household_id", "income"])
    household = household[household["income"].notna()].set_index("household_id")["income"]

    income = people["income"].where(~people["household_role"].isin(leave_out)).fillna(0)
    total = income.groupby(people["household_id"]).sum().reindex(household.index)
    return float(((total - household).abs() < 1).mean())


#: Minimum share of households. IBGE leaves out of the household income the people under 10
#: in 2001, and the reason for the households of 1978 is unknown.
INCOME_OF_HOUSEHOLDS = {
    **{(p, h): 0.99 for p, h in PAIRS},
    ("person-1978", "household-1978"): 0.94,
}


@pytest.mark.parametrize(
    ("person_name", "household_name"),
    [pair for pair in PAIRS if pair[0] != "person-1976"],
    ids=[p.removeprefix("person-") for p, _ in PAIRS if p != "person-1976"],
)
def test_income_of_households_is_the_total_of_the_roles_that_ibge_counts(
    person_name, household_name
):
    """The sum of the incomes of the people, without the roles that IBGE leaves out, is the
    household income that IBGE computed. The year 1976 has no household income.
    """
    pair = (person_name, household_name)
    counted = share_of_households_with_the_income_of_ibge(*pair, ROLES_THAT_IBGE_LEAVES_OUT)
    everybody = share_of_households_with_the_income_of_ibge(*pair, [])
    assert counted > INCOME_OF_HOUSEHOLDS[pair]
    assert counted > everybody


#
# PNAD Contínua
#
@pytest.mark.parametrize("year", CONTINUOUS_YEARS)
def test_continuous_income_is_the_total_of_ibge(year):
    total = pd.read_parquet(path_of(f"raw-continuous-person-{year}"), columns=["VD4046"])["VD4046"]
    person = pd.read_parquet(path_of(f"continuous-person-{year}"), columns=["income"])
    expected = total.to_numpy(dtype=float, na_value=np.nan)
    np.testing.assert_array_equal(person["income"].fillna(0), np.nan_to_num(expected))


@pytest.mark.parametrize("year", CONTINUOUS_YEARS)
def test_continuous_demography_is_plausible(year):
    person = pd.read_parquet(path_of(f"continuous-person-{year}"))

    assert 190e6 < person["weight"].sum() < 220e6
    assert 0.50 < np.average(person["gender"] == "FEMALE", weights=person["weight"]) < 0.53
    assert set(person["quarter"]) == {1, 2, 3, 4}
    assert (person["race"] == "UNKNOWN").mean() < 0.01
    assert person["age"].max() <= 130
    assert person["education_years"].dropna().between(0, 15).all()
    assert set(person["state"]) == {state.name for state in State.categories()}


@pytest.mark.parametrize("year", CONTINUOUS_YEARS)
def test_continuous_households_and_people_describe_the_same_population(year):
    household = pd.read_parquet(path_of(f"continuous-household-{year}"))
    person = pd.read_parquet(path_of(f"continuous-person-{year}"))
    residents = (household["weight"] * household["residents"]).sum()
    assert residents == pytest.approx(person["weight"].sum(), rel=0.02)


@pytest.mark.parametrize("year", [2012, 2013, 2014, 2015])
def test_both_surveys_agree_while_they_overlap(year):
    fields = ["income", "income_work", "education_years", "age", "weight"]
    annual = pnad.load(year, fields, prices="2015-12")
    continuous = pnad.load(year, fields, prices="2015-12", survey="continuous")

    def mean(frame, name):
        frame = frame[(frame["age"] >= 25) & frame[name].notna()]
        return np.average(frame[name], weights=frame["weight"])

    assert mean(continuous, "income_work") == pytest.approx(mean(annual, "income_work"), rel=0.08)
    assert mean(continuous, "income") == pytest.approx(mean(annual, "income"), rel=0.08)
    assert mean(continuous, "education_years") == pytest.approx(
        mean(annual, "education_years"), abs=0.4
    )


#
# Occupations
#
SURVEYS = [(y, "annual") for y in ANNUAL_YEARS] + [(y, "continuous") for y in CONTINUOUS_YEARS]


@pytest.mark.parametrize(("year", "survey"), SURVEYS)
def test_every_occupation_code_has_a_name(year, survey):
    stem = f"person-{year}" if survey == "annual" else f"continuous-person-{year}"
    names = [n for n in pq.read_schema(path_of(stem)).names if n.startswith("occupation_")]
    columns = pnad.load(year, names, survey=survey)
    codes = pnad.occupations(year, survey=survey).index
    for name, column in columns.items():
        unknown = column.dropna()[lambda values: ~values.isin(codes)]
        # One person of 1992 has a code of the old classification.
        assert len(unknown) == (1 if (year, name) == (1992, "occupation_year") else 0)


def category_shares(year: int, survey: str) -> pd.Series:
    """Percentage of the workers in each category, except the ill-defined occupations."""
    df = pnad.load(year, ["occupation_week", "age", "weight"], survey=survey)  # type: ignore[arg-type]
    df = df[df["age"] >= 14]
    category = df["occupation_week"].map(pnad.occupations(year, survey=survey)["category"])  # type: ignore[arg-type]
    weight = df["weight"].groupby(category, observed=False).sum()
    return 100 * weight / weight.sum()


def test_categories_of_the_occupations_are_continuous():
    """A code in the wrong category, or a wrong classification for a year, makes a jump."""
    shares = pd.DataFrame({year: category_shares(year, "annual") for year in ANNUAL_YEARS}).T
    jumps = shares.diff().abs().max(axis=1)
    new_codes = [1981, 1992, 2002]
    assert jumps.drop(new_codes).max() < 3
    assert jumps[new_codes].max() < 5.5


@pytest.mark.parametrize("year", [2012, 2013, 2014, 2015])
def test_both_surveys_have_similar_categories_of_occupations(year):
    difference = category_shares(year, "annual") - category_shares(year, "continuous")
    assert difference.abs().max() < 5


@pytest.mark.parametrize(("year", "survey"), SURVEYS)
def test_everyone_with_an_occupation_has_a_position(year, survey):
    columns = ["occupation_week", "employment_position", "social_class"]
    df = pnad.load(year, [*columns, "age"], survey=survey)
    if year == 2001:  # the only year with the position of the children
        df = df[df["age"] >= 10]
    position = df["employment_position"]
    assert position.isna().equals(df["occupation_week"].isna())
    assert (position == "UNKNOWN").mean() < 1e-3
    assert df["social_class"].isna().equals(position.isna() | (position == "OWN_USE"))


@pytest.mark.parametrize("year", [1992, 2002, 2015])
def test_position_computed_for_2001_is_the_one_of_ibge_in_other_years(year):
    names = ["V4706", "V8005", "V9008", "V9029", "V9034", "V9035", "V9042"]
    person = Person(year, pnad.load_raw(year, fields=names), load_layout(year, "person"))
    computed = EmploymentPosition.categorical(person._position_in_2001())
    assert pd.Series(computed).equals(pd.Series(person.employment_position))


def test_estimate_of_the_statutory_servants_agrees_with_the_answers_of_1990():
    """Only 1990 asked it before 1992, in V2601."""
    estimate = pnad.load(1990, ["employment_position"])["employment_position"] == "STATUTORY"
    answer = pnad.load_raw(1990, fields=["V2601"])["V2601"].eq(1).fillna(False)
    assert (estimate & answer).sum() / estimate.sum() > 0.85
    assert (estimate & answer).sum() / answer.sum() > 0.89


def class_shares(column: str, year: int, survey: str) -> pd.Series:
    """Percentage of the workers in each category, except the ones for their own use."""
    names = ["employment_position", "social_class", "age", "weight"]
    df = pnad.load(year, names, survey=survey)  # type: ignore[arg-type]
    df = df[(df["age"] >= 14) & (df["employment_position"] != "OWN_USE")]
    weight = df["weight"].groupby(df[column], observed=False).sum()
    return 100 * weight / weight.sum()


@pytest.mark.parametrize("column", ["employment_position", "social_class"])
def test_positions_and_classes_are_continuous(column):
    shares = pd.DataFrame({year: class_shares(column, year, "annual") for year in ANNUAL_YEARS}).T
    jumps = shares.diff().abs().max(axis=1)
    new_questions = [1981, 1992, 2002]
    # Informal jobs grew 3 points in the recession of 1983, and formal ones 4 from 2009 to 2011.
    assert jumps.drop(new_questions).max() < 4.5
    assert jumps[new_questions].max() < 6


@pytest.mark.parametrize("column", ["employment_position", "social_class"])
@pytest.mark.parametrize("year", [2012, 2013, 2014, 2015])
def test_both_surveys_have_similar_positions_and_classes(year, column):
    difference = class_shares(column, year, "annual") - class_shares(column, year, "continuous")
    assert difference.abs().max() < 2
