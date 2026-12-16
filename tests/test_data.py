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
from pnad import State
from pnad.build.layout import load_layout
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
