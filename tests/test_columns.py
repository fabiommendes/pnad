"""Rules that turn the raw variables of each year into the common columns."""

from __future__ import annotations

import pandas as pd
import pytest

from pnad.build.columns import Columns, Money
from pnad.build.continuous import ContinuousPerson
from pnad.build.layout import load_layout
from pnad.build.person import Person
from pnad.build.pipeline import COLUMNS, original_files

STATE_VARIABLES = {1976: "V3", 1977: "V2", 1978: "V6", 1979: "V17"}


def person(year: int, **values: int) -> Person:
    """A person with the given raw variables. The others are blank."""
    layout = load_layout(year, "person")
    assert values.keys() <= layout.keys()
    frame = pd.DataFrame({name: [values.get(name, pd.NA)] for name in layout}, dtype="Int64")
    return Person(year, frame, layout)


def value(table: Columns, column: str):
    """The value of a column, with None for missing values."""
    [item] = pd.Series(getattr(table, column))
    return None if pd.isna(item) else item


@pytest.mark.parametrize(("survey", "year", "kind"), original_files())
def test_declared_variables_exist_in_the_layouts(survey, year, kind):
    layout = load_layout(year, kind, survey)
    frame = pd.DataFrame(1, index=[0], columns=list(layout)).astype("Int64")
    state = "UF" if year >= 1992 else STATE_VARIABLES.get(year, "V10")
    frame[state] = 11

    columns = COLUMNS[survey][kind](year, frame, layout).to_frame()

    assert {"weight", "state"} <= set(columns)


@pytest.mark.parametrize(
    ("year", "raw", "gender"),
    [
        (1976, {"V2103": 1}, "MALE"),
        (1979, {"V2203": 2}, "FEMALE"),
        (1981, {"V303": 1}, "MALE"),
        (1990, {"V303": 3}, "FEMALE"),
        (1992, {"V0302": 2}, "MALE"),
        (2015, {"V0302": 4}, "FEMALE"),
        (2015, {}, "UNKNOWN"),
    ],
)
def test_gender(year, raw, gender):
    assert value(person(year, **raw), "gender") == gender


@pytest.mark.parametrize(
    ("year", "name", "codes"),
    [
        (1976, "V303", {1: "WHITE", 2: "BLACK", 3: "ASIAN", 4: "BROWN", 5: "UNKNOWN"}),
        (1982, "V6302", {1: "WHITE", 3: "BLACK", 5: "BROWN", 7: "ASIAN", 9: "UNKNOWN"}),
        (1984, "V2301", {1: "WHITE", 3: "BLACK", 5: "BROWN", 7: "ASIAN", 0: "UNKNOWN"}),
        (1985, "V2301", {2: "WHITE", 4: "BLACK", 6: "BROWN", 8: "ASIAN", 9: "UNKNOWN"}),
        (1986, "V2201", {2: "WHITE", 4: "BLACK", 6: "BROWN", 8: "ASIAN", 7: "UNKNOWN"}),
        (1990, "V304", {2: "WHITE", 4: "BLACK", 6: "BROWN", 8: "ASIAN"}),
        (1992, "V0404", {0: "INDIGENOUS", 2: "WHITE", 4: "BLACK", 6: "ASIAN", 8: "BROWN"}),
    ],
)
def test_race_codes_changed_over_time(year, name, codes):
    assert {code: value(person(year, **{name: code}), "race") for code in codes} == codes


def test_race_is_absent_in_the_years_that_did_not_ask():
    assert person(1981).race is None


@pytest.mark.parametrize(
    ("year", "name", "codes"),
    [
        (1976, "V2511", {1: 1, 8: 8, 9: 10, 10: 12, 11: None, 12: 0}),
        (1977, "V136", {0: 0, 8: 8, 9: 10, 10: 12, 11: None, 12: None}),
        (1978, "V2511", {1: 0, 9: 8, 10: 10, 11: 12, 12: None}),
        (1985, "V318", {1: 0, 9: 8, 10: 10, 11: 12, 12: None, 13: None}),
        (2001, "V4703", {1: 0, 12: 11, 16: 15, 17: None}),
        (2015, "V4803", {1: 0, 12: 11, 16: 15, 17: None}),
    ],
)
def test_education_years(year, name, codes):
    found = {code: value(person(year, **{name: code}), "education_years") for code in codes}
    assert found == codes


@pytest.mark.parametrize(
    ("year", "name", "code", "state"),
    [
        (1976, "V3", 71, "RO"),  # the neighbour code 54 is RN
        (1976, "V3", 54, "RN"),
        (1979, "V17", 21, "SP"),
        (1985, "V10", 29, "SP"),
        (1985, "V10", 60, "BA"),
        (1992, "UF", 17, "TO"),
        (2015, "UF", 53, "DF"),
    ],
)
def test_state_codes_changed_over_time(year, name, code, state):
    assert value(person(year, **{name: code}), "state") == state


def test_unknown_state_is_an_error():
    with pytest.raises(ValueError, match="unknown state"):
        _ = person(2015, UF=99).state
    with pytest.raises(ValueError, match="unknown state"):
        _ = resident(2015, UF=99).state


@pytest.mark.parametrize(("raw", "age"), [(0, 0), (120, 120), (888, None), (999, None)])
def test_impossible_ages_are_missing(raw, age):
    assert value(person(1983, V805=raw), "age") == age


#
# Income
#
def test_income_adds_work_and_the_other_sources():
    table = person(2012, V9532=1000, V9535=50, V9982=200, V1022=30, V1252=400, V1267=7, V1273=3)

    assert value(table, "income_work_main") == 1050
    assert value(table, "income_work") == 1280
    assert value(table, "income_social") == 400
    assert value(table, "income_capital") == 7
    assert value(table, "income_misc") == 3
    assert value(table, "income") == 1690


@pytest.mark.parametrize("table", [each for kinds in COLUMNS.values() for each in kinds.values()])
def test_only_the_names_of_incomes_begin_with_income(table):
    """`pnad.load` converts to constant prices the columns that have this prefix."""
    for name in table.descriptions():
        assert name.startswith("income") == isinstance(getattr(table, name), Money)


def test_person_without_income_has_missing_income():
    assert value(person(2012), "income") is None


def test_zero_is_a_declared_income():
    assert value(person(2012, V9532=0), "income") == 0


def test_undeclared_part_makes_the_total_undeclared():
    table = person(2012, V9532=10**12 - 1, V1252=400)

    assert value(table, "income_work_main_money_fixed") is None
    assert value(table, "income_work") is None
    assert value(table, "income") is None
    assert value(table, "income_social") == 400


@pytest.mark.parametrize("name", ["V94", "V95"])
def test_property_sales_and_investments_of_1977_count_as_capital(name):
    assert value(person(1977, V93=5, **{name: 10}), "income_capital") == 15


def test_social_programs_are_not_investments():
    """V1273 had only investments until 1999, and social programs too from 2001 on."""
    assert value(person(1999, V1273=136), "income_investments") == 136
    assert person(1999).income_other is None
    assert value(person(2001, V1273=15), "income_other") == 15
    assert person(2001).income_investments is None


def test_secondary_job_of_1978():
    table = person(1978, V2426=100, V2427=10, V2457=1, V2458=2)
    assert value(table, "income_work_other") == 13
    assert value(table, "income_work") == 113


def test_retirement_of_1979_is_not_the_income_in_products():
    table = person(1979, V2350=10, V2360=300)
    assert value(table, "income_retirement") == 300
    assert value(table, "income_work_extra_products") == 10


@pytest.mark.parametrize("raw", [999_999, 1_099_998])
def test_undeclared_family_income_of_the_seventies_does_not_fill_the_field(raw):
    assert value(person(1978, V2547=raw), "income_family") is None
    assert value(person(1978, V2547=60_000), "income_family") == 60_000


#
# PNAD Contínua
#
def resident(year: int, **values: int) -> ContinuousPerson:
    """A person of the continuous survey with the given raw variables."""
    layout = load_layout(year, "person", "continuous")
    assert values.keys() <= layout.keys()
    frame = pd.DataFrame({name: [values.get(name, pd.NA)] for name in layout}, dtype="Int64")
    return ContinuousPerson(year, frame, layout)


@pytest.mark.parametrize(
    ("code", "race"), [(1, "WHITE"), (2, "BLACK"), (3, "ASIAN"), (4, "BROWN"), (9, "UNKNOWN")]
)
def test_race_codes_of_the_continuous_survey(code, race):
    assert value(resident(2023, V2010=code), "race") == race


@pytest.mark.parametrize(("code", "years"), [(0, 0), (1, 0), (5, 4), (12, 11), (16, 15)])
def test_education_of_the_continuous_survey_counts_eight_years_of_primary_school(code, years):
    assert value(resident(2023, VD3005=code), "education_years") == years


@pytest.mark.parametrize(
    "pension",
    [{"V500111": 900}, {"V500211": 900}, {"V5004A2": 900}],
    ids=lambda raw: next(iter(raw)),
)
def test_continuous_survey_of_2015_has_the_old_and_the_new_questions(pension):
    person = resident(2015, V403312=1000, **pension)
    assert value(person, "income_retirement") == 900
    assert value(person, "income") == 1900


def test_social_programs_are_part_of_the_income():
    person = resident(2023, V5002A2=600, V5005A2=100)
    assert value(person, "income_programs") == value(person, "income") == 700
