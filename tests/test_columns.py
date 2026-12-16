"""Rules that turn the raw variables of each year into the common columns."""

from __future__ import annotations

import pandas as pd
import pytest

from pnad.build.columns import Columns, Money
from pnad.build.continuous import ContinuousHousehold, ContinuousPerson, households
from pnad.build.household import Household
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


def household(year: int, **values: int) -> Household:
    """A household record with the given raw variables. The others are blank."""
    layout = load_layout(year, "household")
    assert values.keys() <= layout.keys()
    frame = pd.DataFrame({name: [values.get(name, pd.NA)] for name in layout}, dtype="Int64")
    return Household(year, frame, layout)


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
# Household
#
@pytest.mark.parametrize(
    ("year", "raw", "household_id"),
    [
        (1976, {"V1": 1_234_567_800}, 12_345_678),
        (1977, {"V3": 1_234_567_812}, 12_345_678),
        (1979, {"V1": 1_234_567_899}, 12_345_678),
        (1981, {"V101": 7_654_321}, 7_654_321),
        (1983, {"V102": 123_456, "V103": 7}, 12_345_607),
        (1985, {"V101": 123_456_789}, 123_456_789),
        (1990, {"V102": 123_456, "V103": 7}, 123_456_007),
        (1993, {"UF": 11, "CONTROL": 123_456, "V0103": 7}, 11_123_456_007),
        (1995, {"UF": 11, "CONTROLE": 123_456, "V0103": 7}, 11_123_456_007),
        (1998, {"UF": 11, "V0102": 1, "V0103": 7}, 11_000_001_007),
        (2012, {"V0102": 11_000_040, "V0103": 8}, 11_000_040_008),
    ],
)
def test_household_id_joins_the_variables_with_the_sizes_of_the_file(year, raw, household_id):
    assert value(person(year, **raw), "household_id") == household_id


@pytest.mark.parametrize(
    ("year", "in_person", "in_household"),
    [
        (1976, {"V1": 1_234_567_800}, {"V1": 1_234_567_800}),
        (1995, {"UF": 11, "CONTROLE": 5, "V0103": 8}, {"UF": 11, "CONTROL": 5, "V0103": 8}),
        (2012, {"V0102": 11_000_040, "V0103": 8}, {"V0102": 11_000_040, "V0103": 8}),
    ],
)
def test_household_id_is_the_same_in_the_household_file(year, in_person, in_household):
    assert value(person(year, **in_person), "household_id") == value(
        household(year, **in_household), "household_id"
    )


def test_household_id_does_not_collide_when_a_variable_is_short():
    first = person(1990, V102=12, V103=345)
    second = person(1990, V102=123, V103=45)
    assert value(first, "household_id") != value(second, "household_id")


def test_household_id_needs_every_variable():
    with pytest.raises(ValueError, match="V103"):
        _ = person(1990, V102=123).household_id


def test_household_id_does_not_depend_on_the_order_of_the_rows():
    layout = load_layout(1990, "person")
    numbers = {"V102": [5, 7, 5], "V103": [1, 2, 1]}
    frame = pd.DataFrame({n: numbers.get(n, [pd.NA] * 3) for n in layout}, dtype="Int64")
    forward = pd.Series(Person(1990, frame, layout).household_id)
    backward = pd.Series(Person(1990, frame.iloc[::-1].reset_index(drop=True), layout).household_id)
    assert list(forward) == list(backward[::-1])
    assert forward[0] == forward[2] != forward[1]


def test_household_id_is_an_integer():
    assert pd.Series(person(1990, V102=1, V103=1).household_id).dtype == "int64"


def test_continuous_household_id_is_the_same_for_people_and_for_the_household():
    layout = load_layout(2020, "person", "continuous")
    raw = {"UPA": 110_000_016, "V1008": 3, "V1014": 12, "V2005": 1}
    frame = pd.DataFrame({name: [raw.get(name, pd.NA)] for name in layout}, dtype="Int64")
    both = [
        ContinuousPerson(2020, frame, layout),
        ContinuousHousehold(2020, households(frame), layout),
    ]
    assert [value(table, "household_id") for table in both] == [1_100_000_160_312] * 2


@pytest.mark.parametrize(
    ("year", "name", "roles"),
    [
        (
            1976,
            "V2107",
            {
                1: "HEAD",
                2: "SPOUSE",
                3: "CHILD",
                4: "OTHER_RELATIVE",
                5: "OTHER_RELATIVE",
                6: "NON_RELATIVE",
                7: "BOARDER",
                8: "DOMESTIC_WORKER",
                9: "HEAD",
                0: "UNKNOWN",
            },
        ),
        (
            1977,
            "V18",
            {
                1: "HEAD",
                2: "SPOUSE",
                3: "CHILD",
                4: "CHILD",
                5: "OTHER_RELATIVE",
                6: "OTHER_RELATIVE",
                13: "OTHER_RELATIVE",
                14: "NON_RELATIVE",
                15: "BOARDER",
                16: "DOMESTIC_WORKER",
                17: "WORKER_RELATIVE",
                19: "WORKER_RELATIVE",
                20: "HEAD",
                21: "NON_RESIDENT",
                35: "NON_RESIDENT",
                39: "NON_RESIDENT",
            },
        ),
        (
            1978,
            "V2205",
            {
                3: "CHILD",
                4: "CHILD",
                8: "OTHER_RELATIVE",
                14: "NON_RELATIVE",
                15: "BOARDER",
                16: "DOMESTIC_WORKER",
                17: "WORKER_RELATIVE",
                18: "WORKER_RELATIVE",
                20: "HEAD",
                34: "NON_RESIDENT",
            },
        ),
        (
            1979,
            "V2205",
            {
                1: "HEAD",
                2: "SPOUSE",
                3: "CHILD",
                4: "CHILD",
                5: "OTHER_RELATIVE",
                8: "OTHER_RELATIVE",
                9: "NON_RELATIVE",
                10: "BOARDER",
                11: "DOMESTIC_WORKER",
                12: "WORKER_RELATIVE",
                13: "HEAD",
                32: "NON_RESIDENT",
            },
        ),
        (1981, "V305", {1: "HEAD", 3: "CHILD", 4: "OTHER_RELATIVE", 5: "NON_RELATIVE"}),
        (1990, "V305", {2: "SPOUSE", 6: "BOARDER", 7: "DOMESTIC_WORKER", 8: "WORKER_RELATIVE"}),
        (1992, "V0401", {1: "HEAD", 2: "SPOUSE", 3: "CHILD", 9: "UNKNOWN"}),
        (
            2015,
            "V0401",
            {4: "OTHER_RELATIVE", 5: "NON_RELATIVE", 6: "BOARDER", 8: "WORKER_RELATIVE"},
        ),
    ],
)
def test_household_role_codes_changed_over_time(year, name, roles):
    found = {code: value(person(year, **{name: code}), "household_role") for code in roles}
    assert found == roles


def test_household_role_is_the_condition_in_the_household_and_not_in_the_family():
    assert value(person(2012, V0401=6, V0402=1), "household_role") == "BOARDER"


@pytest.mark.parametrize(
    ("year", "presence", "role"),
    [(1976, "V2104", "V2107"), (1977, "V17", "V18"), (1978, "V2204", "V2205")],
)
def test_visitors_of_the_seventies_are_not_residents(year, presence, role):
    assert value(
        person(year, **{presence: 3, role: 15 if year == 1978 else 7}), "household_role"
    ) == ("NON_RESIDENT")
    assert value(person(year, **{presence: 2, role: 1}), "household_role") == "HEAD"


def test_household_role_is_unknown_when_blank():
    assert value(person(2012), "household_role") == "UNKNOWN"


@pytest.mark.parametrize(
    ("code", "role"),
    [
        (1, "HEAD"),
        (2, "SPOUSE"),
        (3, "SPOUSE"),  # same sex
        (4, "CHILD"),
        (5, "CHILD"),
        (6, "CHILD"),
        (7, "OTHER_RELATIVE"),
        (10, "OTHER_RELATIVE"),
        (14, "OTHER_RELATIVE"),
        (15, "NON_RELATIVE"),
        (16, "NON_RELATIVE"),
        (17, "BOARDER"),
        (18, "DOMESTIC_WORKER"),
        (19, "WORKER_RELATIVE"),
        (20, "UNKNOWN"),
    ],
)
def test_household_role_of_the_continuous_survey(code, role):
    assert value(resident(2023, V2005=code), "household_role") == role


#
# Work
#
@pytest.mark.parametrize(
    ("year", "raw", "position"),
    [
        (1976, {"V2307": 1, "V2316": 1}, "EMPLOYEE_FORMAL"),
        (1976, {"V2307": 4}, "EMPLOYEE_INFORMAL"),  # partners have no answer about the card
        (1976, {"V2307": 5}, "OWN_ACCOUNT"),
        (1976, {"V2307": 1, "V2316": 9}, "UNKNOWN"),
        (1976, {"V2307": 0}, "UNKNOWN"),
        (1977, {"V69": 3}, "OWN_ACCOUNT"),
        (1977, {"V69": 8, "V103": 3}, "UNPAID"),
        (1978, {"V2413": 3}, "EMPLOYER"),
        (1979, {"V2306": 1, "V2317": 2, "V2305": 631}, "STATUTORY"),
        (1979, {"V2306": 1, "V2317": 1, "V2305": 631}, "EMPLOYEE_FORMAL"),
        (1979, {"V2306": 1, "V2317": 2, "V2304": 802}, "DOMESTIC_INFORMAL"),
        # The code of the public health services was the one of all of them until 1979.
        (1979, {"V2306": 1, "V2317": 2, "V2305": 621}, "EMPLOYEE_INFORMAL"),
        (1981, {"V505": 1, "V506": 4, "V504": 621}, "STATUTORY"),
        (1990, {"V505": 1, "V506": 2, "V503": 805}, "DOMESTIC_FORMAL"),
        (1990, {"V505": 4, "V506": 4}, "EMPLOYEE_INFORMAL"),
        (1990, {"V505": 0}, "UNPAID"),
        (1992, {"V4706": 2}, "STATUTORY"),
        (2015, {"V4706": 11}, "OWN_USE"),
        (2015, {"V4706": 14}, "UNKNOWN"),
        (2001, {"V8005": 30, "V9029": 1, "V9035": 1}, "STATUTORY"),
        (2001, {"V8005": 30, "V9029": 2, "V9042": 4}, "DOMESTIC_INFORMAL"),
        (2001, {"V8005": 30, "V9008": 3, "V9042": 2}, "EMPLOYEE_FORMAL"),
        (2001, {"V8005": 9, "V9008": 11}, None),
        (2001, {"V8005": 30}, None),
        (1976, {}, None),
        (2015, {}, None),
    ],
)
def test_employment_position(year, raw, position):
    assert value(person(year, **raw), "employment_position") == position


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"V4706": 1, "V9906": 2231}, "I"),
        ({"V4706": 9, "V9906": 9999}, "UNKNOWN"),
        ({"V4706": 14, "V9906": 2231}, "UNKNOWN"),
        ({"V4706": 11, "V9906": 6210}, None),
        ({"V4706": 4, "V9906": 6210}, "VIIB"),
        ({"V4706": 13, "V9906": 6210}, "IVC"),
        ({"V4706": 4, "V9906": 5211}, "IIIB"),
        ({"V4706": 9, "V9906": 5211}, "IVB"),
        ({"V4706": 10, "V9906": 5211, "V9048": 8}, "IVA"),
        ({"V4706": 10, "V9906": 5211, "V9048": 0}, "I"),
        ({}, None),
    ],
)
def test_social_class_depends_on_the_occupation_and_on_the_position(raw, expected):
    assert value(person(2012, **raw), "social_class") == expected


@pytest.mark.parametrize(
    ("raw", "position", "expected"),
    [
        ({"VD4009": 5, "V4010": 2341}, "EMPLOYEE_FORMAL", "II"),
        ({"VD4009": 8, "V4010": 5221, "V4016": 2}, "EMPLOYER", "IVA"),
        ({"VD4009": 8, "V4010": 5221, "V4016": 3}, "EMPLOYER", "I"),
        ({"VD4009": 7, "V4010": 110}, "STATUTORY", "I"),
        ({}, None, None),
    ],
)
def test_position_and_class_of_the_continuous_survey(raw, position, expected):
    worker = resident(2023, **raw)
    assert value(worker, "employment_position") == position
    assert value(worker, "social_class") == expected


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
