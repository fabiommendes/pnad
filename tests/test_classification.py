from __future__ import annotations

import pandas as pd
import pytest

import pnad
from pnad.classification import CATEGORIES, read_isco, social_classes
from pnad.surveys import ANNUAL_YEARS, CONTINUOUS_YEARS

SURVEYS = [(y, "annual") for y in ANNUAL_YEARS] + [(y, "continuous") for y in CONTINUOUS_YEARS]


@pytest.mark.parametrize(("year", "survey"), SURVEYS)
def test_every_code_is_described(year, survey):
    codes = pnad.occupations(year, survey=survey)
    assert codes.index.is_unique
    assert (codes["name"] != "").all()
    assert codes["category"].cat.categories.tolist() == list(CATEGORIES)
    assert codes["category"].isna().equals(codes["category_source"].isna())
    assert set(codes["category_source"].dropna()) <= {"ibge", "pnad"}
    assert 1 <= codes["category"].isna().sum() <= 3  # ill-defined, or without an answer


@pytest.mark.parametrize(
    ("year", "code", "name", "category"),
    [
        (1979, 41, "Medicos", "Professionals"),
        (1990, 801, "Proprietarios nos serviços", "Service and sales workers"),
        (1992, 801, "Arrumadeiras", "Elementary occupations"),
        (1990, 851, "Oficiais das forças armadas", "Armed forces occupations"),
        (2001, 862, "Pracas das forcas armadas", "Armed forces occupations"),
        (2015, 7170, "Ajudantes de obras civis", "Elementary occupations"),
        (2016, 2221, "Profissionais de enfermagem", "Professionals"),
    ],
)
def test_meaning_of_some_codes(year, code, name, category):
    row = pnad.occupations(year).loc[code]
    assert row["name"].startswith(name)
    assert row["category"] == category


def test_survey_chooses_the_classification():
    assert 7170 in pnad.occupations(2012).index
    assert 7170 not in pnad.occupations(2012, survey="continuous").index


def test_group_of_the_continuous_survey_is_the_first_digit():
    codes = pnad.occupations(2020).dropna(subset="category")
    assert (codes["category"].cat.codes == codes.index // 1000).all()


@pytest.mark.parametrize(("year", "survey"), SURVEYS)
def test_isco_code_agrees_with_the_category(year, survey):
    codes = pnad.occupations(year, survey=survey)
    assert codes["isco"].isna().equals(codes["category"].isna())
    assert codes["isco"].isna().equals(codes["isei"].isna())

    codes = codes.dropna(subset="isco")
    # The military police and the firefighters are with the armed forces only in the category.
    moved = codes["isco"].isin(["5411", "5412"]) & (codes["category"].cat.codes == 0)
    assert (codes["isco"].str[0].astype(int) == codes["category"].cat.codes)[~moved].all()
    assert set(codes["isco_source"]) <= {"ibge", "pnad"}


@pytest.mark.parametrize(
    ("year", "code", "isco", "isei"),
    [(1979, 41, "2210", 88.7), (2012, 5162, "5311", 24.98), (2020, 2221, "2221", 68.7)],
)
def test_scales_of_some_codes(year, code, isco, isei):
    row = pnad.occupations(year).loc[code]
    assert row[["isco", "isei"]].tolist() == [isco, isei]


def test_every_isco_code_has_a_class_for_each_position():
    classes = read_isco().filter(like="egp_")
    names = [member.name for member in pnad.SocialClass.categories()[1:]]
    assert classes.isin(names).to_numpy().all()


def test_class_is_unknown_for_ill_defined_occupations():
    assert (social_classes(2012).loc[[9988]] == "UNKNOWN").to_numpy().all()


def test_skill_level_is_missing_only_where_isco_has_several():
    codes = pnad.occupations(2012)
    missing = codes["category"][codes["skill_level"].isna()].dropna().unique().tolist()
    assert sorted(missing) == ["Armed forces occupations", "Managers"]


def test_codes_map_a_column_with_missing_values():
    column = pd.Series([2231, None], dtype="Int32")
    assert column.map(pnad.occupations(2012)["category"]).tolist()[0] == "Professionals"


def test_changing_the_result_does_not_affect_the_next_call():
    del pnad.occupations(2012)["name"]
    assert "name" in pnad.occupations(2012)


@pytest.mark.parametrize(("year", "survey"), [(1980, None), (2016, "annual"), (2011, "continuous")])
def test_year_without_survey(year, survey):
    with pytest.raises(pnad.DataNotFound):
        pnad.occupations(year, survey=survey)
