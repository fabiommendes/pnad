from __future__ import annotations

import pytest

from pnad.surveys import ANNUAL_YEARS, YEARS, default_survey, select_by_year, years


def test_years_without_survey():
    assert len(ANNUAL_YEARS) == 35
    assert set(range(1976, 2026)) - set(YEARS) == {1980, 1991, 1994, 2000, 2010}


def test_default_survey_is_the_annual_one_while_it_exists():
    assert [default_survey(year) for year in (2012, 2015, 2016)] == [
        "annual",
        "annual",
        "continuous",
    ]


def test_years_without_limits_are_all_the_surveys():
    assert years() == list(YEARS)


def test_overlapping_ranges_are_an_error():
    with pytest.raises(ValueError, match="more than one range"):
        select_by_year(1985, {(1981, 1990): "a", 1985: "b"})
