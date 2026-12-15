from __future__ import annotations

import pytest

from pnad.years import YEARS, select_by_year, years


def test_there_are_35_surveys():
    assert len(YEARS) == 35
    assert not {1980, 1991, 1994, 2000, 2010} & set(YEARS)


def test_years_without_limits_are_all_the_surveys():
    assert years() == list(YEARS)


def test_overlapping_ranges_are_an_error():
    with pytest.raises(ValueError, match="more than one range"):
        select_by_year(1985, {(1981, 1990): "a", 1985: "b"})
