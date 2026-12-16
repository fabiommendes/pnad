"""The surveys, the years in which they took place, and the names of their files."""

from __future__ import annotations

from collections.abc import Mapping
from types import EllipsisType
from typing import Literal

#: The yearly survey that ended in 2015, and PNAD Contínua, which replaced it.
type Survey = Literal["annual", "continuous"]

#: What each row of a file describes.
type Kind = Literal["person", "household"]
KINDS: tuple[Kind, ...] = ("person", "household")

#: There was no survey in the census years (1980, 1991, 2000 and 2010) nor in 1994.
ANNUAL_YEARS: tuple[int, ...] = (
    *range(1976, 1980),
    *range(1981, 1991),
    *(1992, 1993),
    *range(1995, 2000),
    *range(2001, 2010),
    *range(2011, 2016),
)
CONTINUOUS_YEARS: tuple[int, ...] = tuple(range(2012, 2026))
YEARS: tuple[int, ...] = tuple(sorted({*ANNUAL_YEARS, *CONTINUOUS_YEARS}))

type Bound = int | EllipsisType
type YearRange = int | tuple[Bound, Bound]


def years(start: Bound = ..., stop: Bound = ...) -> list[int]:
    """Survey years in a closed range. An ellipsis leaves that side open.

    >>> years(..., 1981)
    [1976, 1977, 1978, 1979, 1981]
    >>> years(1990, 1999)
    [1990, 1992, 1993, 1995, 1996, 1997, 1998, 1999]
    """
    return [year for year in YEARS if contains((start, stop), year)]


def default_survey(year: int) -> Survey:
    """The annual survey while it existed, and then the continuous one."""
    return "annual" if year <= ANNUAL_YEARS[-1] else "continuous"


def file_stem(kind: Kind, year: int, survey: Survey) -> str:
    """Name of the files of a survey, without prefix and extension."""
    return f"{kind}-{year}" if survey == "annual" else f"{survey}-{kind}-{year}"


def contains(span: YearRange, year: int) -> bool:
    start, stop = span if isinstance(span, tuple) else (span, span)
    return (start is ... or start <= year) and (stop is ... or year <= stop)


def select_by_year[T](year: int, spec: Mapping[YearRange, T]) -> T | None:
    """Value of the range that contains the year, or None if there is none.

    >>> spec = {(..., 1990): "foo", 1992: "bar", (1993, ...): "blah"}
    >>> select_by_year(1985, spec), select_by_year(1992, spec), select_by_year(1991, spec)
    ('foo', 'bar', None)
    """
    matches = [value for span, value in spec.items() if contains(span, year)]
    if len(matches) > 1:
        raise ValueError(f"more than one range contains {year}: {matches}")
    return matches[0] if matches else None
