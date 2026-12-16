"""Convert the incomes of every survey to reais of the same month.

The method is the one that Corseuil and Foguel proposed for the household surveys of IBGE
(Ipea, Texto para Discussão 897, 2002). It starts from the INPC, the consumer price index of
IBGE for low-income families, and changes three things:

- Wages are paid around the first day of the month, so the index of the reference date is the
  geometric mean of two consecutive months.
- The INPC of July 1994 compares prices in reais with prices in URV, and misses the inflation
  of the last days of the cruzeiro real, which was 22.25%.
- The INPC begins in March 1979. Before that, the paper used a price index of the Ministry of
  Labour.
"""

from __future__ import annotations

import csv
import functools
import math
from importlib import resources

from .surveys import ANNUAL_YEARS, YearRange, select_by_year

type Month = tuple[int, int]

#: How many units of the currency of the survey are worth one real.
CURRENCY: dict[YearRange, float] = {
    (1976, 1985): 2.75e12,  # cruzeiro
    (1986, 1988): 2.75e9,  # cruzado
    (1989, 1992): 2.75e6,  # cruzado novo, and cruzeiro again
    1993: 2750,  # cruzeiro real
    (1995, ...): 1,
}

#: Price levels that the paper computed for the surveys before the INPC, relative to 1979.
PRICES_BEFORE_INPC = {1976: 1.079 / 3.475, 1977: 1.483 / 3.475, 1978: 2.140 / 3.475}

PLANO_REAL: Month = (1994, 7)
PLANO_REAL_INFLATION = 1.2225


def deflator(year: int, prices: str, quarter: int | None = None) -> float:
    """Factor that converts an income of the survey to reais of another month.

    Args:
        year: Year of the survey.
        prices: Month of the prices, such as "2025-12". It must be July 1994 or later.
        quarter: Quarter of the interview, from 1 to 4, for PNAD Contínua. Leave it out for
            the old PNAD, which asked about a single week of the year.

    Raises:
        ValueError: If there is no price index for the month or no survey in the year.

    An income of 100,000 cruzeiros in 1985, in reais of December 2015:

    >>> round(100_000 * deflator(1985, "2015-12"), 2)
    151.51
    """
    month = _parse_month(prices)
    if month < PLANO_REAL:
        raise ValueError(f"the currency in {prices} was not the real")
    if quarter is not None:
        months = [(year, 3 * quarter - i) for i in range(3)]
        return _index(month) / math.prod(_index(each) for each in months) ** (1 / 3)
    if year not in ANNUAL_YEARS:
        raise ValueError(f"there was no annual PNAD in {year}. PNAD Contínua needs the quarter")
    currency = select_by_year(year, CURRENCY)
    assert currency is not None
    return _index(month) / _survey_index(year) / currency


def _survey_index(year: int) -> float:
    """Price level when people received the income that they declared in the old PNAD."""
    if year in PRICES_BEFORE_INPC:
        return PRICES_BEFORE_INPC[year] * _survey_index(1979)
    if year == 1982:  # the interviews went from September to December
        return _index((1982, 11))
    if year in (1979, 1981):  # the reference weeks were in late October and in November
        return _first_day_index((year, 11))
    return _first_day_index((year, 10))  # last week of September


def _first_day_index(month: Month) -> float:
    year, number = month
    previous = (year, number - 1) if number > 1 else (year - 1, 12)
    return math.sqrt(_index(month) * _index(previous))


def _index(month: Month) -> float:
    """INPC of the month, which is centred on its middle, with the correction of 1994."""
    try:
        value = _inpc()[month]
    except KeyError:
        first, last = min(_inpc()), max(_inpc())
        raise ValueError(
            f"there is no INPC for {month[0]}-{month[1]:02}, only from "
            f"{first[0]}-{first[1]:02} to {last[0]}-{last[1]:02}"
        ) from None
    return value * PLANO_REAL_INFLATION if month >= PLANO_REAL else value


@functools.cache
def _inpc() -> dict[Month, float]:
    path = resources.files(__package__) / "inpc.csv"
    with path.open(encoding="utf-8") as fd:
        return {_parse_month(row["month"]): float(row["index"]) for row in csv.DictReader(fd)}


def _parse_month(text: str) -> Month:
    year, dash, month = text.partition("-")
    if not (dash and year.isdigit() and month.isdigit() and 1 <= int(month) <= 12):
        raise ValueError(f"{text!r} is not a month in the format YYYY-MM")
    return int(year), int(month)
