from __future__ import annotations

import pytest

import pnad

#: Corseuil and Foguel (2002), table A.2: price level of each survey, with January 2002 as 1.
PAPER = {
    1976: 0.000000000001079,
    1977: 0.000000000001483,
    1978: 0.000000000002140,
    1979: 0.000000000003475,
    1981: 0.000000000013334,
    1982: 0.000000000026766,
    1983: 0.000000000065943,
    1984: 0.000000000192217,
    1985: 0.000000000607904,
    1986: 0.000000001203635,
    1987: 0.000000004816120,
    1988: 0.000000039203417,
    1989: 0.000000538978816,
    1990: 0.000016127021500,
    1992: 0.000996220714691,
    1993: 0.020603196168733,
    1995: 0.660255917126606,
    1996: 0.742170713793660,
    1997: 0.774350502862535,
    1998: 0.798136175968766,
    1999: 0.849501390026204,
    2001: 0.975438363435539,
}
#: The paper divides the incomes by this number to convert the currency.
CURRENCY = {
    **dict.fromkeys(range(1976, 1986), 2.75e12),
    **dict.fromkeys(range(1986, 1989), 2.75e9),
    **dict.fromkeys(range(1989, 1993), 2.75e6),
    1993: 2750,
}


@pytest.mark.parametrize("year", PAPER)
def test_inflation_since_each_survey_is_the_same_of_the_paper(year):
    expected = PAPER[2001] / PAPER[year] / CURRENCY.get(year, 1)
    found = pnad.deflator(year, "2015-12") / pnad.deflator(2001, "2015-12")
    assert found == pytest.approx(expected, rel=5e-4)


def test_changing_the_month_of_the_prices_applies_the_inpc():
    # INPC of 2015: 11.28%, as published by IBGE.
    inflation = pnad.deflator(2012, "2015-12") / pnad.deflator(2012, "2014-12")
    assert inflation == pytest.approx(1.1128, abs=5e-5)


def test_quarter_uses_the_prices_of_its_months():
    assert 1 < pnad.deflator(2015, "2015-12", quarter=4) < pnad.deflator(2015, "2015-12", quarter=1)


@pytest.mark.parametrize("prices", ["2015", "2015-13", "dec/2015", "1990-01", "2100-01"])
def test_invalid_month_of_prices(prices):
    with pytest.raises(ValueError, match=prices[:4]):
        pnad.deflator(2015, prices)


def test_year_without_survey():
    with pytest.raises(ValueError, match="no annual PNAD in 2010"):
        pnad.deflator(2010, "2015-12")


#: Official deflator of PNAD Contínua (CO2) in the first quarter, mean of the states.
IBGE_FACTORS = {2012: 2.117211, 2016: 1.580700, 2020: 1.362821, 2025: 1.014787}


@pytest.mark.parametrize("year", IBGE_FACTORS)
def test_quarterly_inflation_is_close_to_the_official_one(year):
    found = pnad.deflator(year, "2025-07", quarter=1) / pnad.deflator(2025, "2025-07", quarter=1)
    assert found == pytest.approx(IBGE_FACTORS[year] / IBGE_FACTORS[2025], rel=0.01)
