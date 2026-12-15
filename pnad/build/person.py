"""Columns of the person files."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..enums import Gender, Race
from ..years import select_by_year
from .columns import Columns, Income, Values, Variable, column
from .state import state_codes


class Sample(Columns):
    """Weights, and where the person lives."""

    weight = Variable(
        {
            1976: "V2997",
            1977: "V187",
            1978: "V2997",
            1979: "V2999",
            (1981, 1989): "V9991",
            1990: "V3091",
            (1992, ...): "V4729",
        },
        "Number of people that the person represents. See the notes on weights in the README",
        dtype=np.int32,
    )
    weight_census91 = Variable(
        {
            1984: "V9971",
            (1986, 1987): "V9971",
            1989: "V9971",
            1990: "V3091",
        },
        "Weight that IBGE revised after the 1991 census, in the years that have it",
        dtype=np.int32,
    )
    weight_family = Variable(
        {
            1978: "V2996",
            1979: "V2998",
            (1981, 1983): "V9971",
            1988: "V9971",
            (1996, ...): "V4732",
        },
        "Weight for estimates about families",
    )

    @column
    def state(self) -> Values:
        """State of residence. Before 1981, MT includes MS. Before 1992, GO includes TO"""
        return state_codes(self)


class Demography(Columns):
    """Gender, age, race and education."""

    @column
    def gender(self) -> Values:
        """MALE or FEMALE. UNKNOWN in a few damaged records"""
        name, male, female = {
            1976: ("V2103", 1, 2),
            1977: ("V16", 1, 2),
            1978: ("V2203", 1, 2),
            1979: ("V2203", 1, 2),
        }.get(self.year, ("V303", 1, 3) if self.year < 1992 else ("V0302", 2, 4))
        return Gender.categorical(
            recode(self.raw(name), {male: Gender.MALE, female: Gender.FEMALE}, Gender.UNKNOWN)
        )

    age = Variable(
        {
            1976: "V2105",
            1977: "V173",
            (1978, 1979): "V2805",
            (1981, 1990): "V805",
            (1992, ...): "V8005",
        },
        "Age in years",
        maximum=130,  # 999 is undeclared, and 1983 has about 100 values such as 888
        dtype=np.float32,
    )

    @column
    def race(self) -> Values | None:
        """Skin colour or race, as declared. In 1976 and from 1984 to 1986 only part of
        the sample was asked, and the others are UNKNOWN. INDIGENOUS exists since 1992
        """
        name = select_by_year(
            self.year,
            {
                1976: "V303",
                1982: "V6302",
                1984: "V2301",
                1985: "V2301",
                1986: "V2201",
                (1987, 1990): "V304",
                (1992, ...): "V0404",
            },
        )
        if name is None:
            return None
        if self.year == 1976:
            codes = {1: Race.WHITE, 2: Race.BLACK, 3: Race.ASIAN, 4: Race.BROWN}
        elif self.year <= 1984:
            codes = {1: Race.WHITE, 3: Race.BLACK, 5: Race.BROWN, 7: Race.ASIAN}
        elif self.year <= 1990:
            codes = {2: Race.WHITE, 4: Race.BLACK, 6: Race.BROWN, 8: Race.ASIAN}
        else:
            codes = {
                0: Race.INDIGENOUS,
                2: Race.WHITE,
                4: Race.BLACK,
                6: Race.ASIAN,
                8: Race.BROWN,
            }
        return Race.categorical(recode(self.raw(name), codes, Race.UNKNOWN))

    @column
    def education_years(self) -> Values:
        """Completed years of schooling. Until 1990 the survey only has the ranges 9 to
        11, which becomes 10, and 12 or more, which becomes 12. From 1992 on, 15 means
        15 or more
        """
        if self.year == 1976:
            # Code 12 joins people without schooling and the few who did not answer.
            codes = {i: i for i in range(1, 9)} | {9: 10, 10: 12, 12: 0}
            name = "V2511"
        elif self.year == 1977:
            codes = {i: i for i in range(9)} | {9: 10, 10: 12}
            name = "V136"
        elif self.year <= 1990:
            codes = {i + 1: i for i in range(9)} | {10: 10, 11: 12}
            name = {1978: "V2511", 1979: "V2507"}.get(self.year, "V318")
        else:
            codes = {i + 1: i for i in range(16)}
            name = "V4703" if self.year <= 2006 else "V4803"
        return recode(self.raw(name), codes, np.nan).astype(np.float32)

    @column
    def number_of_children(self) -> Values | None:
        """Number of children born alive. Only in 1984, and only for part of the women"""
        if self.year != 1984:
            return None
        children = self.raw("V2310")
        ever_had = self.raw("V2309")
        children = np.where((children == 99) | (ever_had == 9), np.nan, children)
        return np.where(ever_had == 4, 0, children).astype(np.float32)


class Work(Columns):
    """Occupation and employment."""

    occupation_week = Variable(
        {
            1978: "V2411",
            1979: "V2304",
            (1981, 1990): "V503",
            (1992, ...): "V9906",
        },
        "Code of the main occupation in the reference week. The codes changed over time",
        dtype=pd.Int32Dtype(),
    )
    occupation_year = Variable(
        {(1992, ...): "V9971"},
        "Code of the previous occupation, for people who changed jobs in the last year",
        dtype=pd.Int32Dtype(),
    )
    occupation_secondary = Variable(
        {(1992, ...): "V9990"}, "Code of the occupation in the second job", dtype=pd.Int32Dtype()
    )
    occupation_previous = Variable(
        {(1992, ...): "V9910"},
        "Code of the last occupation, for people who left their job",
        dtype=pd.Int32Dtype(),
    )
    occupation_first = Variable(
        {1996: "V1298"}, "Code of the first occupation", dtype=pd.Int32Dtype()
    )
    occupation_father = Variable(
        {1996: "V1293"}, "Code of the occupation of the father", dtype=pd.Int32Dtype()
    )

    @column
    def is_active(self) -> Values | None:
        """Whether the person was working or looking for work in the reference week"""
        return self._yes_no({(1992, 1999): "V4704", (2002, ...): "V4704"})

    @column
    def is_occupied(self) -> Values | None:
        """Whether the person was working in the reference week, if active"""
        return self._yes_no({(1992, 1999): "V4705", (2002, 2006): "V4705", (2007, ...): "V4805"})

    work_hours_class = Variable(
        {(1992, 1999): "V4707", (2002, ...): "V4707"},
        "Weekly hours in all jobs: 1 (up to 14), 2 (15 to 39), 3 (40 to 44), 4 (45 to 48), "
        "5 (49 or more)",
        missing=(6, 9),
        dtype=pd.Int8Dtype(),
    )

    def _yes_no(self, names) -> Values | None:
        name = select_by_year(self.year, names)
        if name is None:
            return None
        return pd.array(recode(self.raw(name), {1: 1, 2: 0}, np.nan), dtype="boolean")


class IncomeFromWork(Columns):
    """Income from each job."""

    income_work_main_money_fixed = Income(
        {
            1976: "V2308",
            1977: "V75",
            1978: "V2426",
            1979: "V2318",
            (1981, 1990): "V537",
            (1992, ...): "V9532",
        },
        "Main job: money. Only the fixed part until 1979",
    )
    income_work_main_money_variable = Income(
        {1976: "V2358", 1977: "V76", 1978: "V2446", 1979: "V2338"},
        "Main job: variable part of the money, which is not separate after 1979",
    )
    income_work_main_products = Income(
        {
            1976: "V2359",
            1977: "V77",
            1978: "V2447",
            1979: "V2339",
            (1981, 1990): "V538",
            (1992, ...): "V9535",
        },
        "Main job: value of the products received",
    )
    income_work_secondary_money = Income(
        {1978: ("V2427", "V2457"), (1992, ...): "V9982"}, "Second job: money"
    )
    income_work_secondary_products = Income(
        {1978: "V2458", (1992, ...): "V9985"}, "Second job: value of the products received"
    )
    income_work_extra_money = Income(
        {
            1976: "V2362",
            1977: ("V85", "V86"),
            1978: ("V2428", "V2468"),
            1979: ("V2319", "V2349"),
            (1981, 1990): "V549",
            (1992, ...): "V1022",
        },
        "Other jobs: money. Includes the second job in the years that do not separate it",
    )
    income_work_extra_products = Income(
        {
            1977: "V87",
            1978: "V2469",
            1979: "V2350",
            (1981, 1990): "V550",
            (1992, ...): "V1025",
        },
        "Other jobs: value of the products received",
    )

    @column
    def income_work_main(self) -> Values | None:
        """Total of the main job"""
        return self.total(
            "income_work_main",
            "income_work_main_money_fixed",
            "income_work_main_money_variable",
            "income_work_main_products",
        )

    @column
    def income_work_other(self) -> Values | None:
        """Total of all the jobs except the main one"""
        return self.total(
            "income_work_other",
            "income_work_secondary_money",
            "income_work_secondary_products",
            "income_work_extra_money",
            "income_work_extra_products",
        )

    @column
    def income_work(self) -> Values | None:
        """Total of all the jobs"""
        return self.total("income_work", "income_work_main", "income_work_other")


class IncomeFromOtherSources(Columns):
    """Pensions, capital and transfers."""

    income_retirement = Income(
        {
            1976: "V2365",
            1977: "V90",
            1978: "V2479",
            1979: "V2360",
            (1981, 1990): "V578",
            (1992, ...): ("V1252", "V1258"),
        },
        "Retirement pensions. Includes survivor pensions in 1976",
    )
    income_pension = Income(
        {
            1977: "V91",
            1978: "V2480",
            (1981, 1990): "V579",
            (1992, ...): ("V1255", "V1261"),
        },
        "Survivor pensions",
    )
    income_permanence_bonus = Income(
        {(1981, 1990): "V580", (1992, ...): "V1264"},
        "Bonus for people who could retire but keep working",
    )
    income_rent = Income(
        {
            1976: "V2363",
            1977: "V93",
            1978: "V2482",
            1979: "V2363",
            (1981, 1990): "V581",
            (1992, ...): "V1267",
        },
        "Rents",
    )
    income_investments = Income(
        {1977: "V95", 1979: "V2361", (1992, ...): "V1273"},
        "Interest and other yields. From 1992 on it includes social programs such as Bolsa Familia",
    )
    income_property_sales = Income(
        {1977: "V94", 1978: "V2483"}, "Sale of real estate, which IBGE counted as income"
    )
    income_donation = Income(
        {
            1976: "V2364",
            1977: "V92",
            1978: "V2481",
            1979: "V2362",
            (1992, ...): "V1270",
        },
        "Donations and allowances from people of other households",
    )
    income_other = Income(
        {1976: "V2366", 1977: "V96", 1979: "V2364", (1981, 1990): "V582"},
        "Income that does not fit the other columns",
    )

    @column
    def income_social(self) -> Values | None:
        """Total of pensions and of the permanence bonus"""
        return self.total(
            "income_social", "income_retirement", "income_pension", "income_permanence_bonus"
        )

    @column
    def income_capital(self) -> Values | None:
        """Total of rents, investments and property sales"""
        return self.total(
            "income_capital", "income_rent", "income_investments", "income_property_sales"
        )

    @column
    def income_misc(self) -> Values | None:
        """Total of donations and other income"""
        return self.total("income_misc", "income_donation", "income_other")


class Person(Sample, Demography, Work, IncomeFromWork, IncomeFromOtherSources):
    """Columns of the person files."""

    @column
    def income(self) -> Values | None:
        """Total monthly income, in the currency of the year. Missing for people without
        income, and for people who did not declare some part of it
        """
        return self.total("income", "income_work", "income_social", "income_capital", "income_misc")

    income_family = Income(
        {
            1977: "V186",
            1978: "V2547",
            1979: "V2522",
            (1981, 1990): "V5010",
            (1992, ...): "V4722",
        },
        "Total monthly income of the family, as computed by IBGE",
        undeclared={(1977, 1979): 999_999},
    )
    income_household = Income(
        {(1992, ...): "V4721"}, "Total monthly income of the household, as computed by IBGE"
    )
    income_household_per_capita = Income(
        {(2004, ...): "V4742"}, "Household income per resident, as computed by IBGE"
    )
    income_family_per_capita = Income(
        {(2007, ...): "V4750"}, "Family income per member, as computed by IBGE"
    )


def recode(values: np.ndarray, codes: dict, default: float) -> np.ndarray:
    """Replace the codes. Anything that is not a known code becomes the default."""
    result = np.full(len(values), default, dtype=float)
    for code, replacement in codes.items():
        result[values == code] = replacement
    return result
