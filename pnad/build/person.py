"""Columns of the person files."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..enums import EmploymentPosition, Gender, HouseholdRole, Race
from ..surveys import select_by_year
from .columns import Columns, Income, Total, Values, Variable, column, recode, yes_no
from .employment import social_class
from .identity import HouseholdIdentity
from .state import state_codes

_RACE_ODD = {1: Race.WHITE, 3: Race.BLACK, 5: Race.BROWN, 7: Race.ASIAN}
_RACE_EVEN = {2: Race.WHITE, 4: Race.BLACK, 6: Race.BROWN, 8: Race.ASIAN}

#: Variable with the race in each year, and its codes.
RACE = {
    1976: ("V303", {1: Race.WHITE, 2: Race.BLACK, 3: Race.ASIAN, 4: Race.BROWN}),
    1982: ("V6302", _RACE_ODD),
    1984: ("V2301", _RACE_ODD),
    1985: ("V2301", _RACE_EVEN),
    1986: ("V2201", _RACE_EVEN),
    (1987, 1990): ("V304", _RACE_EVEN),
    (1992, ...): (
        "V0404",
        {0: Race.INDIGENOUS, 2: Race.WHITE, 4: Race.BLACK, 6: Race.ASIAN, 8: Race.BROWN},
    ),
}

#: Variable with the gender in each year, and its codes.
GENDER = {
    1976: ("V2103", {1: Gender.MALE, 2: Gender.FEMALE}),
    1977: ("V16", {1: Gender.MALE, 2: Gender.FEMALE}),
    (1978, 1979): ("V2203", {1: Gender.MALE, 2: Gender.FEMALE}),
    (1981, 1990): ("V303", {1: Gender.MALE, 3: Gender.FEMALE}),
    (1992, ...): ("V0302", {2: Gender.MALE, 4: Gender.FEMALE}),
}

_R = HouseholdRole

# 1977 and 1978 have the same codes, and the other years have fewer.
_ROLE_1977 = {
    1: _R.HEAD,
    2: _R.SPOUSE,
    **dict.fromkeys((3, 4), _R.CHILD),
    **dict.fromkeys(range(5, 14), _R.OTHER_RELATIVE),
    14: _R.NON_RELATIVE,
    15: _R.BOARDER,
    16: _R.DOMESTIC_WORKER,
    **dict.fromkeys((17, 18, 19), _R.WORKER_RELATIVE),
    20: _R.HEAD,  # alone in a collective household
    **dict.fromkeys(range(21, 40), _R.NON_RESIDENT),
}
_ROLE_ANNUAL = {
    1: _R.HEAD,
    2: _R.SPOUSE,
    3: _R.CHILD,
    4: _R.OTHER_RELATIVE,
    5: _R.NON_RELATIVE,
    6: _R.BOARDER,
    7: _R.DOMESTIC_WORKER,
    8: _R.WORKER_RELATIVE,
}

#: Variable with the relation to the person in charge of the household in each year, and its
#: codes. From 1981 on, the variable is the condition in the household, and not in the family.
HOUSEHOLD_ROLE = {
    1976: (
        "V2107",
        {
            1: _R.HEAD,
            2: _R.SPOUSE,
            3: _R.CHILD,
            **dict.fromkeys((4, 5), _R.OTHER_RELATIVE),
            6: _R.NON_RELATIVE,
            7: _R.BOARDER,
            8: _R.DOMESTIC_WORKER,
            9: _R.HEAD,  # alone in a collective household
        },
    ),
    1977: ("V18", _ROLE_1977),
    1978: ("V2205", _ROLE_1977),
    1979: (
        "V2205",
        {
            1: _R.HEAD,
            2: _R.SPOUSE,
            **dict.fromkeys((3, 4), _R.CHILD),
            **dict.fromkeys(range(5, 9), _R.OTHER_RELATIVE),
            9: _R.NON_RELATIVE,
            10: _R.BOARDER,
            11: _R.DOMESTIC_WORKER,
            12: _R.WORKER_RELATIVE,
            13: _R.HEAD,  # alone in a collective household
            **dict.fromkeys(range(21, 33), _R.NON_RESIDENT),
        },
    ),
    (1981, 1990): ("V305", _ROLE_ANNUAL),
    (1992, ...): ("V0401", _ROLE_ANNUAL),
}

#: Variable of the years that have people who were present but do not live in the household,
#: with the code of these people. The code of the relation does not tell them apart.
NON_RESIDENT = {1976: "V2104", 1977: "V17", (1978, 1979): "V2204"}
_NON_RESIDENT_CODE = 3

# In most years the code is the number of years plus one.
_EDUCATION_RANGES = {code: code - 1 for code in range(1, 10)} | {10: 10, 11: 12}
_EDUCATION_EXACT = {code: code - 1 for code in range(1, 17)}

#: Variable with the schooling in each year, and the number of years that each code means.
EDUCATION_YEARS = {
    # Code 12 joins people without schooling and the few who did not answer.
    1976: ("V2511", {code: code for code in range(1, 9)} | {9: 10, 10: 12, 12: 0}),
    1977: ("V136", {code: code for code in range(9)} | {9: 10, 10: 12}),
    1978: ("V2511", _EDUCATION_RANGES),
    1979: ("V2507", _EDUCATION_RANGES),
    (1981, 1990): ("V318", _EDUCATION_RANGES),
    (1992, 2006): ("V4703", _EDUCATION_EXACT),
    (2007, ...): ("V4803", _EDUCATION_EXACT),
}

_P = EmploymentPosition

#: Codes of V4706, which IBGE computes since 1992.
_POSITION = {
    1: _P.EMPLOYEE_FORMAL,
    2: _P.STATUTORY,  # military
    3: _P.STATUTORY,
    4: _P.EMPLOYEE_INFORMAL,
    6: _P.DOMESTIC_FORMAL,
    7: _P.DOMESTIC_INFORMAL,
    9: _P.OWN_ACCOUNT,
    10: _P.EMPLOYER,
    11: _P.OWN_USE,
    12: _P.OWN_USE,
    13: _P.UNPAID,
}
#: Codes of V9008 and V9029, the position in agricultural and in other activities.
_POSITION_FARM = {
    **dict.fromkeys((1, 2, 3, 4), _P.EMPLOYEE),
    **dict.fromkeys((5, 6, 7), _P.OWN_ACCOUNT),
    **dict.fromkeys((8, 9, 10), _P.EMPLOYER),
    **dict.fromkeys((11, 12), _P.UNPAID),
    13: _P.OWN_USE,
    **dict.fromkeys((88, 99), _P.UNKNOWN),
}
_POSITION_NOT_FARM = {
    1: _P.EMPLOYEE,
    2: _P.DOMESTIC,
    3: _P.OWN_ACCOUNT,
    4: _P.EMPLOYER,
    5: _P.UNPAID,
    6: _P.UNPAID,
    7: _P.OWN_USE,
    9: _P.UNKNOWN,
}


class OldPosition(NamedTuple):
    """Variables and codes about the position in employment in a year before 1992."""

    position: str
    kinds: dict[int, EmploymentPosition]
    card: str
    with_card: int
    without_card: tuple[int, ...]
    occupation: str
    domestic: int
    activity: str
    #: Activities where most of the employees without a work card are statutory servants.
    public: tuple[int, ...]


# Social security, scientific institutes, public schools, legislature, courts, federal and state
# government, military and police. Most of the employees without a card in the municipal government
# were not statutory servants in 1990, the only year that asked it, so it is not here. The public
# health services only have a code of their own from 1981 on.
_PUBLIC_1976 = (612, 614, 631, 711, 712, 713, 714, *range(721, 730))
_PUBLIC_1981 = (611, 614, 621, 631, 711, 712, 713, 714, *range(721, 728))

_KINDS_1978 = {1: _P.EMPLOYEE, 2: _P.OWN_ACCOUNT, 3: _P.EMPLOYER, 4: _P.UNPAID}

POSITION_UNTIL_1990 = {
    1976: OldPosition(
        "V2307",
        {
            **dict.fromkeys((1, 4), _P.EMPLOYEE),
            **dict.fromkeys((2, 3, 5), _P.OWN_ACCOUNT),
            **dict.fromkeys((6, 7), _P.EMPLOYER),
            **dict.fromkeys((8, 9), _P.UNPAID),
        },
        *("V2316", 1, (2,), "V2304", 802, "V2305", _PUBLIC_1976),
    ),
    1977: OldPosition(
        "V69",
        {
            **dict.fromkeys((1, 2), _P.EMPLOYEE),
            **dict.fromkeys((3, 5, 6), _P.OWN_ACCOUNT),
            **dict.fromkeys((4, 7), _P.EMPLOYER),
            8: _P.UNPAID,
        },
        *("V103", 1, (2, 3), "V67", 802, "V68", _PUBLIC_1976),
    ),
    1978: OldPosition(
        *("V2413", _KINDS_1978),
        *("V2422", 1, (2, 3), "V2411", 802, "V2412", _PUBLIC_1976),
    ),
    1979: OldPosition(
        *("V2306", _KINDS_1978),
        *("V2317", 1, (2, 3), "V2304", 802, "V2305", _PUBLIC_1976),
    ),
    (1981, 1990): OldPosition(
        "V505",
        {
            0: _P.UNPAID,
            **dict.fromkeys((1, 2, 3, 4), _P.EMPLOYEE),
            **dict.fromkeys((5, 6), _P.OWN_ACCOUNT),
            **dict.fromkeys((7, 8), _P.EMPLOYER),
        },
        *("V506", 2, (4,), "V503", 805, "V504", _PUBLIC_1981),
    ),
}


class Sample(Columns):
    """Weights, and where the person lives."""

    weight = Variable(
        {
            1976: "V2997",
            1977: "V187",
            1978: "V2997",
            1979: "V2999",
            # IBGE labels the one of 1985 as revised after the census of 1991, but the total is
            # in line with the first weights of 1984 and 1986, and not with the revised ones.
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


class Membership(HouseholdIdentity):
    """The household of the person, and the relation to the person in charge of it."""

    @column
    def household_role(self) -> Values:
        """Relation to the person in charge of the household, with the same categories in every
        year. The condition in the household, and not in the family. BOARDER, DOMESTIC_WORKER
        and WORKER_RELATIVE live in the household, but IBGE leaves them out of its income. Until
        1979, NON_RESIDENT are the people who were there at the interview but do not live there.
        Someone alone in a collective household, such as a hotel, is HEAD
        """
        codes = self.recode(HOUSEHOLD_ROLE, _R.UNKNOWN)
        assert codes is not None
        presence = select_by_year(self.year, NON_RESIDENT)
        if presence is not None:
            codes = np.where(self.raw(presence) == _NON_RESIDENT_CODE, _R.NON_RESIDENT, codes)
        return HouseholdRole.categorical(codes)


class Demography(Columns):
    """Gender, age, race and education."""

    @column
    def gender(self) -> Values:
        """MALE or FEMALE. UNKNOWN in a few damaged records"""
        codes = self.recode(GENDER, Gender.UNKNOWN)
        assert codes is not None
        return Gender.categorical(codes)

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
        """Skin colour or race, as declared. In 1976, 1984 and 1985 only part of the
        sample was asked, and the others are UNKNOWN. INDIGENOUS exists since 1992
        """
        codes = self.recode(RACE, Race.UNKNOWN)
        return None if codes is None else Race.categorical(codes)

    @column
    def education_years(self) -> Values:
        """Completed years of schooling. Until 1990 the survey only has the ranges 9 to
        11, which becomes 10, and 12 or more, which becomes 12. From 1992 on, 15 means
        15 or more. From 1992 to 1995 it is missing for children under 10
        """
        years = self.recode(EDUCATION_YEARS, np.nan)
        assert years is not None
        return years.astype(np.float32)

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
            1976: "V2304",
            1977: "V67",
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
    def employment_position(self) -> Values | None:
        """Position in the main job of the reference week: employee with or without a work card,
        statutory servant, employer, own account and others. Missing for people who were not
        working. The statutory servants are an estimate until 1990
        """
        if self.year <= 1990:
            codes = self._position_until_1990()
        elif self.year == 2001:
            codes = self._position_in_2001()
        else:
            values = self.raw("V4706")
            codes = recode(values, _POSITION, _P.UNKNOWN)
            codes[np.isnan(values)] = np.nan
        return EmploymentPosition.categorical(codes)

    def _position_until_1990(self) -> np.ndarray:
        """Find the domestic workers by occupation, and the statutory servants by activity."""
        names = select_by_year(self.year, POSITION_UNTIL_1990)
        assert names is not None
        kind = recode(self.raw(names.position), names.kinds, _P.UNKNOWN)
        kind[np.isnan(self.raw(names.position))] = np.nan

        employee = kind == _P.EMPLOYEE
        card = self.raw(names.card)
        # The question was only for some of the employees in 1976. The others are partners,
        # who never had a card in the other years.
        without_card = np.isin(card, names.without_card) | np.isnan(card)
        domestic = self.raw(names.occupation) == names.domestic
        public = np.isin(self.raw(names.activity), names.public)
        return np.select(
            [
                ~employee,
                domestic & (card == names.with_card),
                domestic & without_card,
                card == names.with_card,
                without_card & public,
                without_card,
            ],
            [
                kind,
                _P.DOMESTIC_FORMAL,
                _P.DOMESTIC_INFORMAL,
                _P.EMPLOYEE_FORMAL,
                _P.STATUTORY,
                _P.EMPLOYEE_INFORMAL,
            ],
            _P.UNKNOWN,
        )

    def _position_in_2001(self) -> np.ndarray:
        """Compute what IBGE has in V4706 in the other years, from the original questions."""
        farm = recode(self.raw("V9008"), _POSITION_FARM, np.nan)
        other = recode(self.raw("V9029"), _POSITION_NOT_FARM, np.nan)
        kind = np.where(np.isnan(farm), other, farm)
        card = self.raw("V9042")
        statutory = (self.raw("V9034") == 2) | (self.raw("V9035") == 1)
        codes = np.select(
            [
                ~np.isin(kind, (_P.EMPLOYEE, _P.DOMESTIC)),
                (kind == _P.EMPLOYEE) & statutory,
                card == 2,
                card == 4,
            ],
            [
                kind,
                _P.STATUTORY,
                np.where(kind == _P.DOMESTIC, _P.DOMESTIC_FORMAL, _P.EMPLOYEE_FORMAL),
                np.where(kind == _P.DOMESTIC, _P.DOMESTIC_INFORMAL, _P.EMPLOYEE_INFORMAL),
            ],
            _P.UNKNOWN,
        )
        # The variable of the other years is only for people of 10 years or more.
        return np.where(self.raw("V8005") < 10, np.nan, codes)

    @column
    def social_class(self) -> Values | None:
        """EGP class, from the main occupation in the reference week and the position in it.
        Missing for people who were not working or only produced for their own use. Employers with
        more than ten employees are in class I from 1992 on, and in class IVA before
        """
        large = self.raw("V9048") == 0 if self.year >= 1992 else None
        return social_class(
            self.year, "annual", self.occupation_week, self.employment_position, large
        )

    @column
    def is_active(self) -> Values | None:
        """Whether the person was working or looking for work in the reference week"""
        if self.year < 1992 or self.year == 2001:
            return None
        return yes_no(self.raw("V4704"))

    @column
    def is_occupied(self) -> Values | None:
        """Whether the person was working in the reference week, if active"""
        if self.year < 1992 or self.year == 2001:
            return None
        # IBGE changed the label of V4805 in 2013, but it still is about the reference week.
        return yes_no(self.raw("V4705" if self.year <= 2006 else "V4805"))

    work_hours_class = Variable(
        {(1992, 1999): "V4707", (2002, ...): "V4707"},
        "Weekly hours in all jobs: 1 (up to 14), 2 (15 to 39), 3 (40 to 44), 4 (45 to 48), "
        "5 (49 or more)",
        missing=(6, 9),
        dtype=pd.Int8Dtype(),
    )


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

    income_work_main = Total(
        "Total of the main job",
        "income_work_main_money_fixed",
        "income_work_main_money_variable",
        "income_work_main_products",
    )

    income_work_other = Total(
        "Total of all the jobs except the main one",
        "income_work_secondary_money",
        "income_work_secondary_products",
        "income_work_extra_money",
        "income_work_extra_products",
    )

    income_work = Total("Total of all the jobs", "income_work_main", "income_work_other")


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
        "Retirement pensions. Includes survivor pensions in 1976 and in the continuous survey",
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
        {1977: "V95", 1979: "V2361", (1992, 1999): "V1273"},
        "Interest and other yields. From 2001 to 2015 the annual survey does not separate them "
        "from social programs, and they are in `income_other`",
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
        {
            1976: "V2366",
            1977: "V96",
            1979: "V2364",
            (1981, 1990): "V582",
            # The same variable held only investments until 1999. In 2001 IBGE began to count
            # in it the social programs, which soon became most of the records.
            (2001, ...): "V1273",
        },
        "Income that does not fit the other columns. From 2001 on, social programs such as Bolsa "
        "Escola and Bolsa Familia, together with interest and other yields",
    )

    income_social = Total(
        "Total of pensions and of the permanence bonus",
        "income_retirement",
        "income_pension",
        "income_permanence_bonus",
    )

    income_capital = Total(
        "Total of rents, investments and property sales",
        "income_rent",
        "income_investments",
        "income_property_sales",
    )

    income_misc = Total("Total of donations and other income", "income_donation", "income_other")


class Person(Sample, Demography, Work, IncomeFromWork, IncomeFromOtherSources, Membership):
    """Columns of the person files."""

    income = Total(
        "Total monthly income, in the currency of the year. Missing for people "
        "without income, and for people who did not declare some part of it",
        "income_work",
        "income_social",
        "income_capital",
        "income_misc",
    )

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
