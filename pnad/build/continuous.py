"""Columns of PNAD Contínua, the survey that replaced the annual PNAD.

The columns have the names and codes of the annual survey. IBGE publishes one file per year
with the first visit to each household, when it asks about all the sources of income.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..enums import EmploymentPosition, Gender, HouseholdRole, Race
from ..surveys import YearRange
from .columns import Columns, Income, Total, Values, Variable, column, recode, yes_no
from .employment import social_class
from .state import CURRENT, decode_states


def _income_question(
    *, old: tuple[str, ...], new: tuple[str, ...]
) -> dict[YearRange, tuple[str, ...]]:
    """Variables of an income from other sources, in each year.

    The questions changed in October 2015, so the file of that year has both sets of variables.
    Each person has only one of them.
    """
    return {(2012, 2014): old, 2015: old + new, (2016, ...): new}


class _Common(Columns):
    """Columns of people and of households."""

    @column
    def household_id(self) -> Values:
        """Number of the household, the same in the person and in the household files. It is only
        unique within a year and a survey: to follow years together, group by year and
        household_id
        """
        return self.raw_id(("UPA", "V1008", "V1014"))

    weight = Variable({(..., ...): "V1032"}, "Number of people or households it represents")
    quarter = Variable(
        {(..., ...): "TRIMESTRE"},
        "Quarter of the interview, from 1 to 4. Only in the continuous survey",
        dtype=np.int8,
    )

    @column
    def state(self) -> Values:
        """State"""
        return decode_states(self.raw("UF"), CURRENT)


class ContinuousPerson(_Common):
    """Columns of the people."""

    @column
    def gender(self) -> Values:
        """MALE or FEMALE"""
        codes = {1: Gender.MALE, 2: Gender.FEMALE}
        return Gender.categorical(recode(self.raw("V2007"), codes, Gender.UNKNOWN))

    @column
    def household_role(self) -> Values:
        """Relation to the person in charge of the household. BOARDER, DOMESTIC_WORKER and
        WORKER_RELATIVE live in the household, but IBGE leaves them out of its income
        """
        R = HouseholdRole
        codes = {
            1: R.HEAD,
            **dict.fromkeys((2, 3), R.SPOUSE),  # 3 is the same sex
            **dict.fromkeys((4, 5, 6), R.CHILD),  # of both, of the head only, stepchild
            **dict.fromkeys(range(7, 15), R.OTHER_RELATIVE),
            **dict.fromkeys((15, 16), R.NON_RELATIVE),  # agregado, convivente
            17: R.BOARDER,
            18: R.DOMESTIC_WORKER,
            19: R.WORKER_RELATIVE,
        }
        return R.categorical(recode(self.raw("V2005"), codes, R.UNKNOWN))

    age = Variable({(..., ...): "V2009"}, "Age in years", maximum=130, dtype=np.float32)

    @column
    def race(self) -> Values:
        """Skin colour or race, as declared"""
        codes = {1: Race.WHITE, 2: Race.BLACK, 3: Race.ASIAN, 4: Race.BROWN, 5: Race.INDIGENOUS}
        return Race.categorical(recode(self.raw("V2010"), codes, Race.UNKNOWN))

    @column
    def education_years(self) -> Values:
        """Completed years of schooling, with eight years of primary school"""
        # VD3005 counts nine years of primary school, and the first one is the old literacy class.
        # Without the shift, the peaks of 4, 8, 11 and 15 years are one year after the annual ones.
        return np.maximum(self.raw("VD3005") - 1, 0).astype(np.float32)

    occupation_week = Variable(
        {(..., ...): "V4010"},
        "Code of the main occupation in the reference week",
        dtype=pd.Int32Dtype(),
    )
    occupation_secondary = Variable(
        {(..., ...): "V4041"}, "Code of the occupation in the second job", dtype=pd.Int32Dtype()
    )

    @column
    def employment_position(self) -> Values:
        """Position in the main job of the reference week: employee with or without a work card,
        statutory servant, employer, own account and others. Missing for people who were not
        working
        """
        P = EmploymentPosition
        codes = {
            **dict.fromkeys((1, 5), P.EMPLOYEE_FORMAL),  # private and public
            **dict.fromkeys((2, 6), P.EMPLOYEE_INFORMAL),
            3: P.DOMESTIC_FORMAL,
            4: P.DOMESTIC_INFORMAL,
            7: P.STATUTORY,
            8: P.EMPLOYER,
            9: P.OWN_ACCOUNT,
            10: P.UNPAID,
        }
        values = self.raw("VD4009")
        return P.categorical(np.where(np.isnan(values), np.nan, recode(values, codes, P.UNKNOWN)))

    @column
    def social_class(self) -> Values:
        """EGP class, from the main occupation in the reference week and the position in it.
        Missing for people who were not working. Employers with more than ten employees are in
        class I
        """
        large = self.raw("V4016") >= 3
        return social_class(
            self.year, "continuous", self.occupation_week, self.employment_position, large
        )

    @column
    def is_active(self) -> Values:
        """Whether the person was working or looking for work in the reference week"""
        return yes_no(self.raw("VD4001"))

    @column
    def is_occupied(self) -> Values:
        """Whether the person was working in the reference week, if active"""
        return yes_no(self.raw("VD4002"))

    work_hours_class = Variable(
        {(..., ...): "VD4013"}, "Weekly hours in all jobs", dtype=pd.Int8Dtype()
    )

    income_work_main_money_fixed = Income({(..., ...): "V403312"}, "Main job: money")
    income_work_main_products = Income(
        {(..., ...): "V403322"}, "Main job: value of the products received"
    )
    income_work_secondary_money = Income({(..., ...): "V405012"}, "Second job: money")
    income_work_secondary_products = Income(
        {(..., ...): "V405022"}, "Second job: value of the products received"
    )
    income_work_extra_money = Income({(..., ...): "V405812"}, "Other jobs: money")
    income_work_extra_products = Income(
        {(..., ...): "V405822"}, "Other jobs: value of the products received"
    )
    income_work_main = Total(
        "Total of the main job", "income_work_main_money_fixed", "income_work_main_products"
    )
    income_work_other = Total(
        "Total of all the jobs except the main one",
        "income_work_secondary_money",
        "income_work_secondary_products",
        "income_work_extra_money",
        "income_work_extra_products",
    )
    income_work = Total("Total of all the jobs", "income_work_main", "income_work_other")

    # The new question joins the two kinds of pension, so there is no `income_pension`.
    income_retirement = Income(
        _income_question(old=("V500111", "V500211", "V500311", "V500411"), new=("V5004A2",)),
        "Retirement and survivor pensions",
    )
    income_rent = Income(_income_question(old=("V500611",), new=("V5007A2",)), "Rents")
    income_investments = Income(
        _income_question(old=("V501211", "V501311"), new=("V5008A2",)),
        "Interest, other yields and scholarships",
    )
    income_donation = Income(
        _income_question(old=("V500511", "V500711"), new=("V5006A2",)), "Alimony and donations"
    )
    income_programs = Income(
        _income_question(
            old=("V500811", "V500911", "V501011", "V501111"),
            new=("V5001A2", "V5002A2", "V5003A2", "V5005A2"),
        ),
        "Social programs (BPC, Bolsa Familia and others) and unemployment insurance. "
        "Only in the continuous survey",
    )
    income_social = Total("Total of pensions", "income_retirement")
    income_capital = Total("Total of rents and investments", "income_rent", "income_investments")
    income_misc = Total(
        "Total of donations and social programs", "income_donation", "income_programs"
    )
    income = Total(
        "Total monthly income", "income_work", "income_social", "income_capital", "income_misc"
    )
    income_household = Income({(..., ...): "VD5007"}, "Total monthly income of the household")
    income_household_per_capita = Income({(..., ...): "VD5008"}, "Household income per resident")


class ContinuousHousehold(_Common):
    """Columns of the households, computed from the record of the person in charge."""

    residents = Variable({(..., ...): "V2001"}, "Number of residents", dtype=np.float32)
    income = Income({(..., ...): "VD5007"}, "Total monthly income of the residents")


def households(people: pd.DataFrame) -> pd.DataFrame:
    """The raw records that describe the households: the ones of the person in charge of each."""
    return people[people["V2005"] == 1].reset_index(drop=True)
