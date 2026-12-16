"""The identifier of the household, which is in the person and in the household files."""

from __future__ import annotations

from ..surveys import YearRange, select_by_year
from .columns import Columns, Values, column

type Parts = tuple[str | tuple[str, ...], ...]

#: Variables that identify the household in each year. IBGE has no single variable for it. The
#: parts are the state, if the control number does not begin with it, the control number and
#: the series number. The files before 1981 have one number that ends with the person.
HOUSEHOLD_ID: dict[YearRange, Parts] = {
    1976: ("V1",),
    1977: ("V3",),
    (1978, 1979): ("V1",),
    (1981, 1982): ("V101",),
    1983: ("V102", "V103"),
    (1984, 1989): ("V101",),
    1990: ("V102", "V103"),
    (1992, 1995): ("UF", ("CONTROL", "CONTROLE"), "V0103"),  # the people of 1995 have CONTROLE
    (1996, 1999): ("UF", "V0102", "V0103"),
    (2001, 2015): ("V0102", "V0103"),
}

#: In 1976 to 1979 the number has two more digits at the end, with the number of the person.
#: They are 00 in the record of the household.
PERSON_DIGITS: dict[YearRange, int] = {(1976, 1979): 2}


class HouseholdIdentity(Columns):
    """The column that groups the people of a household, and joins them to its record."""

    @column
    def household_id(self) -> Values:
        """Number of the household, the same in the person and in the household files. It is only
        unique within a year and a survey: to follow years together, group by year and
        household_id
        """
        parts = select_by_year(self.year, HOUSEHOLD_ID)
        assert parts is not None
        return self.raw_id(parts, select_by_year(self.year, PERSON_DIGITS) or 0)
