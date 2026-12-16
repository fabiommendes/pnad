"""How to declare the columns that are computed from the raw variables.

A subclass of `Columns` declares each column as a `Variable`, when IBGE already
has it under some name in each year, as an `Income` or a `Total` of incomes, or
as a method decorated with `column`. All of them behave as cached attributes
that hold an array, or None if the survey did not have that information in the
year.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple, Self, overload

import numpy as np
import pandas as pd

from ..surveys import YearRange, select_by_year
from .layout import Layout

type Values = np.ndarray | pd.Categorical | pd.api.extensions.ExtensionArray
type Codes = Mapping[int, float]


class Column(ABC):
    """A column of the processed files, as a cached attribute of `Columns`."""

    name: str
    description: str

    @abstractmethod
    def compute(self, table: Columns) -> Values | None:
        """The values of the column, or None if it does not exist in the year."""

    def __set_name__(self, owner: type, name: str) -> None:
        if not self.description:
            raise TypeError(f"column {name} has no description")
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type) -> Self: ...
    @overload
    def __get__(self, instance: Columns, owner: type) -> Values | None: ...
    def __get__(self, instance, owner):
        if instance is None:
            return self
        if self.name not in instance.cache:
            instance.cache[self.name] = self.compute(instance)
        return instance.cache[self.name]


class column(Column):
    """Column computed by a method. The docstring is the description."""

    def __init__(self, method: Callable[..., Values | None]):
        self.method = method
        self.description = " ".join((method.__doc__ or "").split())

    def compute(self, table: Columns) -> Values | None:
        return self.method(table)


class Variable(Column):
    """Column stored in the original file, with a different name in each year.

    `missing` lists the codes of undeclared values. Values above `maximum` are errors, and
    become missing too.
    """

    def __init__(
        self,
        names: Mapping[YearRange, str],
        description: str,
        *,
        missing: tuple[int, ...] = (),
        maximum: float = np.inf,
        dtype: type | pd.api.extensions.ExtensionDtype = float,
    ):
        self.names = names
        self.description = description
        self.missing = missing
        self.maximum = maximum
        self.dtype = dtype

    def name_in(self, year: int) -> str | None:
        """Name of the raw variable in the year."""
        return select_by_year(year, self.names)

    def compute(self, table: Columns) -> Values | None:
        name = self.name_in(table.year)
        if name is None:
            return None
        values = table.raw(name)
        invalid = np.isin(values, self.missing) | (values > self.maximum)
        values = np.where(invalid, np.nan, values)
        if isinstance(self.dtype, pd.api.extensions.ExtensionDtype):
            return pd.Series(values, dtype=self.dtype).array
        return values.astype(self.dtype)


#
# INCOME
#
class Amounts(NamedTuple):
    """An income of each person.

    The value is NaN for people without that income, and for people who have it but did not
    declare how much. Only the second case makes the sum with other incomes unknown, so the
    mask `undeclared` tells them apart.
    """

    values: np.ndarray
    undeclared: np.ndarray

    @classmethod
    def total(cls, parts: Iterable[Amounts]) -> Amounts:
        """Sum that is missing if all the parts are, or if some part is undeclared."""
        values, masks = (np.stack(arrays) for arrays in zip(*parts, strict=True))
        undeclared = masks.any(axis=0)
        missing = np.isnan(values).all(axis=0) | undeclared
        return cls(np.where(missing, np.nan, np.nansum(values, axis=0)), undeclared)


class Money(Column):
    """Income in the currency of the year.

    The names of these columns, and only of them, begin with "income". `pnad.load` relies on
    that to know what to convert when the user asks for constant prices.
    """

    @abstractmethod
    def amounts(self, table: Columns) -> Amounts | None:
        """The income of each person, or None if the column does not exist in the year."""

    def compute(self, table: Columns) -> Values | None:
        amounts = self.amounts(table)
        return None if amounts is None else amounts.values


class Income(Money):
    """Income stored in the original file. The sum of several variables, if given.

    IBGE fills the field with nines when the person has that income but did not
    declare its value.

    `undeclared` is for the years when the code does not fill the field. Values above it are
    sums where IBGE added the code to the income of somebody else.
    """

    def __init__(
        self,
        names: Mapping[YearRange, str | tuple[str, ...]],
        description: str,
        *,
        undeclared: Mapping[YearRange, int] | None = None,
    ):
        self.names = names
        self.description = description
        self.undeclared = undeclared or {}

    def amounts(self, table: Columns) -> Amounts | None:
        names = select_by_year(table.year, self.names)
        if names is None:
            return None
        if isinstance(names, str):
            names = (names,)
        code = select_by_year(table.year, self.undeclared)
        return Amounts.total(table.raw_income(name, code) for name in names)


class Total(Money):
    """Sum of other income columns, skipping the ones that do not exist in the year."""

    def __init__(self, description: str, *parts: str):
        self.description = description
        self.parts = parts

    def amounts(self, table: Columns) -> Amounts | None:
        columns = [getattr(type(table), part) for part in self.parts]
        parts = [part for each in columns if (part := each.amounts(table)) is not None]
        return Amounts.total(parts) if parts else None


#
# TABLES
#
class Columns:
    """The columns of one survey file."""

    def __init__(self, year: int, frame: pd.DataFrame, layout: Layout):
        self.year = year
        self.cache: dict[str, Values | None] = {}
        self._frame = frame
        self._layout = layout

    @classmethod
    def descriptions(cls) -> dict[str, str]:
        """Description of all the columns, in the order of declaration."""
        found = {}
        for base in reversed(cls.__mro__):
            found |= {k: v.description for k, v in vars(base).items() if isinstance(v, Column)}
        return found

    def to_frame(self) -> pd.DataFrame:
        """All the columns that exist in the year."""
        values = {name: getattr(self, name) for name in self.descriptions()}
        return pd.DataFrame({k: v for k, v in values.items() if v is not None})

    def raw(self, name: str) -> np.ndarray:
        """A raw variable as floats, with NaN where it is blank."""
        return self._frame[name].to_numpy(dtype=float, na_value=np.nan)

    def raw_id(self, parts: Sequence[str | tuple[str, ...]], drop: int = 0) -> np.ndarray:
        """Join raw variables into one integer, writing each one with the size it has in the file.

        A part given as a tuple has several names, and the file has only one of them. `drop` is
        the number of digits to remove from the end of the number.
        """
        number = np.zeros(len(self._frame), dtype=np.int64)
        for part in parts:
            name = part if isinstance(part, str) else next(n for n in part if n in self._layout)
            values = self.raw(name)
            if np.isnan(values).any():
                raise ValueError(f"{name} is blank in some records, so it cannot identify them")
            number = number * 10 ** self._layout[name].size + values.astype(np.int64)
        return number // 10**drop

    def raw_income(self, name: str, code: int | None = None) -> Amounts:
        """A raw income, where `code` or a field full of nines means undeclared."""
        values = self.raw(name)
        undeclared = values >= (code or 10 ** self._layout[name].size - 1)
        return Amounts(np.where(undeclared, np.nan, values), undeclared)

    def recode(
        self, variables: Mapping[YearRange, tuple[str, Codes]], default: float
    ) -> np.ndarray | None:
        """Replace the codes of a variable, given its name and its codes in each year.

        Anything that is not a known code becomes the default.
        """
        variable = select_by_year(self.year, variables)
        if variable is None:
            return None
        name, codes = variable
        return recode(self.raw(name), codes, default)


def recode(values: np.ndarray, codes: Codes, default: float) -> np.ndarray:
    """Replace the codes. Anything that is not a known code becomes the default."""
    result = np.full(len(values), default, dtype=float)
    for code, replacement in codes.items():
        result[values == code] = replacement
    return result


def yes_no(values: np.ndarray) -> pd.api.extensions.ExtensionArray:
    """Convert the codes 1 (yes) and 2 (no). Anything else is missing."""
    return pd.array(recode(values, {1: 1, 2: 0}, np.nan), dtype="boolean")
