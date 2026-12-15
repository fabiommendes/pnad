"""How to declare the columns that are computed from the raw variables.

A subclass of `Columns` declares each column as a `Variable`, when IBGE already
has it under some name in each year, or as a method decorated with `column`.
Both behave as cached attributes that hold an array, or None if the survey did
not have that information in the year.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Self, overload

import numpy as np
import pandas as pd

from ..years import YearRange, select_by_year
from .layout import Layout

type Values = np.ndarray | pd.Categorical | pd.api.extensions.ExtensionArray
type Names = Mapping[YearRange, str]


class column:
    """Column computed by a method. The docstring is the description."""

    def __init__(self, compute: Callable[..., Values | None]):
        self.compute = compute
        self.description = " ".join((compute.__doc__ or "").split())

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


class Variable(column):
    """Column stored in the original file, with a different name in each year.

    `missing` lists the codes of undeclared values. Values above `maximum` are errors, and
    become missing too.
    """

    def __init__(
        self,
        names: Names,
        description: str,
        *,
        missing: tuple[int, ...] = (),
        maximum: float = np.inf,
        dtype: type | pd.api.extensions.ExtensionDtype = float,
    ):
        self.names = names
        self.description = description
        self.missing = missing
        self.dtype = dtype

        def compute(table: Columns) -> Values | None:
            name = self.name_in(table.year)
            if name is None:
                return None
            values = table.raw(name)
            values = np.where(np.isin(values, missing) | (values > maximum), np.nan, values)
            if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                return pd.Series(values, dtype=dtype).array
            return values.astype(dtype)

        self.compute = compute

    def name_in(self, year: int) -> str | None:
        """Name of the raw variable in the year."""
        return select_by_year(year, self.names)


class Income(column):
    """Income in the currency of the year. The sum of several variables, if given.

    IBGE fills the field with nines when the person has that income but did not
    declare its value. An undeclared part makes the sum undeclared too.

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
        self.description = description

        def compute(table: Columns) -> Values | None:
            selected = select_by_year(table.year, names)
            if selected is None:
                return None
            parts = (selected,) if isinstance(selected, str) else selected
            code = select_by_year(table.year, undeclared or {})
            values, masks = zip(*(table.raw_income(name, code) for name in parts), strict=True)
            return table.add(self.name, values, masks)

        self.compute = compute


class Total(column):
    """Sum of other income columns, skipping the ones that do not exist in the year."""

    def __init__(self, description: str, *parts: str):
        self.description = description
        self.compute = lambda table: table.total(self.name, *parts)


class Columns:
    """The columns of one survey file."""

    def __init__(self, year: int, frame: pd.DataFrame, layout: Layout):
        self.year = year
        self.cache: dict[str, Values | None] = {}
        self._frame = frame
        self._layout = layout
        self._undeclared: dict[str, np.ndarray] = {}

    @classmethod
    def descriptions(cls) -> dict[str, str]:
        """Description of all the columns, in the order of declaration."""
        found = {}
        for base in reversed(cls.__mro__):
            found |= {k: v.description for k, v in vars(base).items() if isinstance(v, column)}
        return found

    def to_frame(self) -> pd.DataFrame:
        """All the columns that exist in the year."""
        values = {name: getattr(self, name) for name in self.descriptions()}
        return pd.DataFrame({k: v for k, v in values.items() if v is not None})

    def raw(self, name: str) -> np.ndarray:
        """A raw variable as floats, with NaN where it is blank."""
        return self._frame[name].to_numpy(dtype=float, na_value=np.nan)

    def raw_income(self, name: str, code: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The values of a raw income, and the mask of the undeclared ones."""
        values = self.raw(name)
        undeclared = values >= (code or 10 ** self._layout[name].size - 1)
        return np.where(undeclared, np.nan, values), undeclared

    def total(self, name: str, *parts: str) -> np.ndarray | None:
        """Sum of income columns, skipping the ones that do not exist in the year.

        The total is missing if all the parts are, or if some part is undeclared.
        """
        arrays = {part: getattr(self, part) for part in parts}
        present = [part for part, values in arrays.items() if values is not None]
        if not present:
            return None
        return self.add(
            name, [arrays[part] for part in present], [self._undeclared[part] for part in present]
        )

    def add(self, name: str, values, undeclared) -> np.ndarray:
        """Sum the arrays, and take note of the undeclared totals of the column `name`."""
        stack = np.stack(values)
        mask = np.any(undeclared, axis=0)
        self._undeclared[name] = mask
        return np.where(np.isnan(stack).all(axis=0) | mask, np.nan, np.nansum(stack, axis=0))


def recode(values: np.ndarray, codes: dict, default: float) -> np.ndarray:
    """Replace the codes. Anything that is not a known code becomes the default."""
    result = np.full(len(values), default, dtype=float)
    for code, replacement in codes.items():
        result[values == code] = replacement
    return result
