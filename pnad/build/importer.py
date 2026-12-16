"""Read the fixed-width IBGE files into data frames of raw variables.

The result keeps the names and codes of the original survey. Fields that are
blank, a dash, a dot or -1 are missing values.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice

import numpy as np
import pandas as pd

from ..surveys import Kind
from .layout import Field, Layout

CHUNK_SIZE = 50_000
MAX_DIGITS = 15  # float64 holds these integers exactly; wider fields are text
MIN_LENGTH = 20  # shorter lines are end-of-file marks
SPACE, ZERO, NINE = b" 09"

#: Length of the intact lines in the 1976 file. In the others, some characters are lost or
#: two records are joined, so the fields are out of place. Some of them would weigh as much
#: as 900 thousand people.
LINE_LENGTHS_1976 = frozenset({101, 410, 441, 444, 448})

#: Damaged lines that have the length of an intact one.
DAMAGED_LINES = {1976: frozenset({37375}), 1981: frozenset({16074})}


@dataclass
class ImportReport:
    """What the importer dropped or could not read."""

    records: int = 0
    short_lines: list[int] = field(default_factory=list)
    damaged_lines: list[int] = field(default_factory=list)
    invalid_values: dict[str, int] = field(default_factory=dict)


def record_type(year: int, kind: Kind) -> tuple[str, bytes] | None:
    """Variable and code that tell the `kind` of record, if the file mixes them.

    Files from 1992 on are split by kind, and 1977 and PNAD Contínua have people only.
    """
    if year >= 1992 or year == 1977:
        return None
    if kind == "household":
        code = b"1"
    else:
        # In 1978 there is also a type 3: people who died in the past year.
        code = b"2" if year < 1981 else b"3"
    name = "V91" if year == 1976 else "V2" if year < 1981 else "V100"
    return name, code


def read_records(
    lines: Iterable[bytes], year: int, kind: Kind, layout: Layout
) -> tuple[pd.DataFrame, ImportReport]:
    """Read all the records of the given kind."""
    report = ImportReport()
    selected = _select_lines(lines, year, kind, layout, report)
    width = max(variable.stop for variable in layout.values())

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in layout}
    while chunk := list(islice(selected, CHUNK_SIZE)):
        report.records += len(chunk)
        text = b"".join(line[:width].ljust(width) for line in chunk)
        chars = np.frombuffer(text, dtype=np.uint8).reshape(len(chunk), width)
        for variable in layout.values():
            chunks[variable.name].append(_parse_column(chars, variable, report))

    return pd.DataFrame({name: _join(arrays) for name, arrays in chunks.items()}), report


def _select_lines(
    lines: Iterable[bytes], year: int, kind: Kind, layout: Layout, report: ImportReport
) -> Iterator[bytes]:
    marker = record_type(year, kind)
    position = layout[marker[0]].start if marker else 0
    for number, line in enumerate(lines, start=1):
        line = line.rstrip(b"\r\n")
        if len(line) <= max(position, MIN_LENGTH):
            report.short_lines.append(number)
        elif number in DAMAGED_LINES.get(year, ()) or (
            year == 1976 and len(line) not in LINE_LENGTHS_1976
        ):
            report.damaged_lines.append(number)
        elif marker is None or line[position : position + 1] == marker[1]:
            yield line


def _parse_column(chars: np.ndarray, variable: Field, report: ImportReport) -> np.ndarray:
    """Parse a column as float64 with NaN, or as objects if it holds text."""
    cells = chars[:, variable.start : variable.stop]
    if variable.size > MAX_DIGITS:
        return _as_text(cells)
    digit = (cells >= ZERO) & (cells <= NINE)
    blank = cells == SPACE

    value = np.zeros(len(cells))
    for i in range(cells.shape[1]):
        value = np.where(digit[:, i], value * 10 + (cells[:, i] - ZERO), value)
    value[~digit.any(axis=1)] = np.nan

    # Rows with anything else than digits surrounded by blanks take the slow path.
    inner_blank = (np.diff(digit.astype(np.int8), axis=1) == 1).sum(axis=1) + digit[:, 0] > 1
    odd = np.flatnonzero(~(digit | blank).all(axis=1) | inner_blank)
    if not len(odd):
        return value
    texts = [cells[i].tobytes().strip() for i in odd]
    if sum(any(c in b"ABCDEFGHIJKLMNOPQRSTUVWXYZ" for c in t) for t in texts) > len(texts) / 2:
        return _as_text(cells)
    for i, text in zip(odd, texts, strict=True):
        try:
            # Some files from 1992 to 1999 write missing values as -1.
            value[i] = number if (number := float(text)) >= 0 else np.nan
        except ValueError:
            value[i] = np.nan
            if text.strip(b"-."):  # a dash or a dot alone means "not applicable"
                report.invalid_values[variable.name] = (
                    report.invalid_values.get(variable.name, 0) + 1
                )
    return value


def _as_text(cells: np.ndarray) -> np.ndarray:
    return np.array([cell.tobytes().decode("latin1").strip() or None for cell in cells], object)


def _join(arrays: list[np.ndarray]) -> np.ndarray | pd.Series:
    """Join the chunks and use the smallest type that holds the values."""
    if not arrays:
        return np.array([], dtype=float)
    if any(a.dtype == object for a in arrays):
        texts = [
            a
            if a.dtype == object
            else np.array([None if np.isnan(x) else f"{x:g}" for x in a], object)
            for a in arrays
        ]
        return pd.Series(np.concatenate(texts), dtype="string")
    values = np.concatenate(arrays)
    valid = values[~np.isnan(values)]
    if (valid != np.floor(valid)).any():
        return values
    return pd.to_numeric(pd.Series(values).astype("Int64"), downcast="integer")
