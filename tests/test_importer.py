from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pnad.build import importer
from pnad.build.importer import read_records
from pnad.build.layout import Layout, Variable

PADDING = " " * 30  # lines shorter than 20 characters are end-of-file marks


def layout_of(**sizes: int) -> Layout:
    layout, start = {}, 0
    for name, size in sizes.items():
        layout[name] = Variable(name, start, size)
        start += size
    return layout


def read_field(text: str, year: int = 2001) -> tuple[Any, int]:
    """Parse one field. Return its value and the number of invalid values."""
    line = (text + PADDING).encode()
    frame, report = read_records([line], year, "person", layout_of(X=len(text)))
    return frame["X"][0], sum(report.invalid_values.values())


@given(st.lists(st.tuples(st.integers(0, 10**12 - 1), st.none() | st.integers(0, 99)), min_size=1))
def test_numbers_survive_the_round_trip(rows):
    lines = [f"{a:012}{'' if b is None else b:>2}{PADDING}\r\n".encode() for a, b in rows]

    frame, report = read_records(lines, 2001, "person", layout_of(A=12, B=2))

    assert frame["A"].tolist() == [a for a, _ in rows]
    assert [None if pd.isna(b) else b for b in frame["B"]] == [b for _, b in rows]
    assert report.records == len(rows)


@pytest.mark.parametrize("text", ["     ", "    -", "    .", "-0001"])
def test_missing_values(text):
    value, invalid = read_field(text)
    assert pd.isna(value)
    assert invalid == 0


@pytest.mark.parametrize("text", ["1 2 3", "12*45"])
def test_garbage_is_missing_and_reported(text):
    value, invalid = read_field(text)
    assert pd.isna(value)
    assert invalid == 1


@pytest.mark.parametrize(("text", "value"), [("  12 ", 12), ("00012", 12), ("012.5", 12.5)])
def test_number_formats(text, value):
    assert read_field(text) == (value, 0)


def test_fields_too_wide_for_a_float_are_text():
    assert read_field("00123456789012345678")[0] == "00123456789012345678"


def test_chunks_do_not_lose_records(monkeypatch):
    monkeypatch.setattr(importer, "CHUNK_SIZE", 3)
    lines = [f"{i:02}{PADDING}".encode() for i in range(10)]

    frame, _ = read_records(lines, 2001, "person", layout_of(X=2))

    assert frame["X"].tolist() == list(range(10))


def test_end_of_file_mark_is_not_a_record():
    lines = [b"01" + PADDING.encode(), b"\x1a"]
    frame, report = read_records(lines, 2001, "person", layout_of(X=2))
    assert len(frame) == 1
    assert report.short_lines == [2]


@pytest.mark.parametrize(
    ("year", "marker", "kind", "expected"),
    [
        (1978, "V2", "household", [1]),
        (1978, "V2", "person", [2]),  # record 3 is someone who died in the past year
        (1985, "V100", "household", [1]),
        (1985, "V100", "person", [3]),
    ],
)
def test_files_with_mixed_records_are_split(year, marker, kind, expected):
    lines = [f"{i}{PADDING}".encode() for i in (1, 2, 3)]
    frame, _ = read_records(lines, year, kind, layout_of(**{marker: 1}))
    assert frame[marker].tolist() == expected


def test_lines_of_1976_with_the_wrong_length_are_dropped():
    lines = [b"2".ljust(410), b"2".ljust(409)]
    frame, report = read_records(lines, 1976, "person", layout_of(V91=1))
    assert len(frame) == 1
    assert report.damaged_lines == [2]
