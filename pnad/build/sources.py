"""Find the original IBGE files inside a directory with one folder per year.

A folder holds the files as they were published (zip archives, since 2013) or
the older text files compressed with gzip. Its name may start with an
underscore, as in ``_1983``.
"""

from __future__ import annotations

import gzip
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from .layout import Kind, Layout, parse_dictionary, parse_sas

PREFIX = {"person": "pes", "household": "dom"}

#: Positions that are wrong in the documentation of IBGE, counted from zero. The documented
#: position of V410 in 1986 leaves out its first digit and includes V411.
CORRECT_STARTS = {(1986, "household"): {"V410": 62}}


class SourceNotFound(FileNotFoundError):
    """The directory does not have the file of some year."""


@contextmanager
def open_records(root: Path, year: int, kind: Kind) -> Iterator[Iterable[bytes]]:
    """Open the file with the records. Before 1992 it holds both kinds of record."""
    name = PREFIX[kind]
    for folder in _folders(root, year):
        for stem in (f"{name}{year}", f"pnad{year}"):
            if (path := folder / f"{stem}.txt.gz").exists():
                with gzip.open(path) as fd:
                    yield fd
                return
            if (path := folder / f"{stem}.txt").exists():
                with path.open("rb") as fd:
                    yield fd
                return
        for archive, member in _members(folder, "Dados*.zip", f"{name}{year}.txt"):
            with zipfile.ZipFile(archive) as file, file.open(member) as fd:
                yield fd
            return
    raise SourceNotFound(f"no {kind} records of {year} in {root}")


def read_layout(root: Path, year: int, kind: Kind) -> Layout:
    """Parse the layout in the documentation of the survey, and correct its mistakes."""
    layout = _documented_layout(root, year, kind)
    for name, start in CORRECT_STARTS.get((year, kind), {}).items():
        layout[name] = replace(layout[name], start=start)
    return layout


def _documented_layout(root: Path, year: int, kind: Kind) -> Layout:
    name = PREFIX[kind]
    for folder in _folders(root, year):
        if (path := folder / f"{name}{year}.sas").exists():
            return parse_sas(path.read_text("latin1"))
        if (path := folder / "dic-all.txt").exists():
            return parse_dictionary(path.read_text("utf-8"), kind)
        for archive, member in _members(folder, "Dicion*.zip", f"input {name}{year}.sas"):
            with zipfile.ZipFile(archive) as file:
                return parse_sas(file.read(member).decode("latin1"))
    raise SourceNotFound(f"no layout of the {kind} file of {year} in {root}")


def _folders(root: Path, year: int) -> list[Path]:
    return [path for name in (f"{year}", f"_{year}") if (path := root / name).is_dir()]


def _members(folder: Path, pattern: str, name: str) -> Iterator[tuple[Path, str]]:
    """Archive members with the given file name, in any directory and letter case."""
    for archive in sorted(folder.glob(pattern)):
        with zipfile.ZipFile(archive) as file:
            for member in file.namelist():
                if member.rpartition("/")[2].lower() == name.lower():
                    yield archive, member
