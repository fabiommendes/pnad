"""Find the original IBGE files.

The records are read from a copy of the IBGE site, without any change to its files. The annual
survey has one folder per year, and the folder ``reponderacao_2001_2012`` with the files that
have the revised weights. PNAD Contínua has one folder per year inside ``continuous``.

The layouts of the annual survey come from another directory, where the documentation was
converted to text. The name of a year there may start with an underscore, as in ``_1983``.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from itertools import chain
from pathlib import Path

from ..surveys import Kind, Survey
from .layout import Layout, parse_dictionary, parse_sas

#: Weights for bootstrap estimates of the variance. The 200 of them take most of the file.
REPLICATE_WEIGHT = re.compile(r"V1032\d{3}")

PREFIX = {"person": "pes", "household": "dom"}

#: Folder with the files that IBGE published again, with weights revised after the 2010 census.
REWEIGHTED = "reponderacao_2001_2012"

#: Names of the files with the records. Before 1992 a file holds both kinds, and 1983 and 1988
#: have one file for each region.
MIXED_RECORDS = re.compile(r"PNA?D\d+(BR|N|RM\d)?(\.(TXT|DAT))?", re.IGNORECASE)
RECORDS = {
    "person": re.compile(r"P(ES|ESSOAS?)?\d+(BR)?(\.(TXT|DAT))?", re.IGNORECASE),
    "household": re.compile(r"D(OM|OMICILIOS?)?\d+(BR)?(\.(TXT|DAT))?", re.IGNORECASE),
}

#: Positions that are wrong in the documentation of IBGE, counted from zero. The documented
#: position of V410 in 1986 leaves out its first digit and includes V411.
CORRECT_STARTS = {(1986, "household"): {"V410": 62}}

type Opener = Callable[[], AbstractContextManager[Iterable[bytes]]]


class SourceNotFound(FileNotFoundError):
    """The directory does not have the file of some year."""


def open_records(
    root: Path, year: int, kind: Kind, survey: Survey
) -> AbstractContextManager[Iterable[bytes]]:
    """Open the file with the records.

    Before 1992 the annual file holds both kinds of record. The continuous one has people only.
    """
    if survey == "annual":
        return _open_annual_records(root, year, kind)
    return _open_continuous_records(root, year)


def read_layout(root: Path, year: int, kind: Kind, survey: Survey) -> Layout:
    """Parse the layout in the documentation of IBGE, and correct its mistakes."""
    if survey == "annual":
        return _annual_layout(root, year, kind)
    return _continuous_layout(root, year)


#
# ANNUAL SURVEY
#
@contextmanager
def _open_annual_records(root: Path, year: int, kind: Kind) -> Iterator[Iterable[bytes]]:
    name = MIXED_RECORDS if year < 1992 else RECORDS[kind]
    with ExitStack() as stack:
        files = [stack.enter_context(open_()) for open_ in _annual_files(root, year, name)]
        if not files:
            raise SourceNotFound(f"no {kind} records of {year} in {root}")
        yield chain.from_iterable(files)


def _annual_files(root: Path, year: int, name: re.Pattern[str]) -> Iterator[Opener]:
    """The files with that name, in the folder of the year or in its archives."""
    archives = sorted((root / REWEIGHTED).glob(f"PNAD_reponderado_{year}*.zip"))
    for archive in archives or sorted((root / f"{year}").glob("Dados*.zip")):
        with zipfile.ZipFile(archive) as file:
            members = sorted(file.namelist())
        for member in members:
            if name.fullmatch(member.rpartition("/")[2]):
                yield partial(_open_member, archive, member)
    for path in sorted((root / f"{year}").glob("*.DAT")):
        if name.fullmatch(path.name):
            yield partial(path.open, "rb")


@contextmanager
def _open_member(archive: Path, member: str) -> Iterator[Iterable[bytes]]:
    with zipfile.ZipFile(archive) as file, file.open(member) as fd:
        yield fd


def _annual_layout(root: Path, year: int, kind: Kind) -> Layout:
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


#
# PNAD CONTÍNUA
#
@contextmanager
def _open_continuous_records(root: Path, year: int) -> Iterator[Iterable[bytes]]:
    """Open the file of PNAD Contínua, which has people only."""
    path = _continuous_file(root, year, f"PNADC_{year}_visita{_visit(year)}*.zip")
    with zipfile.ZipFile(path) as file:
        (member,) = (name for name in file.namelist() if name.lower().endswith(".txt"))
        with file.open(member) as fd:
            yield fd


def _continuous_layout(root: Path, year: int) -> Layout:
    """Parse the layout of PNAD Contínua, without the replicate weights."""
    source = _continuous_file(root, year, f"input_PNADC_*_visita{_visit(year)}*.txt").read_bytes()
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError:
        text = source.decode("latin1")
    return {
        name: variable
        for name, variable in parse_sas(text).items()
        if not REPLICATE_WEIGHT.fullmatch(name)
    }


def _visit(year: int) -> int:
    """Which of the five visits to each household is in the file of PNAD Contínua.

    The pandemic disrupted the first visits of 2020 and 2021, and IBGE did not publish them.
    """
    return 5 if year in (2020, 2021) else 1


def _continuous_file(root: Path, year: int, pattern: str) -> Path:
    found = sorted((root / "continuous" / f"{year}").glob(pattern))
    if len(found) != 1:
        raise SourceNotFound(f"expected one file {pattern} of {year} in {root}, found {found}")
    return found[0]
