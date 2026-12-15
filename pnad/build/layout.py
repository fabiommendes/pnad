"""Record layouts: where each variable sits in the fixed-width IBGE files.

IBGE documents the layouts in two formats. From 1992 on there is a SAS input
program per file. Before that, a text dictionary (``dic-all.txt``) describes
household and person records together.

The parsed layouts are stored as CSV files in ``pnad/layouts``, so a build does
not depend on parsing the documentation again.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from ..years import Survey, file_stem

Kind = Literal["person", "household"]
KINDS: tuple[Kind, ...] = ("person", "household")


@dataclass(frozen=True)
class Variable:
    """A variable of the original file. `start` counts from zero."""

    name: str
    start: int
    size: int
    label: str = ""

    @property
    def stop(self) -> int:
        return self.start + self.size


type Layout = dict[str, Variable]


def load_layout(year: int, kind: Kind, survey: Survey = "annual") -> Layout:
    """Read the layout shipped with the package."""
    path = resources.files("pnad") / "layouts" / f"{file_stem(kind, year, survey)}.csv"
    with path.open(encoding="utf-8") as fd:
        return {
            row["name"]: Variable(row["name"], int(row["start"]), int(row["size"]), row["label"])
            for row in csv.DictReader(fd)
        }


def save_layout(layout: Layout, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fd:
        writer = csv.writer(fd, lineterminator="\n")
        writer.writerow(["name", "start", "size", "label"])
        writer.writerows([v.name, v.start, v.size, v.label] for v in layout.values())


#
# SAS input programs (1992 onwards)
#
_SAS_LINE = re.compile(
    r"""^\s*(?:INPUT\s+)?
    @\s*(?P<start>\d+)\s+
    (?P<name>\w+)\s+
    \$?(?:CHAR)?(?P<size>\d+)\s*\.?\s*
    (?:/\*(?P<label>.*?)(?:\*/|$))?""",
    re.VERBOSE | re.IGNORECASE,
)


def parse_sas(source: str) -> Layout:
    """Parse the INPUT statement of a SAS program."""
    _, _, body = source.upper().partition("INPUT")
    body = source[len(source) - len(body) :]
    found = []
    for line in body.splitlines():
        if match := _SAS_LINE.match(line):
            found.append(
                Variable(
                    match["name"].upper(),  # V4732 is in lower case from 1996 to 1999
                    int(match["start"]) - 1,
                    int(match["size"]),
                    _clean_label(match["label"] or ""),
                )
            )
        elif line.lstrip().startswith("@"):
            raise ValueError(f"cannot parse SAS line: {line!r}")
    # SAS keeps the last definition of a name (V9993 appears twice in 2007).
    return {variable.name: variable for variable in found}


#
# Text dictionaries (1976 to 1990)
#
_SECTION_TITLES = {
    "common": r"VARIAVEIS +PERTENCENTES",
    "household": r"VARIAVEIS +DO +DOMICILIO|REGISTRO +TIPO +DOMICILIO",
    "person": r"VARIAVEIS +DAS +PESSOAS|REGISTRO +TIPO +PESSOA",
    "death": r"REGISTRO +TIPO +FALECIMENTO",
}
# The columns are number, name, start, size, decimals and format, and other
# columns that we ignore. The format is always N, but a few lines omit it.
# Some names end with a number, so `label` is greedy.
_DICTIONARY_LINES = (
    re.compile(
        r"^\s*(?P<number>\d+)\s+(?!-)(?P<label>.*)\s(?P<start>\d+)\s+(?P<size>\d+)"
        r"(?:\s+[Zz])?\s+[Nn](?:\s.*)?$"
    ),
    re.compile(
        r"^\s*(?P<number>\d+)\s+(?!-)(?P<label>.*?)\s{2,}(?P<start>\d+)\s+(?P<size>\d+)"
        r"(?:\s.*)?$"
    ),
)


def parse_dictionary(source: str, kind: Kind) -> Layout:
    """Parse the text dictionary that describes both kinds of record."""
    text = _strip_accents(source).replace("\t", "    ")
    sections = _split_sections(text)
    found = []
    for section in ("common", kind):
        for line in sections[section].splitlines():
            if match := next(filter(None, (p.match(line) for p in _DICTIONARY_LINES)), None):
                found.append(
                    Variable(
                        f"V{match['number']}",
                        int(match["start"]) - 1,
                        int(match["size"]),
                        _clean_label(match["label"]),
                    )
                )
    return _index(found)


def _split_sections(text: str) -> dict[str, str]:
    """Split the dictionary at the section titles, which come in this order."""
    starts = {}
    position = 0
    for name, title in _SECTION_TITLES.items():
        match = re.compile(title).search(text, position)
        if match:
            starts[name] = position = match.end()
        elif name != "death":
            raise ValueError(f"cannot find the {name} section")
    bounds = [*starts.values(), len(text)]
    return {name: text[a:b] for name, a, b in zip(starts, bounds, bounds[1:], strict=False)}


def _index(variables: Iterable[Variable]) -> Layout:
    layout: Layout = {}
    for variable in variables:
        if (other := layout.get(variable.name)) and other.start != variable.start:
            raise ValueError(f"variable declared twice: {other} and {variable}")
        layout[variable.name] = variable
    return layout


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _clean_label(label: str) -> str:
    return " ".join(label.split())
