"""Load the survey data, downloading each file the first time it is used."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .prices import deflator
from .surveys import (
    ANNUAL_YEARS,
    CONTINUOUS_YEARS,
    YEARS,
    Kind,
    Survey,
    default_survey,
    file_stem,
)

URL = "https://github.com/fabiommendes/pnad-data/releases/download/{version}/{name}.parquet"


class DataNotFound(LookupError):
    """The survey does not have the requested year or column, or the file cannot be obtained."""


def load(
    year: int,
    fields: Iterable[str] | None = None,
    *,
    prices: str | None = None,
    survey: Survey | None = None,
) -> pd.DataFrame:
    """Load the people interviewed in a year, one per row.

    Args:
        year: Year of the survey. `pnad.YEARS` lists them.
        fields: Names of the columns, or None to load all of them. `pnad.fields()` describes
            the columns. The name "year" is also valid, and adds a column with the year.
        prices: Convert the incomes to reais of this month, such as "2025-12". Without it,
            they are in the currency of the year. `pnad.deflator` explains the conversion.
        survey: "annual" for the PNAD that ended in 2015, or "continuous" for PNAD Contínua,
            which began in 2012. By default, the annual one until 2015.

    Raises:
        DataNotFound: If there was no survey in the year, or if it does not have some column.
        ValueError: If there is no price index for the month.
    """
    return _load("person", year, fields, prices, survey)


#: Old name of `load`.
load_person = load


def load_household(
    year: int,
    fields: Iterable[str] | None = None,
    *,
    prices: str | None = None,
    survey: Survey | None = None,
) -> pd.DataFrame:
    """Load the households interviewed in a year, one per row.

    The arguments are the same of `load`. There is no household data for 1977.
    """
    return _load("household", year, fields, prices, survey)


def load_raw(
    year: int,
    kind: Kind = "person",
    fields: Iterable[str] | None = None,
    *,
    survey: Survey | None = None,
) -> pd.DataFrame:
    """Load the original variables, with the names and codes that IBGE used in that year.

    The household files also have the households that did not answer the interview.
    PNAD Contínua does not have household files, and its replicate weights are left out.
    Use `fields(kind, raw=year)` to see the names of the variables.
    """
    stem = _stem(kind, year, survey)
    return _read(f"raw-{stem}", None if fields is None else list(fields))


def fields(
    kind: Kind = "person", *, raw: int | None = None, survey: Survey | None = None
) -> pd.DataFrame:
    """Describe the columns, with the years that have each one.

    If `raw` is a year, describe the original variables of that year instead.
    """
    if raw is not None:
        stem = _stem(kind, raw, survey)
        _entry(f"raw-{stem}")
        path = resources.files(__package__) / "layouts" / f"{stem}.csv"
        with path.open(encoding="utf-8") as fd:
            table = pd.read_csv(fd, index_col="name", keep_default_na=False)
        return table[["label"]]

    manifest = _manifest()
    columns_of = {}
    for year in YEARS:
        stem = _stem(kind, year, survey)
        columns_of[year] = set(manifest["files"].get(stem, {}).get("columns", ()))
    return pd.DataFrame(
        [
            (name, description, [year for year in YEARS if name in columns_of[year]])
            for name, description in manifest["descriptions"][kind].items()
        ],
        columns=["name", "description", "years"],
    ).set_index("name")


def _load(
    kind: Kind,
    year: int,
    names: Iterable[str] | None,
    prices: str | None,
    survey: Survey | None,
) -> pd.DataFrame:
    if isinstance(names, str):
        raise TypeError(f"fields must be a list of names, not the string {names!r}")
    stem = _stem(kind, year, survey)
    wanted = None if names is None else list(names)
    if wanted is None:
        stored = None  # all the columns
    else:
        stored = [name for name in dict.fromkeys(wanted) if name != "year"]

    frame = _read(stem, stored)
    _widen_weights(frame)
    if prices is not None:
        _convert_incomes(frame, _price_factor(stem, year, prices, survey or default_survey(year)))
    if wanted is None:
        return frame
    if "year" in wanted:
        frame["year"] = year
    return frame[wanted]


def _stem(kind: Kind, year: int, survey: Survey | None) -> str:
    return file_stem(kind, year, survey or default_survey(year))


def _price_factor(stem: str, year: int, prices: str, survey: Survey) -> float | pd.Series:
    """Deflator of the file, or of each row if the interviews took the whole year."""
    if survey == "annual":
        return deflator(year, prices)
    factors = {quarter: deflator(year, prices, quarter) for quarter in range(1, 5)}
    return _read(stem, ["quarter"])["quarter"].map(factors).astype(float)


def _convert_incomes(frame: pd.DataFrame, factor: float | pd.Series) -> None:
    """Multiply the incomes in place. Their names, and only theirs, begin with "income"."""
    for name in frame.columns:
        if name.startswith("income"):
            frame[name] *= factor


def _widen_weights(frame: pd.DataFrame) -> None:
    """Convert the weights to 64 bits in place.

    The files have them in 32 bits, and pandas keeps the type in the sum of a group. The sum is
    a number of people, so something as simple as multiplying it by 100 would overflow.
    """
    for name in frame.columns:
        if name.startswith("weight") and pd.api.types.is_integer_dtype(frame[name]):
            frame[name] = frame[name].astype("int64" if frame[name].dtype == "int32" else "Int64")


def _read(name: str, columns: list[str] | None) -> pd.DataFrame:
    entry = _entry(name)
    path = _local_path(name, entry)
    if columns is not None:
        available = pq.read_schema(path).names
        if unknown := [column for column in columns if column not in available]:
            raise DataNotFound(f"{name} does not have the columns {unknown}")
    if columns == []:  # old versions of pyarrow lose the number of rows
        return pd.DataFrame(index=pd.RangeIndex(pq.read_metadata(path).num_rows))
    return pd.read_parquet(path, columns=columns)


@functools.cache
def _manifest() -> dict:
    """The files of the current version of the data, with their sizes and checksums."""
    path = resources.files(__package__) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _entry(name: str) -> dict:
    try:
        return _manifest()["files"][name]
    except KeyError:
        raise DataNotFound(
            f"there is no file {name}. The annual survey has the years {list(ANNUAL_YEARS)}, "
            f"and the continuous one, {list(CONTINUOUS_YEARS)}"
        ) from None


def _local_path(name: str, entry: dict) -> Path:
    """Path of the file in this machine.

    If the variable PNAD_DATA is set, it must be a directory with all the files,
    and nothing is downloaded.
    """
    if directory := os.environ.get("PNAD_DATA"):
        path = Path(directory) / f"{name}.parquet"
        if not path.exists():
            raise DataNotFound(f"{path} does not exist (the directory comes from PNAD_DATA)")
        return path

    version = _manifest()["version"]
    path = _cache_directory() / version / f"{name}.parquet"
    if not path.exists():
        _download(URL.format(version=version, name=name), path, entry["sha256"])
    return path


def _cache_directory() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pnad"


def _download(url: str, path: Path, sha256: str) -> None:
    """Download to a temporary file, and move it into place if the checksum is right."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as fd:
        partial = Path(fd.name)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as fd:
            shutil.copyfileobj(response, fd)
        with partial.open("rb") as fd:
            digest = hashlib.file_digest(fd, "sha256").hexdigest()
        if digest != sha256:
            raise DataNotFound(f"the file downloaded from {url} is corrupted")
        partial.replace(path)
    except urllib.error.URLError as error:
        raise DataNotFound(f"cannot download {url}: {error}") from error
    finally:
        partial.unlink(missing_ok=True)
