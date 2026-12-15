"""Convert the IBGE files to the Parquet files that the package distributes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..years import ANNUAL_YEARS, CONTINUOUS_YEARS, YEARS, Survey, file_stem
from .columns import Columns
from .continuous import ContinuousHousehold, ContinuousPerson, households
from .household import Household
from .importer import ImportReport, read_records
from .layout import KINDS, Kind, load_layout, save_layout
from .person import Person
from .sources import (
    open_continuous_records,
    open_records,
    read_continuous_layout,
    read_layout,
)

PACKAGE = Path(__file__).parents[1]
COLUMNS: dict[Survey, dict[Kind, type[Columns]]] = {
    "annual": {"person": Person, "household": Household},
    "continuous": {"person": ContinuousPerson, "household": ContinuousHousehold},
}

type Task = tuple[Survey, int, Kind]


def original_files(years: Iterable[int] = YEARS) -> list[Task]:
    """The files of IBGE. Neither the survey of 1977 nor the continuous one has households."""
    years = list(years)
    annual: list[Task] = [
        ("annual", year, kind)
        for year in years
        for kind in KINDS
        if year in ANNUAL_YEARS and (year, kind) != (1977, "household")
    ]
    return annual + [("continuous", year, "person") for year in years if year in CONTINUOUS_YEARS]


def built_files() -> list[Task]:
    """The files with the processed columns. The continuous households come from the people."""
    return original_files() + [("continuous", year, "household") for year in CONTINUOUS_YEARS]


def build_layouts(source: Path) -> None:
    (PACKAGE / "layouts").mkdir(exist_ok=True)
    for survey, year, kind in original_files():
        if survey == "annual":
            layout = read_layout(source, year, kind)
        else:
            layout = read_continuous_layout(source, year)
        save_layout(layout, PACKAGE / "layouts" / f"{file_stem(kind, year, survey)}.csv")


def build_files(
    source: Path, output: Path, tasks: Iterable[Task], jobs: int, reuse_raw: bool
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=1) as pool:
        futures = [pool.submit(build_file, source, output, task, reuse_raw) for task in tasks]
        for future in futures:
            print(future.result(), flush=True)


def build_file(source: Path, output: Path, task: Task, reuse_raw: bool) -> str:
    """Write the raw and the processed files of a survey, and return a summary."""
    survey, year, kind = task
    stem = file_stem(kind, year, survey)
    layout = load_layout(year, kind, survey)
    raw_path = output / f"raw-{stem}.parquet"
    report = None
    if reuse_raw:
        raw = pd.read_parquet(raw_path)
    else:
        with (
            open_records(source, year, kind)
            if survey == "annual"
            else open_continuous_records(source, year)
        ) as fd:
            raw, report = read_records(fd, year, kind, layout)
        write_parquet(raw, raw_path)

    if kind == "household":
        raw = raw[_interviewed(raw, year)].reset_index(drop=True)
    frame = COLUMNS[survey][kind](year, raw, layout).to_frame()
    write_parquet(frame, output / f"{stem}.parquet")
    if survey == "continuous":
        household = ContinuousHousehold(year, households(raw), layout).to_frame()
        path = output / f"{file_stem('household', year, survey)}.parquet"
        write_parquet(household, path)
    return f"{stem}: {len(frame)} records, {_summary(report)}"


def _interviewed(raw: pd.DataFrame, year: int) -> pd.Series:
    """Households that answered. The files also list vacant houses and refusals."""
    residents = Household.residents.name_in(year)
    return raw[residents].fillna(0) > 0


def _summary(report: ImportReport | None) -> str:
    if report is None:
        return "raw file reused"
    return (
        f"{len(report.damaged_lines)} damaged lines, "
        f"{sum(report.invalid_values.values())} invalid values"
    )


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, path, compression="zstd", compression_level=12)


def build_manifest(output: Path, version: str) -> None:
    files = {}
    raw = [f"raw-{file_stem(kind, year, survey)}" for survey, year, kind in original_files()]
    built = [file_stem(kind, year, survey) for survey, year, kind in built_files()]
    for name in sorted(raw + built):
        path = output / f"{name}.parquet"
        files[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
            "rows": pq.read_metadata(path).num_rows,
        }
        if name in built:
            files[name]["columns"] = pq.read_schema(path).names
    manifest = {
        "version": version,
        "descriptions": {kind: _descriptions(kind) for kind in KINDS},
        "files": files,
    }
    text = json.dumps(manifest, indent=1, ensure_ascii=False)
    (PACKAGE / "manifest.json").write_text(text + "\n", encoding="utf-8")


def _descriptions(kind: Kind) -> dict[str, str]:
    """Columns of both surveys. The descriptions of the annual one also explain the other."""
    annual, continuous = (COLUMNS[survey][kind].descriptions() for survey in COLUMNS)
    return annual | {name: text for name, text in continuous.items() if name not in annual}
