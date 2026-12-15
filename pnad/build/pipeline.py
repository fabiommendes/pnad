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

from ..years import YEARS
from .household import Household
from .importer import ImportReport, read_records
from .layout import KINDS, Kind, load_layout, save_layout
from .person import Person
from .sources import open_records, read_layout

PACKAGE = Path(__file__).parents[1]
COLUMNS = {"person": Person, "household": Household}


def surveys(years: Iterable[int] = YEARS) -> list[tuple[int, Kind]]:
    """All the files. The survey of 1977 did not publish households."""
    return [(year, kind) for year in years for kind in KINDS if (year, kind) != (1977, "household")]


def build_layouts(source: Path) -> None:
    (PACKAGE / "layouts").mkdir(exist_ok=True)
    for year, kind in surveys():
        path = PACKAGE / "layouts" / f"{kind}-{year}.csv"
        save_layout(read_layout(source, year, kind), path)


def build_files(
    source: Path, output: Path, years: Iterable[int], jobs: int, reuse_raw: bool
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tasks = surveys(years)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=1) as pool:
        futures = [pool.submit(build_survey, source, output, *task, reuse_raw) for task in tasks]
        for future in futures:
            print(future.result(), flush=True)


def build_survey(source: Path, output: Path, year: int, kind: Kind, reuse_raw: bool) -> str:
    """Write the raw and the processed files of a survey, and return a summary."""
    layout = load_layout(year, kind)
    raw_path = output / f"raw-{kind}-{year}.parquet"
    report = None
    if reuse_raw:
        raw = pd.read_parquet(raw_path)
    else:
        with open_records(source, year, kind) as fd:
            raw, report = read_records(fd, year, kind, layout)
        write_parquet(raw, raw_path)

    if kind == "household":
        raw = raw[_interviewed(raw, year)].reset_index(drop=True)
    frame = COLUMNS[kind](year, raw, layout).to_frame()
    write_parquet(frame, output / f"{kind}-{year}.parquet")
    return f"{kind} {year}: {len(frame)} records, {_summary(report)}"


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
    for year, kind in surveys():
        for name in (f"{kind}-{year}", f"raw-{kind}-{year}"):
            path = output / f"{name}.parquet"
            schema = pq.read_schema(path)
            files[name] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size": path.stat().st_size,
                "rows": pq.read_metadata(path).num_rows,
            }
            if not name.startswith("raw-"):
                files[name]["columns"] = schema.names
    manifest = {
        "version": version,
        "descriptions": {kind: COLUMNS[kind].descriptions() for kind in KINDS},
        "files": files,
    }
    text = json.dumps(manifest, indent=1, ensure_ascii=False)
    (PACKAGE / "manifest.json").write_text(text + "\n", encoding="utf-8")
