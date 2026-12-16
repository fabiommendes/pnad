"""Command line that builds the data files. Run `python -m pnad.build --help`."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..surveys import YEARS
from .pipeline import build_files, build_layouts, build_manifest, original_files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pnad.build", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    layouts = commands.add_parser("layouts", help="parse the IBGE documentation into pnad/layouts")
    layouts.add_argument("source", type=Path, help="directory with one folder per year")

    files = commands.add_parser("files", help="convert the IBGE files to Parquet")
    files.add_argument("source", type=Path, help="directory with one folder per year")
    files.add_argument("output", type=Path)
    files.add_argument("--years", type=int, nargs="*", default=YEARS, choices=YEARS, metavar="YEAR")
    files.add_argument("--survey", choices=("annual", "continuous"), help="default: both")
    files.add_argument("--jobs", type=int, default=4, help="each one takes about 3 GB of memory")
    files.add_argument(
        "--reuse-raw", action="store_true", help="only compute the processed columns again"
    )

    manifest = commands.add_parser("manifest", help="describe the files in pnad/manifest.json")
    manifest.add_argument("output", type=Path, help="directory with the Parquet files")
    manifest.add_argument("version", help="version of the data, such as 2026.12")

    args = parser.parse_args(argv)
    if args.command == "layouts":
        build_layouts(args.source)
    elif args.command == "files":
        tasks = [task for task in original_files(args.years) if args.survey in (None, task[0])]
        build_files(args.source, args.output, tasks, args.jobs, args.reuse_raw)
    else:
        build_manifest(args.output, args.version)


if __name__ == "__main__":
    main()
