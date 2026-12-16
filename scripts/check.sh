#!/bin/sh
# Every check that a change must pass. CI runs this script too.
#
# Nothing here downloads the survey data. Set PNAD_DATA to a directory with the
# built Parquet files to also run the tests that compare them with IBGE totals.
set -eu

cd "$(dirname "$0")/.."

step() {
    printf '\n==> %s\n' "$*"
    "$@"
}

step uv sync --locked
step uv run ruff check
step uv run ruff format --check
step uv run pyright
step uv run pytest -q

printf '\ncheck: ok\n'
