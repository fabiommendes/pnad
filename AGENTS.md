# pnad

Python library with the microdata of the Brazilian PNAD survey (annual from 1976 to 2015, and
PNAD Contínua from 2012 on), harmonized into columns that have the same meaning in every year.

## Language

Level 3 (general-purpose public library): every file is written in English. The conversation
with the human is in Portuguese (pt-BR).

## Commands

- `scripts/check.sh`: every check that a change must pass. CI runs the same script.
- `PNAD_DATA=<dir> uv run pytest`: also runs the tests that need the built data. Run it after
  any change in `pnad/build`.
- `python -m pnad.build --help`: builds the Parquet files, the layouts and the manifest.

## Structure

- `pnad/loader.py`: public functions. Downloads the files listed in `pnad/manifest.json`.
- `pnad/build/`: converts the IBGE files. `person.py` and `household.py` declare the columns,
  and which original variable holds each one in each year. `continuous.py` does the same for
  PNAD Contínua.
- `pnad/prices.py`: conversion of the incomes to constant prices, with the INPC in `inpc.csv`.
- `pnad/classification.py`: names, ISCO-08 groups and ISCO-08 codes of the occupation codes, in
  `pnad/occupation_codes/`. The files are edited by hand, and the user approved the groups.
  `isco08.csv` has the scales and the EGP class of each ISCO-08 code. The social class in the
  built files depends on them, so build the data again after a change.
- `dev/rfc/`: designs that are still open to review. `isco-votes.csv` has the votes behind the
  ISCO-08 codes.
- `pnad/layouts/`: position of each variable in the original files, generated.

## Rules

- `ibge/` is a copy of the IBGE site, and the records are built from it. IBGE is the source of
  truth: when it publishes a file again, replace the copy and build again. Do not edit the files.
- `data/` holds an older copy, with a damaged 1976 file, and the documentation converted to text
  that the layouts come from. `cache/` has the pickles of the old version. Git ignores both and
  there is no other copy: never delete or overwrite them.
- Original files and built Parquet files never enter git nor the wheel.
- The built files go to a release of the repository `fabiommendes/pnad-data`, whose tag is the
  version in `pnad/manifest.json`. Publish it before pushing the new manifest, and never replace
  the files of a release: the package checks their sha256.
- To publish the package, set `__version__` in `pnad/__init__.py` and push the tag `v<version>` of a
  commit of `master`. `.github/workflows/publish.yml` sends it to PyPI, where a version can never
  be replaced.
- The codes of IBGE change from year to year. Before mapping a variable, read its entry in the
  dictionary of that year and look at the values in the raw file.
- When a column can be checked against a total that IBGE computed, add the check to
  `tests/test_data.py`.
