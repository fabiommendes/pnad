from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from pnad.build.sources import SourceNotFound, open_records


def write(root: Path, name: str, content: str) -> None:
    """Write a file. In ``archive.zip/member`` it goes inside the archive."""
    archive, zipped, member = name.partition(".zip/")
    path = root / (archive + ".zip" if zipped else name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if zipped:
        with zipfile.ZipFile(path, "a") as file:
            file.writestr(member, content)
    else:
        path.write_text(content)


def read(root: Path, year: int, kind: str) -> list[bytes]:
    with open_records(root, year, kind, "annual") as lines:  # pyright: ignore[reportArgumentType]
        return list(lines)


@pytest.mark.parametrize(
    ("year", "person", "household"),
    [
        (1976, "1976/Dados.zip/Dados/PNAD76BR.txt", "1976/Dados.zip/Dados/PNAD76BR.txt"),
        (1987, "1987/PND1987N.DAT", "1987/PND1987N.DAT"),
        (1992, "1992/Dados.zip/DADOS/PES92.DAT", "1992/Dados.zip/DADOS/DOM92.DAT"),
        (1996, "1996/Dados.zip/Dados/P96BR.TXT", "1996/Dados.zip/Dados/D96BR.TXT"),
        (1997, "1997/Dados.zip/Dados/Pessoas97", "1997/Dados.zip/Dados/Domicilios97"),
        (1998, "1998/Dados.zip/Dados/Pessoa98.txt", "1998/Dados.zip/Dados/Domicilio98.txt"),
        (
            2015,
            "2015/Dados_20170517.zip/Dados/PES2015.txt",
            "2015/Dados_20170517.zip/Dados/DOM2015.txt",
        ),
    ],
)
def test_each_kind_of_record_has_its_file(tmp_path, year, person, household):
    for name in {person, household}:
        write(tmp_path, name, name)

    assert read(tmp_path, year, "person") == [person.encode()]
    assert read(tmp_path, year, "household") == [household.encode()]


def test_files_of_the_regions_are_joined_in_order(tmp_path):
    for region in (2, 1, 3):
        write(tmp_path, f"1983/Dados.zip/Dados/PND83RM{region}.DAT", f"{region}\r\n")

    assert read(tmp_path, 1983, "person") == [b"1\r\n", b"2\r\n", b"3\r\n"]


def test_reweighted_files_replace_the_first_ones(tmp_path):
    write(tmp_path, "2012/Dados.zip/Dados/PES2012.txt", "first")
    archive = "reponderacao_2001_2012/PNAD_reponderado_2012_20150814.zip"
    write(tmp_path, f"{archive}/2012/Dados/PES2012.TXT", "revised")
    write(tmp_path, f"{archive}/2012/Marca/PESSTATUS2012.TXT", "imputation marks")

    assert read(tmp_path, 2012, "person") == [b"revised"]


def test_missing_records(tmp_path):
    write(tmp_path, "1992/Dados.zip/DADOS/PES92.DAT", "people")
    with pytest.raises(SourceNotFound, match="household records of 1992"):
        read(tmp_path, 1992, "household")
