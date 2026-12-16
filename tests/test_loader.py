from __future__ import annotations

import hashlib

import pandas as pd
import pytest

import pnad
from pnad import loader


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A directory that stands for the site with the files, and an empty local cache."""
    site = tmp_path / "site"
    site.mkdir()
    files = {}
    tables = {
        "person-2015": pd.DataFrame({"age": [30, 40], "income": [1.0, None]}),
        "raw-person-2015": pd.DataFrame({"V8005": [30, 40]}),
        "continuous-person-2015": pd.DataFrame({"quarter": [1, 4], "income": [1.0, 1.0]}),
        "continuous-person-2016": pd.DataFrame({"quarter": [1, 4], "income": [1.0, 1.0]}),
    }
    for name, table in tables.items():
        path = site / f"{name}.parquet"
        table.to_parquet(path)
        files[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    files["person-2015"]["columns"] = ["age", "income"]
    for year in (2015, 2016):
        files[f"continuous-person-{year}"]["columns"] = ["quarter", "income"]
    manifest = {
        "version": "test",
        "files": files,
        "descriptions": {"person": {"age": "Age", "income": "Income"}, "household": {}},
    }
    monkeypatch.setattr(loader, "_manifest", lambda: manifest)
    monkeypatch.setattr(loader, "URL", site.as_uri() + "/{name}.parquet")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("PNAD_DATA", raising=False)
    return site


def test_load_all_columns(server):
    assert list(pnad.load(2015)) == ["age", "income"]


def test_load_returns_the_fields_in_the_requested_order(server):
    frame = pnad.load(2015, ["income", "year", "age"])
    assert list(frame) == ["income", "year", "age"]
    assert set(frame["year"]) == {2015}


def test_year_can_be_the_only_field(server):
    assert pnad.load(2015, ["year"])["year"].tolist() == [2015, 2015]


def test_repeated_field_is_a_repeated_column(server):
    frame = pnad.load(2015, ["income", "income"], prices="2025-12")
    assert list(frame) == ["income", "income"]
    assert frame.iloc[0].tolist() == pytest.approx([pnad.deflator(2015, "2025-12")] * 2)


@pytest.mark.parametrize("prices", [None, "2025-12"])
def test_empty_list_of_fields_keeps_the_rows(server, prices):
    assert pnad.load(2015, [], prices=prices).shape == (2, 0)


def test_load_raw(server):
    assert pnad.load_raw(2015, fields=["V8005"])["V8005"].tolist() == [30, 40]


def test_second_load_uses_the_cache(server):
    first = pnad.load(2015)
    (server / "person-2015.parquet").unlink()
    pd.testing.assert_frame_equal(pnad.load(2015), first)


def test_corrupted_download_is_not_kept(server, tmp_path):
    path = server / "person-2015.parquet"
    good = path.read_bytes()
    path.write_bytes(good[:-10])
    with pytest.raises(pnad.DataNotFound, match="corrupted"):
        pnad.load(2015)
    assert not list((tmp_path / "cache").rglob("*.p*"))

    path.write_bytes(good)
    assert len(pnad.load(2015)) == 2


def test_failed_download_says_the_address(server):
    (server / "person-2015.parquet").unlink()
    with pytest.raises(pnad.DataNotFound, match=r"cannot download .*person-2015"):
        pnad.load(2015)


def test_local_directory_is_used_instead_of_downloads(server, tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "URL", "file:///nowhere/{name}")
    monkeypatch.setenv("PNAD_DATA", str(server))
    assert len(pnad.load(2015)) == 2
    assert not (tmp_path / "cache").exists()


def test_year_without_survey(server):
    with pytest.raises(pnad.DataNotFound, match="no file person-2010"):
        pnad.load(2010)


def test_unknown_field(server):
    with pytest.raises(pnad.DataNotFound, match="height"):
        pnad.load(2015, ["age", "height"])


def test_single_string_is_not_a_list_of_fields(server):
    with pytest.raises(TypeError):
        pnad.load(2015, "age")


def test_fields_tells_the_years_of_each_column(server):
    assert pnad.fields().loc["age", "years"] == [2015]


def test_fields_of_a_raw_file(server):
    assert "V8005" in pnad.fields(raw=2015).index


def test_prices_convert_only_the_incomes(server):
    nominal, real = pnad.load(2015), pnad.load(2015, prices="2025-12")
    assert real["income"][0] == pytest.approx(pnad.deflator(2015, "2025-12"))
    assert real["age"].tolist() == nominal["age"].tolist()


def test_survey_can_be_chosen_while_both_exist(server):
    assert "age" in pnad.load(2015)
    assert "quarter" in pnad.load(2015, survey="continuous")
    assert "quarter" in pnad.load(2016)


def test_fields_follow_the_survey(server):
    assert pnad.fields().loc["income", "years"] == [2015, 2016]
    assert pnad.fields(survey="annual").loc["income", "years"] == [2015]


def test_prices_of_the_continuous_survey_depend_on_the_quarter(server):
    real = pnad.load(2016, ["income"], prices="2025-12")
    expected = [pnad.deflator(2016, "2025-12", quarter=quarter) for quarter in (1, 4)]
    assert list(real) == ["income"]
    assert real["income"].tolist() == pytest.approx(expected)


def test_percentages_of_the_weights_do_not_overflow(server, monkeypatch):
    path = server / "person-2015.parquet"
    pd.DataFrame({"weight": pd.array([100_000_000] * 2, dtype="int32")}).to_parquet(path)
    monkeypatch.setenv("PNAD_DATA", str(server))
    weight = pnad.load(2015, ["weight"])["weight"]
    assert (100 * weight.groupby([0, 0]).sum()).tolist() == [20_000_000_000]
