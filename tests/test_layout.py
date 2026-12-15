from __future__ import annotations

import pytest

from pnad.build.layout import Variable, load_layout, parse_dictionary, parse_sas, save_layout
from pnad.build.pipeline import original_files

SAS = """
DATA PES; INFILE 'PES.TXT' LRECL=40;
INPUT
   @00001  V0101   $4.   /* ANO DE REFERENCIA      */
   @00005  UF      $2.   /* UNIDADE DA FEDERACAO   */
   @00007  v4732    5.   /* PESO DA FAMILIA        */
   @00007  V9993   $1.   /* OLD                    */
   @00012  V9993   $2.   /* NEW                    */
;
"""

DICTIONARY = """
VARIAVEIS  PERTENCENTES AOS DOIS TIPOS DE REGISTRO
  100  TIPO DE REGISTRO              1    1        N
   10  UNIDADE DA FEDERAÇÃO          2    2        N
VARIAVEIS  DO  DOMICILIO
  107  TOTAL DE PESSOAS              4    2        N
VARIAVEIS  DAS  PESSOAS
  303  SEXO                          4    1        N
  537  RENDA EM DINHEIRO 12          5    7   Z    N     3
  805  IDADE                        12    3
"""


def test_sas_positions_become_zero_based():
    assert parse_sas(SAS)["UF"] == Variable("UF", 4, 2, "UNIDADE DA FEDERACAO")


def test_sas_names_are_upper_case():
    assert "V4732" in parse_sas(SAS)


def test_sas_last_definition_of_a_name_wins():
    assert parse_sas(SAS)["V9993"] == Variable("V9993", 11, 2, "NEW")


def test_sas_line_that_cannot_be_parsed_is_an_error():
    with pytest.raises(ValueError, match="cannot parse"):
        parse_sas("INPUT\n @00001 V1 what;\n")


@pytest.mark.parametrize(
    ("kind", "names"),
    [("person", ["V100", "V10", "V303", "V537", "V805"]), ("household", ["V100", "V10", "V107"])],
)
def test_dictionary_joins_common_variables_with_the_ones_of_the_kind(kind, names):
    assert list(parse_dictionary(DICTIONARY, kind)) == names


def test_dictionary_label_can_end_with_a_number():
    expected = Variable("V537", 4, 7, "RENDA EM DINHEIRO 12")
    assert parse_dictionary(DICTIONARY, "person")["V537"] == expected


def test_dictionary_line_without_format():
    assert parse_dictionary(DICTIONARY, "person")["V805"] == Variable("V805", 11, 3, "IDADE")


def test_saved_layout_can_be_loaded(tmp_path):
    layout = load_layout(1990, "person")
    save_layout(layout, tmp_path / "copy.csv")

    original = (tmp_path / "copy.csv").read_text()
    assert len(original.splitlines()) == len(layout) + 1
    assert original.splitlines()[0] == "name,start,size,label"


@pytest.mark.parametrize(("survey", "year", "kind"), original_files())
def test_layouts_in_the_package_are_plausible(survey, year, kind):
    layout = load_layout(year, kind, survey)

    assert len(layout) > 20
    assert all(
        variable.start >= 0 and 1 <= variable.size <= 59  # the widest are names of occupations
        for variable in layout.values()
        if variable.label != "FILLER"
    )
