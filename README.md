# pnad

Microdata of PNAD, the yearly household survey that IBGE ran in Brazil from 1976 to 2015,
as pandas data frames. The columns have the same names and codes in every year.

```python
import numpy as np
import pnad

df = pnad.load(2012, ["income", "race", "age", "weight"])
adults = df[(df.age >= 18) & df.income.notna()]
adults.groupby("race", observed=True).apply(lambda g: np.average(g.income, weights=g.weight))
```

`load` downloads the file of the year the first time, checks it, and keeps it in
`~/.cache/pnad`. To use files that you already have, set the environment variable
`PNAD_DATA` to their directory.

| Function | Result |
|---|---|
| `pnad.load(year, fields)` | One row per person |
| `pnad.load_household(year, fields)` | One row per household. Not available for 1977 |
| `pnad.load_raw(year, kind)` | The original variables, such as `V4729`, with the codes of IBGE |
| `pnad.fields()` | Description of each column, and the years that have it |
| `pnad.fields(raw=2012)` | Description of the original variables of a year |
| `pnad.YEARS`, `pnad.years(start, stop)` | The years of the survey |

There was no survey in 1980, 1991, 1994, 2000 and 2010.


## Before you compare years

**Money.** Income is in the currency of the year, and Brazil had six of them in the period.
`pnad.load(1985, prices="2025-12")` converts the incomes to reais of December 2025. The
conversion uses the INPC with the corrections that [Corseuil and Foguel (2002)][deflators]
proposed for the surveys of IBGE. `pnad.deflator(1985, "2025-12")` is the factor, for incomes
that come from `load_raw`.

**Missing income.** `income` is missing both for people without income and for people who did
not declare some part of it.

**Weights.** Use `weight` in every estimate. It is the weight that IBGE first published for
each year until 1989. After the 1991 census, IBGE revised the weights of 1984, 1986, 1987, 1989
and 1990. The revised ones are in `weight_census91`. The column `weight` uses the revised
weight in 1990, so the population seems to fall from 144 million in 1989 to 142 million
in 1990.

**Area.** The survey did not visit the rural North until 2003, except in Tocantins. The
surveys before 1981 left out other rural areas.

**States.** Mato Grosso includes Mato Grosso do Sul before 1981 and Goiás includes Tocantins
before 1992.

**Race.** The question does not exist in 1977, 1978, 1979, 1981 and 1983. In 1976, 1984 and 1985
only part of the sample has it, and the others are `UNKNOWN`.

**Education.** Until 1990, 9 to 11 years of schooling become 10, and 12 or more become 12.


## Building the data

The files come from the [IBGE site][ibge]. The build needs one folder per year, with the zip
files of IBGE or with the older text files (`pnad1985.txt`, `pes2001.txt`, `dom2001.txt`),
which can be compressed with gzip.

```sh
python -m pnad.build files data build         # convert everything to Parquet, about 10 minutes
PNAD_DATA=build pytest                        # compare the result with the IBGE totals
python -m pnad.build manifest build 2026.12   # write the checksums in pnad/manifest.json
```

The record layouts are in `pnad/layouts`. `python -m pnad.build layouts data` creates them
again from the documentation of IBGE.


## Development

`scripts/check.sh` runs the linters, the type checker and the tests. The tests that need the
data are skipped if `PNAD_DATA` is not set.

[ibge]: https://ftp.ibge.gov.br/Trabalho_e_Rendimento/Pesquisa_Nacional_por_Amostra_de_Domicilios_anual/microdados/
[deflators]: https://www.ipea.gov.br/portal/images/stories/PDFs/TDs/td_0897.pdf
