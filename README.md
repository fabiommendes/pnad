# pnad

Microdata of the household surveys of IBGE in Brazil, from 1976 to 2025, as pandas data
frames. The columns have the same names and codes in every year. Until 2015 the data comes
from the annual PNAD, and after that from PNAD Contínua, which replaced it.

```sh
pip install pnad
```

```python
import numpy as np
import pnad

df = pnad.load(2012, ["income", "race", "age", "weight"])
adults = df[(df.age >= 18) & df.income.notna()]
adults.groupby("race", observed=True).apply(lambda g: np.average(g.income, weights=g.weight))
```

`load` downloads the file of the year the first time, checks it, and keeps it in
`~/.cache/pnad`. To use files that you already have, set the environment variable
`PNAD_DATA` to their directory. The files are in the releases of [pnad-data][data].

| Function | Result |
|---|---|
| `pnad.load(year, fields)` | One row per person |
| `pnad.load(year, fields, prices="2025-12")` | The same, with the incomes in reais of that month |
| `pnad.load(year, fields, survey="continuous")` | PNAD Contínua, also from 2012 to 2015 |
| `pnad.load_household(year, fields)` | One row per household. Not available for 1977 |
| `pnad.load_raw(year, kind)` | The original variables, such as `V4729`, with the codes of IBGE |
| `pnad.fields()` | Description of each column, and the years that have it |
| `pnad.fields(raw=2012)` | Description of the original variables of a year |
| `pnad.occupations(year)` | Name and group of each occupation code |
| `pnad.YEARS`, `pnad.years(start, stop)` | The years of the survey |

There was no survey in 1980, 1991, 1994, 2000 and 2010. From 2012 to 2015 both surveys
exist, and `load` uses the annual one unless you ask for the other.


## Before you compare years

**Money.** Income is in the currency of the year, and Brazil had six of them in the period.
`pnad.load(1985, prices="2025-12")` converts the incomes to reais of December 2025. The
conversion uses the INPC with the corrections that [Corseuil and Foguel (2002)][deflators]
proposed for the surveys of IBGE. `pnad.deflator(1985, "2025-12")` is the factor, for incomes
that come from `load_raw`. In PNAD Contínua the prices are the ones of the quarter of the
interview. IBGE uses another index, the IPCA of each state, so its tables have slightly
different values.

**The change of survey.** PNAD Contínua interviews people during the whole year, and the annual
PNAD did it in September. From 2012 to 2015 you can compare the two, and their mean incomes
differ by a few percent. For a series that begins in 2012 or later, use
`survey="continuous"` in all the years. The files have the first visit to each household. The
pandemic disrupted the first visits of 2020 and 2021, so these years have the fifth.

In PNAD Contínua, `income_retirement` includes survivor pensions, and people under 14 have no
data about work. The sample covers the whole country.

**Social programs.** PNAD Contínua has them in `income_programs`. From 2001 to 2015 the annual
survey asked about them together with interest and other yields, so both are in `income_other`,
and `income_capital` has only rents. Until 1999, `income_investments` has the interest and
other yields.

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

**Education.** Until 1990, 9 to 11 years of schooling become 10, and 12 or more become 12. Young
children have 0 years from 1996 to 2015, but are missing in the other years: under 10 from 1992
to 1995, and under 5 in PNAD Contínua. Filter by age before you compare means.


## Grouping by household

`household_id` is in the person and in the household files of every year, and `household_role`
is the relation of each person to the person in charge of the household.

```python
import pnad

df = pnad.load(2012, ["household_id", "household_role", "income"])
left_out = ["BOARDER", "DOMESTIC_WORKER", "WORKER_RELATIVE", "NON_RESIDENT"]
counted = df[~df.household_role.isin(left_out)]
total = counted.groupby("household_id").income.sum(min_count=1).rename("income_people")

homes = pnad.load_household(2012, ["household_id", "residents", "income"])
homes.merge(total, on="household_id").head(3)
#    household_id  residents   income  income_people
# 0   11000015002        4.0   8200.0         8200.0
# 1   11000015003        3.0  10960.0        10960.0
# 2   11000015004        4.0   2444.0         2444.0
```

- `household_id` is only unique within a year and a survey. To join years, group by `year`
  and `household_id`. It does not depend on the order of the rows.
- The people of the household include boarders (`BOARDER`), domestic workers
  (`DOMESTIC_WORKER`) and their relatives (`WORKER_RELATIVE`), and `residents` counts them.
  IBGE does not add their incomes to the income of the household. The example above leaves
  them out, and the result is the `income` of `load_household` in practically all the
  households where IBGE computed it. It leaves it missing when someone did not declare an income.
  The exception is 1978, where 5% of the households have a different total, and we do not know why.
- The other roles are `HEAD` (the person in charge, also called the reference person),
  `SPOUSE` (of any sex), `CHILD` (includes stepchildren), `OTHER_RELATIVE` (grandchildren,
  parents and in-laws too), `NON_RELATIVE` (lodgers who share expenses and other people who
  are not relatives) and `UNKNOWN`. `pnad.HouseholdRole.COUNTED` groups the ones that IBGE counts.
- From 1976 to 1979 the files also have the people who were at the house at the interview
  but did not live there (`NON_RESIDENT`). `residents` counts them as well. A person alone in
  a collective household, such as a hotel, is `HEAD`.
- In 1978, 705 households are missing from the household file, so 2,981 people have no match.
  Every person has a household from 1981 on, and in PNAD Contínua.
- The value of `household_id` in 1976 to 1979 comes from the first digits of the number that
  IBGE gives to each person. IBGE does not document it, and the household files confirm it.
  The 1977 survey has no household file to compare with.
- In PNAD Contínua, only 0.01% of the people are `BOARDER`, against about 0.1% in the annual
  survey until 2015, so IBGE seems to have changed what it records as a boarder.


## Occupations

The columns `occupation_*` have the codes of IBGE, and `pnad.occupations` describes them:

```python
codes = pnad.occupations(2012)
df = pnad.load(2012, ["occupation_week", "weight"]).dropna()
df["category"] = df.occupation_week.map(codes.category)
df.groupby("category", observed=True).weight.sum()

codes[codes.description.str.contains("padeiro", case=False)]
```

The same code means different things in 1976-1979, 1981-1990, 1992-2001, 2002-2015 and in PNAD
Contínua, so never compare codes of different periods. Compare the column `category`, with the
ten major groups of [ISCO-08][isco], the classification of the International Labour
Organization. `skill_level` is the level of skill that ISCO-08 gives to the group.

IBGE only publishes these groups for PNAD Contínua. In the other years we chose the group of
each code, except where `category_source` is `ibge`. The series is still not perfect:

- Employees in agriculture are elementary workers until 2015, since the old codes do not tell the
  skilled ones apart. In 2012, 24% of the workers are in this group in the annual survey and 21%
  in PNAD Contínua.
- In 2002, part of the craft workers become machine operators. Most of them sew clothes.
- Shop owners with employees are managers, and the ones without are sales workers. From 1976 to
  1979 the codes do not tell them apart, and all of them are sales workers.
- All the domestic workers until 2015 are elementary workers, including nannies and cooks.
- The military police and the firefighters are with the armed forces, as in the groups of IBGE.

### ISCO codes and scales

`pnad.occupations` also has the code of each occupation in ISCO-08 (`isco` and `isco_name`), and
two scales that depend on it: `isei` (ISEI-08, socio-economic status) and `siops` (SIOPS-08,
prestige). Use them to compare people of different periods:

```python
codes = pnad.occupations(1990)
df = pnad.load(1990, ["occupation_week", "income_work_main", "weight"])
df["isei"] = df.occupation_week.map(codes.isei)
```

The codes of PNAD Contínua are the ones of ISCO-08, except for 6 that are not there. We
chose the ISCO-08 code of all the other years by the name and the description of each occupation,
and `isco_source` tells them apart. Four language models classified these occupations separately and
then saw the votes of each other. A person decided the cases in which fewer than three agreed. The
[RFC about the ISCO codes](https://github.com/fabiommendes/pnad/blob/master/dev/rfc/isco-08-codes-for-the-occupations-before-pnad-continua.md) has the
method, the votes and what is still open. Some codes, such as 8300, are groups of occupations, used
where the old code is too broad. They have 5% to 7% of the workers until 2001, and less than 3% from
2002 to 2015. The military police and the firefighters have the codes 5412 and 5411 of ISCO, even
though `category` puts them with the armed forces.

The scales come from [Ganzeboom and Treiman][ismf]. Cite them if you use `isei`, `siops` or
`social_class`.


## Position in employment and social class

`employment_position` is the position in the main job of the reference week, in every year:

- Employees: `EMPLOYEE_FORMAL` and `EMPLOYEE_INFORMAL` (with and without a signed work card),
  `STATUTORY` (military and civil servants with a statute), `DOMESTIC_FORMAL` and
  `DOMESTIC_INFORMAL`. `pnad.EmploymentPosition.EMPLOYEE` groups them.
- Others: `EMPLOYER`, `OWN_ACCOUNT`, `UNPAID` and `OWN_USE` (production of food or construction for
  the own household).

It is missing for people who were not working. `UNKNOWN` is for workers who did not declare it.

- **The statutory servants are an estimate until 1990**, when the survey did not ask about them.
  They are the employees without a work card in activities that are mostly public. IBGE asked it
  only in 1990, and there the rule finds 90% of them, and is right about 86% of the ones it finds.
  Until 1979 it misses the public health services, which had no code of their own.
- `OWN_USE` only exists from 1992 to 2015. Leave it out to compare with the other years, where
  these people do not count as workers.
- IBGE did not compute the position in 2001. We did it from the original questions, with a rule
  that gives the same result as IBGE for every person in 1992, 2002 and 2015.

`social_class` is the class of Erikson, Goldthorpe and Portocarero (EGP), from the occupation and
the position. `pnad.SocialClass` has the meaning of the eleven classes, and groups for the versions
with seven, five and three classes:

```python
df = pnad.load(2012, ["social_class", "weight"]).dropna()
manual = [c.name for c in pnad.SocialClass.categories() if c & pnad.SocialClass.MANUAL]
df.weight[df.social_class.isin(manual)].sum() / df.weight.sum()
```

- The survey does not ask who supervises other workers. Class `V` only has the occupations that
  are supervisors by name, so it is too small, and changes with the codes of 1981 and 2002.
- Employers with more than ten employees are in class `I`, but the number of employees is only
  known from 1992 on. Before, all of them are in class `IVA`, or in the class of their occupation.
- Unpaid workers have the class of the own-account workers, since they work in the business of the
  family. People in `OWN_USE` have no class.
- The rules are the ones of Ganzeboom and Treiman, with the changes described in
  `pnad/classification.py`. The main ones put street vendors with the vendors in stalls, and
  factory supervisors in class `V` instead of with the managers.


## Building the data

The build reads the files of the [IBGE site][ibge] as they are, so `ibge` has a copy of its
folders. [PNAD Contínua][continuous] needs one folder per year inside `ibge/continuous`, with the
zip file of the visit and the `input_PNADC_*.txt` of that year.

```sh
python -m pnad.build files ibge build         # convert everything to Parquet
PNAD_DATA=build pytest                        # compare the result with the IBGE totals
python -m pnad.build manifest build 2026.12   # write the checksums in pnad/manifest.json
```

The record layouts are in `pnad/layouts`. `python -m pnad.build layouts data` creates them
again from the documentation of IBGE, converted to text.


## Development

`scripts/check.sh` runs the linters, the type checker and the tests. The tests that need the
data are skipped if `PNAD_DATA` is not set.

[data]: https://github.com/fabiommendes/pnad-data/releases
[ibge]: https://ftp.ibge.gov.br/Trabalho_e_Rendimento/Pesquisa_Nacional_por_Amostra_de_Domicilios_anual/microdados/
[continuous]: https://ftp.ibge.gov.br/Trabalho_e_Rendimento/Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Anual/Microdados/Visita/
[ismf]: http://www.harryganzeboom.nl/ismf/index.htm
[isco]: https://isco.ilo.org/en/isco-08
[deflators]: https://www.ipea.gov.br/portal/images/stories/PDFs/TDs/td_0897.pdf
