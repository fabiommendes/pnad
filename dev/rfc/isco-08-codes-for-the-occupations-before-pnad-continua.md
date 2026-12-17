---
type: rfc
status: draft
tags: [occupations, isco]
created: 2026-12-17
creator: Fábio Macêdo Mendes
---

# ISCO-08 codes for the occupations before PNAD Contínua

## Problem

PNAD Contínua uses codes based on ISCO-08. The annual survey used four other lists of occupations
(1976-1979, 1981-1990, 1992-2001 and 2002-2015), and IBGE does not publish a conversion to ISCO-08
for them. `pnad.occupations()` needs one, because the scales ISEI and SIOPS and the social class
(EGP) all depend on the ISCO-08 code.

The package has a first mapping, described here. It is good enough to use, but no specialist in
occupations reviewed it. This RFC stays open so that a later work can review it, with the reasons
and the weak points in one place.

## What is in place

The result is in the columns `isco` and `isco_source` of `pnad/occupation_codes/*.csv`.

### Rules

1. The first digit is the major group in the column `group`, which was decided before. The only
   exceptions are the military police (5412) and the firefighters (5411), in group 0.
2. The code is the unit group with most of the workers of the occupation in Brazil.
3. A broader group, such as 8300, is used only when the occupation covers several unit groups and
   none of them has a clear majority.
4. Ill-defined occupations have no ISCO code.

### Method

Four Claude models (Haiku, Sonnet, Opus and Fable) were the judges, in December 2026.

1. Each one classified the 1552 occupations that are not direct ISCO-08 codes, from the name and the
   description of IBGE, without seeing the answers of the others.
2. Where three agreed, the code of the three was accepted if the other judge was Haiku. If it was
   another judge, it had to defend the code or admit a mistake. 40 codes were defended.
3. For those 40 and the 134 without three equal votes, each judge saw all the votes and could change
   its own.
4. A person decided the 46 that still had fewer than three equal votes, and gave the army of 2002
   the same code as the navy and the air force.

| Decided by | `decided_by` | Occupations |
| --- | --- | ---: |
| Four equal votes | `unanimous` | 1204 |
| Three equal votes in step 1, or after a judge admitted a mistake | `majority` | 173 |
| Three or four equal votes in step 3 | `second vote` | 128 |
| A person | `person` | 47 |

[`isco-votes.csv`](isco-votes.csv) has one row per occupation: the share of the workers, the code,
who decided it, the first vote of each judge and, for the 174 occupations of step 3, the second vote
and its reason. The share is the one of a single year:
1979, 1990, 1999 and 2012 for the annual survey, and 2023 for PNAD Contínua.

### Decisions of the person with most workers

| Occupation | Period | Workers | ISCO-08 | Other candidates |
| --- | --- | ---: | --- | --- |
| Gerentes de produção e operações | 2002 | 2.2% | 1420 | 1400, 1321, 1300 |
| Desenhistas industriais, escultores, pintores | 2002 | 0.6% | 2651 | 2166, 2163 |
| Mecânicos sem especificação | 1981, 1992 | 0.5% | 7233 | 7231 |
| Professor de ensino não especificado | 1976, 1981, 1992 | 0.1% to 0.5% | 2300 | 2359 |
| Outros administradores e gerentes | 1981, 1992 | 0.3% | 1219 | 1439, 1120 |
| Proprietários nos serviços, conta própria | 1981, 1992 | 0.3% | 5249 | 5169, 5221 |
| Chefe de seção de compra e venda | 1976 | 0.2% | 3341 | 3320 |
| Professores de educação física | 2002 | 0.2% | 2330 | 2359 |
| Militares do exército | 2002 | 0.2% | 0000 | 0310 |

### Social class

The EGP class comes from the conversion tools of Ganzeboom and Treiman, with the changes listed in
`pnad/classification.py`. Two choices are about the position and not about the occupation: unpaid
workers have the class of the own-account workers, and people who only produce for their own use
have no class.

## Checks

The mean ISEI of the workers, where both surveys exist:

| Year | Annual survey | PNAD Contínua |
| --- | ---: | ---: |
| 2012 | 33.3 | 34.1 |
| 2013 | 33.6 | 34.5 |
| 2014 | 33.7 | 34.9 |
| 2015 | 33.9 | 35.3 |

- The share of each social class differs by at most 1.6 points between the two surveys.
- The change of list from 2001 to 2002 moves the mean ISEI from 30.7 to 30.9.
- `tests/test_classification.py` checks that the codes exist and follow rule 1.

## Known weak points

- **The judges are not independent.** They are models of the same company, so they can share the
  same mistakes. Four equal votes are not a proof. In step 3 they also saw each other's votes.
- **The major group was fixed.** It blocks the natural ISCO-08 code of some occupations: police
  chiefs (group 2), tyre repairers of 2002 (code 9921, group 9) and nannies of 1992 (code 802, group
  9).
- **The gap to PNAD Contínua grows** from 0.8 to 1.4 points of ISEI between 2012 and 2015. A first
  mapping, made by one model, was 0.4 closer. Almost all the difference comes from two occupations
  of 2002: 1310 (from 1300 to 1420) and 6129, "Produtores agrícolas" (from 6110 to 6111).
- **Broad groups.** Occupations with a group code have 5% to 7% of the workers until 2001, and less
  than 3% from 2002 to 2015. The main ones are the drivers (8300), the manual workers without
  specification (9300) and the managers of support areas (1200).
- **One code for each occupation.** An occupation that mixes several jobs gets a single code, for
  every worker and every year of the period.
- **The scales are international.** ISEI-08 and SIOPS-08 do not come from Brazilian data only.

## Options for the review

- (a) **A specialist reviews the occupations with most workers.** Start with `person` and
  `second vote`, and sort by `workers_percent`. It is the cheapest step.
- (b) **Use the activity and the position to split broad occupations.** A driver in passenger
  transport and one in freight would have different codes. The ISCO code would depend on the person,
  so it would be a new column in the data, and not a table of codes.
- (c) **Compare the distributions of 2012 to 2015.** Both surveys covered the same population with
  different lists, which shows where a code of 2002 is far from PNAD Contínua. It says nothing about
  the older lists.
- (d) **Use a published conversion.** The one from CBO 2002 to ISCO-88 that we found covers 350 of
  the 512 codes of 2002, and had large mistakes in our comparison. It is useful to find differences,
  not as a source.

We recommend (a) and (c) first. Option (b) is a separate design.

## Open questions

1. Can the review change the major group, or does rule 1 stay?
2. Should `occupations()` tell which codes are less certain, for example with `decided_by`?
3. Should the occupation 1310 of 2002 depend on the position? 48% of its workers in 2012 were
   employers, and 21% worked in restaurants.
4. Should the analysis of long series use two digits of ISCO-08? In step 1 the four judges agreed on
   the first two digits of 93% of the occupations, and on all four digits of 78%.

A change of codes also changes `social_class` in the built files, so it needs a new data release.
