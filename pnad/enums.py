"""Codes of the categorical columns.

The members are bit flags, so a group works as a mask: `State.BA & State.NORDESTE`
is true, and so is `Race.BLACK & Race.DARK`.
"""

from __future__ import annotations

import enum

import numpy as np
import pandas as pd


class Category(enum.IntFlag):
    """Flag with members for the categories of a column, and for groups of them."""

    @classmethod
    def categories(cls) -> tuple[Category, ...]:
        """The members that are categories, without the groups."""
        return CATEGORIES[cls]

    @classmethod
    def dtype(cls) -> pd.CategoricalDtype:
        return pd.CategoricalDtype([member.name for member in cls.categories()])

    @classmethod
    def categorical(cls, codes: np.ndarray) -> pd.Categorical:
        """Convert an array with the values of the members to their names."""
        positions = {int(member): i for i, member in enumerate(cls.categories())}
        unique, inverse = np.unique(codes, return_inverse=True)
        return pd.Categorical.from_codes(
            np.array([positions[int(code)] for code in unique], dtype=np.int8)[inverse],
            dtype=cls.dtype(),
        )


class Gender(Category):
    UNKNOWN = 0b000
    MALE = 0b001
    FEMALE = 0b010
    OTHER = 0b100
    NON_MALE = FEMALE | OTHER
    NON_FEMALE = MALE | OTHER
    KNOWN = MALE | FEMALE | OTHER


class Race(Category):
    UNKNOWN = 0b00000
    ASIAN = 0b00001
    BLACK = 0b00010
    BROWN = 0b00100
    INDIGENOUS = 0b01000
    WHITE = 0b10000

    KNOWN = ASIAN | BLACK | BROWN | INDIGENOUS | WHITE
    COLORED = BLACK | BROWN | INDIGENOUS
    LIGHT = WHITE | ASIAN
    DARK = BLACK | BROWN

    NON_ASIAN = KNOWN & (~ASIAN)
    NON_BLACK = KNOWN & (~BLACK)
    NON_BROWN = KNOWN & (~BROWN)
    NON_INDIGENOUS = KNOWN & (~INDIGENOUS)
    NON_WHITE = KNOWN & (~WHITE)


class HouseholdRole(Category):
    """Relation of a person to the person in charge of the household."""

    UNKNOWN = 0b0
    HEAD = 0b1
    SPOUSE = 0b10
    CHILD = 0b100
    OTHER_RELATIVE = 0b1000
    NON_RELATIVE = 0b10000
    BOARDER = 0b100000
    DOMESTIC_WORKER = 0b1000000
    WORKER_RELATIVE = 0b10000000
    NON_RESIDENT = 0b100000000

    KNOWN = (
        HEAD
        | SPOUSE
        | CHILD
        | OTHER_RELATIVE
        | NON_RELATIVE
        | BOARDER
        | DOMESTIC_WORKER
        | WORKER_RELATIVE
        | NON_RESIDENT
    )
    RELATIVE = HEAD | SPOUSE | CHILD | OTHER_RELATIVE
    #: The people whose income IBGE adds to the income of the household.
    COUNTED = RELATIVE | NON_RELATIVE


class State(Category):
    UNKNOWN = 0b0

    # Sul
    RS = 0b1001
    SC = 0b1010
    PR = 0b1100

    # Sudeste
    SP = 0b10001 << 4
    RJ = 0b10010 << 4
    MG = 0b10100 << 4
    ES = 0b11000 << 4

    # Centro-oeste
    MS = 0b10001 << 9
    MT = 0b10010 << 9
    GO = 0b10100 << 9
    DF = 0b11000 << 9

    # Nordeste
    BA = 0b1000000001 << 14
    AL = 0b1000000010 << 14
    SE = 0b1000000100 << 14
    PE = 0b1000001000 << 14
    PB = 0b1000010000 << 14
    RN = 0b1000100000 << 14
    CE = 0b1001000000 << 14
    PI = 0b1010000000 << 14
    MA = 0b1100000000 << 14

    # Norte
    TO = 0b10000001 << 24
    PA = 0b10000010 << 24
    AP = 0b10000100 << 24
    AM = 0b10001000 << 24
    RR = 0b10010000 << 24
    AC = 0b10100000 << 24
    RO = 0b11000000 << 24

    # Regions
    SUL = 0b1000
    SUDESTE = 0b10000 << 4
    CENTRO_OESTE = 0b10000 << 9
    NORDESTE = 0b1000000000 << 14
    NORTE = 0b10000000 << 24

    # Masks
    ANY_REGION = SUL | SUDESTE | CENTRO_OESTE | NORTE | NORDESTE
    SUL_SUDESTE = SUL | SUDESTE
    NORTE_NORDESTE = NORTE | NORDESTE
    NON_SUL = ANY_REGION & ~SUL
    NON_SUDESTE = ANY_REGION & ~SUDESTE
    NON_CENTRO_OESTE = ANY_REGION & ~CENTRO_OESTE
    NON_NORDESTE = ANY_REGION & ~NORDESTE
    NON_NORTE = ANY_REGION & ~NORTE

    @property
    def verbose_name(self) -> str:
        return STATE_NAMES.get(self, self.name or "")


STATE_NAMES = {
    # Região norte
    State.RO: "Rondônia",
    State.AC: "Acre",
    State.AM: "Amazonas",
    State.RR: "Roraima",
    State.PA: "Pará",
    State.AP: "Amapá",
    State.TO: "Tocantins",
    # Região nordeste
    State.MA: "Maranhão",
    State.PI: "Piauí",
    State.CE: "Ceará",
    State.RN: "Rio Grande do Norte",
    State.PB: "Paraíba",
    State.PE: "Pernambuco",
    State.AL: "Alagoas",
    State.SE: "Sergipe",
    State.BA: "Bahia",
    # Região sudeste
    State.MG: "Minas Gerais",
    State.ES: "Espírito Santo",
    State.RJ: "Rio de Janeiro",
    State.SP: "São Paulo",
    # Região sul
    State.PR: "Paraná",
    State.SC: "Santa Catarina",
    State.RS: "Rio Grande do Sul",
    # Região centro-oeste
    State.MS: "Mato Grosso do Sul",
    State.MT: "Mato Grosso",
    State.GO: "Goiás",
    State.DF: "Distrito Federal",
}

CATEGORIES: dict[type[Category], tuple[Category, ...]] = {
    Gender: (Gender.UNKNOWN, Gender.MALE, Gender.FEMALE),
    Race: (Race.UNKNOWN, Race.ASIAN, Race.BLACK, Race.BROWN, Race.INDIGENOUS, Race.WHITE),
    HouseholdRole: (
        HouseholdRole.UNKNOWN,
        HouseholdRole.HEAD,
        HouseholdRole.SPOUSE,
        HouseholdRole.CHILD,
        HouseholdRole.OTHER_RELATIVE,
        HouseholdRole.NON_RELATIVE,
        HouseholdRole.BOARDER,
        HouseholdRole.DOMESTIC_WORKER,
        HouseholdRole.WORKER_RELATIVE,
        HouseholdRole.NON_RESIDENT,
    ),
    State: tuple(STATE_NAMES),
}
