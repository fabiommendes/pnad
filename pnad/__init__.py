"""Microdata of the Brazilian PNAD household survey as pandas data frames."""

from __future__ import annotations

from .classification import occupations
from .enums import EmploymentPosition, Gender, HouseholdRole, Race, SocialClass, State
from .loader import DataNotFound, fields, load, load_household, load_person, load_raw
from .prices import deflator
from .surveys import YEARS, years

__version__ = "1.0.0a5"
__all__ = [
    "YEARS",
    "DataNotFound",
    "EmploymentPosition",
    "Gender",
    "HouseholdRole",
    "Race",
    "SocialClass",
    "State",
    "deflator",
    "fields",
    "load",
    "load_household",
    "load_person",
    "load_raw",
    "occupations",
    "years",
]
