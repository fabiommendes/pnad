from __future__ import annotations

import numpy as np
import pytest

from pnad import EmploymentPosition, Gender, HouseholdRole, Race, SocialClass, State

C = SocialClass


@pytest.mark.parametrize(
    "category", [EmploymentPosition, Gender, HouseholdRole, Race, SocialClass, State]
)
def test_codes_become_the_names_of_the_members(category):
    members = category.categories()
    converted = category.categorical(np.array([int(member) for member in members]))
    assert list(converted) == [member.name for member in members]


def test_nan_is_missing():
    assert Race.categorical(np.array([np.nan, int(Race.WHITE)])).isna().tolist() == [True, False]


@pytest.mark.parametrize(
    "groups",
    [
        (C.SERVICE, C.ROUTINE, C.PETTY_BOURGEOISIE, C.IVC, C.SKILLED, C.VIIA, C.VIIB),
        (C.WHITE_COLLAR, C.PETTY_BOURGEOISIE, C.FARM, C.SKILLED, C.VIIA),
        (C.NON_MANUAL, C.FARM, C.MANUAL),
    ],
)
def test_each_social_class_belongs_to_one_group_of_the_collapsed_versions(groups):
    for member in C.categories()[1:]:
        assert sum(bool(member & group) for group in groups) == 1


def test_group_is_not_a_category():
    with pytest.raises(KeyError):
        Race.categorical(np.array([int(Race.DARK)]))


@pytest.mark.parametrize(
    ("region", "size"),
    [
        (State.NORTE, 7),
        (State.NORDESTE, 9),
        (State.SUDESTE, 4),
        (State.SUL, 3),
        (State.CENTRO_OESTE, 4),
    ],
)
def test_each_state_belongs_to_one_region(region, size):
    assert sum(bool(state & region) for state in State.categories()) == size


def test_verbose_name():
    assert State.DF.verbose_name == "Distrito Federal"


def test_counted_roles_are_the_ones_that_ibge_adds_to_the_income_of_the_household():
    counted = {role.name for role in HouseholdRole.categories() if role & HouseholdRole.COUNTED}
    assert counted == {"HEAD", "SPOUSE", "CHILD", "OTHER_RELATIVE", "NON_RELATIVE"}
