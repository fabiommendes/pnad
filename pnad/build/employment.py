"""Social class of the workers, which has the same rule in both surveys."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..classification import social_classes
from ..enums import EmploymentPosition, SocialClass
from ..surveys import Survey
from .columns import Values


def social_class(
    year: int,
    survey: Survey,
    occupation: Values | None,
    position: Values | None,
    large_employer: np.ndarray | None,
) -> pd.Categorical:
    """Class of each worker, missing for people without a job or who produce for own use.

    Unpaid workers help the business of the family, so they have the class of the own-account
    workers. `large_employer` tells the employers with more than ten employees.
    """
    by_code = social_classes(year, survey=survey)
    classes = by_code.map(lambda name: float(SocialClass[name]))
    found = classes.reindex(pd.Index(pd.Series(occupation)))

    names = pd.Series(position).astype(object)
    employee = names.isin([m.name for m in EmploymentPosition.EMPLOYEE])
    employer = names == EmploymentPosition.EMPLOYER.name
    large = employer & (False if large_employer is None else large_employer)
    codes = np.select(
        [
            names.isna() | (names == EmploymentPosition.OWN_USE.name),
            names == EmploymentPosition.UNKNOWN.name,
            employee,
            large,
            employer,
        ],
        [
            np.nan,
            float(SocialClass.UNKNOWN),
            found["employee"],
            found["large_employer"],
            found["employer"],
        ],
        found["own_account"],
    )
    return SocialClass.categorical(codes)
