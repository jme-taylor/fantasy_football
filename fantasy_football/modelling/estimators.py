"""Unfitted pipelines a points head can be built with.

A head takes one of these as a value -- its ``PIPELINE`` class variable,
or the ``pipeline`` argument to override it -- rather than overriding a
method, so trying another model is a constructor argument and not a
subclass. The head clones the template before every fit, so a template
is never fitted itself and can be shared.

Every pipeline here names its final step ``"model"``. The heads route
sample weights to it as ``model__sample_weight``, and log its parameters
as ``model__*``, so a pipeline that names it anything else fails to fit
or log.
"""

from typing import Any

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

#: The name every pipeline gives its estimator step.
MODEL_STEP = "model"


def forest_pipeline() -> Pipeline:
    """Build the median-imputing random-forest pipeline.

    Imputation lives inside the pipeline so it refits per fold on
    training data only. There is deliberately no scaler: it is a no-op
    for trees, and the notebook only carried one because it started with
    a linear model.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline ending in a ``RandomForestRegressor``.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (MODEL_STEP, RandomForestRegressor(n_jobs=-1)),
        ]
    )


def poisson_hgb_pipeline() -> Pipeline:
    """Build the median-imputing Poisson-loss gradient-boosting pipeline.

    For a count target fed straight into a Poisson, which a squared-error
    fit respects neither the non-negativity nor the mean-variance link of.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline ending in a Poisson ``HistGradientBoostingRegressor``.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (MODEL_STEP, HistGradientBoostingRegressor(loss="poisson")),
        ]
    )


def poisson_xgb_pipeline(**params: Any) -> Pipeline:
    """Build an XGBoost Poisson-rate pipeline, with no imputer.

    Fitted on a per-90 rate weighted by minutes, ``count:poisson`` is a
    Poisson model of the count with minutes as exposure. Its predictions
    are ``exp(...)``, so always positive: no scorer is ever predicted at
    exactly zero. There is no imputer because XGBoost routes a missing
    value down a learned branch, which lets a null ("no evidence") mean
    something other than the median.

    Parameters
    ----------
    **params : Any
        ``XGBRegressor`` keyword arguments. ``objective`` is fixed.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted single-step pipeline holding an ``XGBRegressor``.
    """
    return Pipeline(
        [(MODEL_STEP, XGBRegressor(**params, objective="count:poisson"))]
    )
