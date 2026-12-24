"""The pipelines a points head can be built with."""

import pytest
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

from fantasy_football.modelling.estimators import (
    MODEL_STEP,
    forest_pipeline,
    poisson_hgb_pipeline,
    poisson_xgb_pipeline,
)


@pytest.mark.parametrize(
    "factory", [forest_pipeline, poisson_hgb_pipeline, poisson_xgb_pipeline]
)
def test_every_pipeline_ends_in_the_model_step(factory) -> None:
    """Sample weights are routed to ``model``, so the name is a contract."""
    assert factory().steps[-1][0] == MODEL_STEP


def test_poisson_xgb_has_no_imputer_and_a_poisson_objective() -> None:
    """Nulls reach XGBoost untouched, and the objective is fixed."""
    pipe = poisson_xgb_pipeline(max_depth=2)
    model = pipe.named_steps[MODEL_STEP]

    assert not any(isinstance(step, SimpleImputer) for _, step in pipe.steps)
    assert isinstance(model, XGBRegressor)
    assert model.objective == "count:poisson"
    assert model.max_depth == 2
