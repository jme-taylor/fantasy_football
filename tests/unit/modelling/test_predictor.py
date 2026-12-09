"""Shared predictor machinery that is not specific to any one model."""

from fantasy_football.modelling.predictor import loggable


def test_undefined_metrics_are_kept_out_of_mlflow() -> None:
    """A nan reaching MLflow kills the run when the model is logged."""
    metrics = {
        "brier": 0.1,
        "no_form_top_decile_ratio": float("nan"),
        "ratio": float("inf"),
    }

    assert loggable(metrics) == {"brier": 0.1}
