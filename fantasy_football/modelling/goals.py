import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import ClassVar, override

import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss, log_loss

from fantasy_football.constants import LONG_ROLLING_WINDOW, ROLLING_WINDOW
from fantasy_football.features.match_form import (
    NO_FORM_COLUMN,
    PENALTY_EXPOSURE_COLUMN,
    SHRUNK_SEASON_TO_DATE_COLUMN,
    per90_column_name,
    shrunk_column_names,
)
from fantasy_football.features.team_elo import ELO_COLUMNS
from fantasy_football.modelling.components import (
    GOALS_POINTS_BY_POSITION,
    Component,
    RateComponent,
)
from fantasy_football.modelling.defcon import (
    MINUTES_FLOOR as DEFCON_MINUTES_FLOOR,
)
from fantasy_football.modelling.distributions import PoissonCounts
from fantasy_football.modelling.estimators import poisson_xgb_pipeline
from fantasy_football.modelling.metrics import (
    count_poisson_deviance,
    top_decile_ratio,
)
from fantasy_football.modelling.points import (
    PositionPointsPredictor,
    position_dummy_names,
)
from fantasy_football.modelling.predictor import ModelSpec
from fantasy_football.storage.coverage import FCI_SEASONS
from fantasy_football.storage.tables import (
    POINTS_COMPONENT,
    TEST_POINTS_PREDICTION,
)

logger = logging.getLogger(__name__)

#: The model's primary position, which keys its registered name and
#: its evaluation. It scores and writes every position in
#: :data:`TRAINING_POSITIONS` -- see ``SERVING_POSITIONS``.
POSITION = "DEF"

#: The outfield positions the one artefact is fitted on, and
#: writes component rows for.
TRAINING_POSITIONS: tuple[str, ...] = ("DEF", "MID", "FWD")

REGISTERED_MODEL = "goals_rate_regressor"
PRODUCTION_ALIAS = "production"
EXPERIMENT_NAME = "goals-rate-model"

#: Seasons with the expected-goals and penalty counters this reads.
TRAINING_SEASONS = FCI_SEASONS

# Higher than the defcon head's fifteen, deliberately. Goals are far
# spikier: a substitute who scores in fifteen minutes enters the fit at
# six goals per 90 against a population mean nearer 0.15, and minutes
# weighting alone does not take that leverage away.
#
# It bounds what this head *learns* from, not what it scores. The
# scoring floor has to match the sibling components' or a short
# appearance loses its whole composed prediction rather than just its
# goals term.
MINUTES_FLOOR = 30
SCORING_MINUTES_FLOOR = DEFCON_MINUTES_FLOOR

#: The shallow setting from notebooks/261207_goals_improvement.ipynb,
#: the best of the three compared there. Seeded, so a retrain on the
#: same data reproduces the model.
GOALS_XGB_PARAMS: dict[str, object] = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    # With minutes as weights a leaf's hessian is roughly minutes times
    # rate, so 10 is about one full match's worth of evidence.
    "min_child_weight": 10,
    "random_state": 0,
    "n_jobs": -1,
}

# Chance quality and volume settled over more than five appearances,
# where one big chance in a cameo cannot pass for an elite striker.
_SHRUNK_COLUMNS = [
    *shrunk_column_names(ROLLING_WINDOW),
    SHRUNK_SEASON_TO_DATE_COLUMN,
]
_BOX_TOUCHES = per90_column_name("touches_opposition_box", LONG_ROLLING_WINDOW)


@dataclass(frozen=True, slots=True)
class GoalsMetrics:
    """Scores for the goals head over one fold.

    Scored at match scale rather than on the per-90 rate, for the same
    reason the defcon head is: almost every row is a zero, and a rate
    error is minimised by predicting nothing at all.

    ``top_decile_ratio`` is predicted over actual goals among the tenth
    of rows with the highest predicted rate. Below one means the head
    under-predicts its own best players, which is the compression a
    squared-error forest is expected to show -- and that decile is the
    one holding every player worth captaining.

    Attributes
    ----------
    poisson_deviance : float
        The poisson deviance score. This tells us how
    """

    poisson_deviance: float
    brier: float
    logloss: float
    base_rate_brier: float
    skill_score: float
    scoring_rate: float
    rate_mae: float
    top_decile_ratio: float

    def as_dict(self) -> dict[str, float]:
        """Return the metric names and values, one level deep."""
        return asdict(self)


class GoalsRatePredictor(PositionPointsPredictor):
    """Predicts goals per 90 for outfielders, with no minutes features."""

    POSITION = POSITION
    TRAINING_POSITIONS = TRAINING_POSITIONS
    SERVING_POSITIONS = TRAINING_POSITIONS
    TARGET = "goals_per_90"
    COMPONENT = Component.GOALS
    COMPONENT_IMPL = RateComponent(
        Component.GOALS, points_per_event=GOALS_POINTS_BY_POSITION
    )
    TRAINING_SEASONS = TRAINING_SEASONS
    WEIGHT_COLUMN = "minutes"
    EXTRA_COLUMNS = (
        "m.goals_scored AS goals_scored",
        "m.minutes AS minutes",
    )
    # A null flag means the form join missed entirely, which is the same
    # thing the flag exists to report. Left alone it would read as a
    # third state the model never sees in training.
    FEATURE_FILLS: ClassVar[dict[str, float]] = {NO_FORM_COLUMN: 1.0}
    # A Poisson rate with minutes as exposure, so never exactly zero: the
    # forest it replaced put real scorers at 0, which the deviance prices
    # at ~41 apiece. No imputer, since a null shrunk rate means "no
    # evidence" and the trees learn where that goes.
    PIPELINE = poisson_xgb_pipeline(**GOALS_XGB_PARAMS)

    FEATURES = [
        "is_home",
        *position_dummy_names(TRAINING_POSITIONS),
        NO_FORM_COLUMN,
        "goals_scored_per90_rolling_5",
        "xg_per90_rolling_5",
        "xa_per90_rolling_5",
        PENALTY_EXPOSURE_COLUMN,
        *_SHRUNK_COLUMNS,
        _BOX_TOUCHES,
        "xg_for_rolling_5",
        "goals_for_rolling_5",
        "xg_against_rolling_5",
        "goals_against_rolling_5",
        *ELO_COLUMNS,
    ]

    PLAYER_FORM_COLUMNS = [
        NO_FORM_COLUMN,
        "goals_scored_per90_rolling_5",
        "xg_per90_rolling_5",
        "xa_per90_rolling_5",
        PENALTY_EXPOSURE_COLUMN,
        *_SHRUNK_COLUMNS,
        _BOX_TOUCHES,
    ]
    ELO_COLUMNS: ClassVar[list[str]] = list(ELO_COLUMNS)
    OWN_TEAM_COLUMNS = ["xg_for_rolling_5", "goals_for_rolling_5"]
    OPPOSITION_COLUMNS = ["xg_against_rolling_5", "goals_against_rolling_5"]
    MINUTES_COLUMNS: ClassVar[list[str]] = []

    @property
    @override
    def target_sql(self) -> str:
        """Return goals per 90, as FPL published them."""
        return "m.goals_scored * 90.0 / nullif(m.minutes, 0) AS goals_per_90"

    @property
    @override
    def row_filter(self) -> str:
        """Match the other DEF components' floor, and nothing tighter.

        Every restriction here removes a leg from the composed
        prediction, not just from the fit: a defender with an
        ``appearance``, a ``defcon`` and an ``assists`` but no ``goals``
        is incomplete, and ``compose`` drops him entirely. So this is
        the floor the sibling components use and no more; what this head
        may not *learn* from is in :attr:`training_row_filter`.
        """
        return f"\n  AND m.minutes >= {SCORING_MINUTES_FLOOR}"

    @property
    @override
    def training_row_filter(self) -> str:
        """Drop cameos and legs with no goal count.

        A cameo's per-90 rate is arithmetic noise with enormous
        leverage. A leg with no published count has no target at all.
        Both are still *scored*, and cameos are still tested on in cross
        validation.

        No-form rows -- debuts and new signings -- are fitted on. Their
        rate features are null and come back as the imputed median,
        which alone would read a debut striker as an average defender.
        It is :data:`NO_FORM_COLUMN` that stops it: fitted on, the flag
        varies, so the trees can split debuts off and learn their rate
        from position and team form. Excluded, it was constant at zero
        and the model never read it.
        """
        return (
            f"\n  AND m.minutes >= {MINUTES_FLOOR}"
            "\n  AND m.goals_scored IS NOT NULL"
        )

    @override
    def fold_metrics(
        self, test_df: pl.DataFrame, predicted: Sequence[float]
    ) -> GoalsMetrics:
        """Score the fold at match scale, not on the per-90 rate.

        Actual minutes build the expected count rather than the minutes
        model's forecast, which isolates this head's error from that
        model's.
        """
        minutes = test_df["minutes"].cast(pl.Float64).to_numpy()
        rate = np.clip(np.asarray(predicted, dtype=float), 0.0, None)
        expected = rate * minutes / 90.0
        goals = test_df["goals_scored"].cast(pl.Float64).to_numpy()
        scored = (goals > 0).astype(int)
        probability = PoissonCounts().p_at_least(expected, 1)
        base_rate = float(np.mean(scored))
        baseline = np.full_like(probability, base_rate)
        brier = float(brier_score_loss(scored, probability, pos_label=1))
        base_brier = float(brier_score_loss(scored, baseline, pos_label=1))
        return GoalsMetrics(
            poisson_deviance=count_poisson_deviance(goals, expected),
            brier=brier,
            # Labelled for the same reason the defcon head labels them: a
            # fold in which nobody scores is single-class, and both
            # metrics infer their labels from the data unless told.
            logloss=float(
                log_loss(
                    scored,
                    np.clip(probability, 1e-9, 1 - 1e-9),
                    labels=[0, 1],
                )
            ),
            base_rate_brier=base_brier,
            skill_score=1.0 - brier / base_brier if base_brier else 0.0,
            scoring_rate=base_rate,
            rate_mae=float(
                np.average(
                    np.abs(rate - test_df[self.TARGET].to_numpy()),
                    weights=minutes,
                )
            ),
            top_decile_ratio=top_decile_ratio(rate, goals, expected),
        )


GOALS_SPEC = ModelSpec(
    registered_model_name=REGISTERED_MODEL,
    production_alias=PRODUCTION_ALIAS,
    table=POINTS_COMPONENT,
    evaluation_table=TEST_POINTS_PREDICTION,
    position=POSITION,
    component=Component.GOALS,
)
