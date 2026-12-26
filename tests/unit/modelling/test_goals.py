"""The pooled goals rate head.

The tests that matter most are the ones pinning where the goals target
comes from and who the model is allowed to learn from. Both are silent
if they go wrong: a target reading the wrong source leaves the residual
deducting something else, and a training filter reading ``POSITION``
rather than ``TRAINING_POSITIONS`` quietly turns the pooled model back
into a defenders-only one with almost no goals in it.
"""

import polars as pl
import pytest
from xgboost import XGBRegressor

from fantasy_football.modelling.components import (
    GOALS_POINTS_BY_POSITION,
    Component,
)
from fantasy_football.modelling.folds import (
    ExpandingGameweekFoldStrategy,
    Fold,
    FoldTestKey,
)
from fantasy_football.modelling.goals import (
    GOALS_SPEC,
    MINUTES_FLOOR,
    SCORING_MINUTES_FLOOR,
    GoalsRatePredictor,
)
from fantasy_football.modelling.points import position_dummy_names
from fantasy_football.modelling.predictor import FIT_COLUMN
from fantasy_football.storage.tables import (
    PLAYER_MATCH,
    PLAYER_MATCH_FPL,
    PLAYER_MATCH_OPTA,
    PLAYER_SEASON,
    PLAYER_WEEK,
    TEAM_FIXTURE,
)
from tests.unit.modelling.conftest import (
    ARSENAL,
    GW1_KICKOFF,
    SEASON,
    SLUGS,
    TEAM_IDS,
    UNITED,
    append_rows,
)

# Two gameweeks: the first is a debut with no form behind it, the
# second has a window built from the first.
GWS = (1, 2)


def _gw2(predictor):
    """Return the training rows with a form window behind them.

    The gw1 debut is fitted on too; these tests are about the row under
    test, not about who is fitted on.
    """
    return predictor.build_training_data().filter(pl.col("gw") == 2)


def _predictor(cls, spec, connection):
    """Build a predictor against the test database."""
    return cls(
        experiment_name="test",
        params={},
        model_spec=spec,
        connection=connection,
        fold_strategy=ExpandingGameweekFoldStrategy(),
    )


def _seed_player(
    connection,
    *,
    element: int = 1,
    position: str = "DEF",
    minutes: int = 90,
    goals: tuple[int, int] = (0, 0),
    total_points: int = 6,
) -> None:
    """Seed one player's two-gameweek run for the given position."""
    match_id = f"25-26-prem-{SLUGS[UNITED]}-vs-{SLUGS[ARSENAL]}"
    append_rows(
        PLAYER_SEASON,
        connection,
        [{"season": SEASON, "element": element, "position": position}],
    )
    for gw in GWS:
        kickoff = GW1_KICKOFF.replace(day=GW1_KICKOFF.day + 7 * (gw - 1))
        append_rows(
            PLAYER_WEEK,
            connection,
            [
                {
                    "season": SEASON,
                    "gw": gw,
                    "element": element,
                    "position": position,
                    "team": UNITED,
                }
            ],
        )
        append_rows(
            PLAYER_MATCH,
            connection,
            [
                {
                    "season": SEASON,
                    "gw": gw,
                    "element": element,
                    "opponent": TEAM_IDS[ARSENAL],
                    "is_home": True,
                    "minutes": minutes,
                    "total_points": total_points,
                    "yellow_cards": 0,
                    "red_cards": 0,
                    "goals_scored": goals[gw - 1],
                    "assists": 0,
                    "saves": 0,
                    "penalties_saved": 0,
                    "goals_conceded": 0,
                    "kickoff_time": kickoff,
                }
            ],
        )
        append_rows(
            PLAYER_MATCH_OPTA,
            connection,
            [
                {
                    "season": SEASON,
                    "gw": gw,
                    "element": element,
                    "match_id": match_id,
                    "competition": "prem",
                    "minutes_played": minutes,
                    "xg": 0.3,
                    "goals": goals[gw - 1] + 5,
                }
            ],
        )
        append_rows(
            PLAYER_MATCH_FPL,
            connection,
            [
                {
                    "season": SEASON,
                    "gw": gw,
                    "element": element,
                    "fixture": gw,
                    "opponent_team": TEAM_IDS[ARSENAL],
                    "minutes": minutes,
                    "goals_scored": goals[gw - 1],
                    # Published nils, not absent counts: the residual
                    # needs them to keep the leg in its fit.
                    "assists": 0,
                    "clean_sheets": 0,
                }
            ],
        )


def _seed_fixtures(connection) -> None:
    """Seed both clubs' fixtures, which the club-name bridge reads."""
    for gw in GWS:
        kickoff = GW1_KICKOFF.replace(day=GW1_KICKOFF.day + 7 * (gw - 1))
        append_rows(
            TEAM_FIXTURE,
            connection,
            [
                {
                    "season": SEASON,
                    "gw": gw,
                    "team": team,
                    "is_home": is_home,
                    "opposition": opposition,
                    "kickoff_time": kickoff,
                }
                for team, is_home, opposition in [
                    (UNITED, True, ARSENAL),
                    (ARSENAL, False, UNITED),
                ]
            ],
        )


# --- What the model predicts ------------------------------------------


def test_target_reads_fpls_count_not_optas(connection) -> None:
    """The target is the count FPL settled the points on."""
    _seed_fixtures(connection)
    _seed_player(connection, goals=(1, 2))
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor)

    assert frame["goals_per_90"].item() == pytest.approx(2.0)
    assert frame["goals_scored"].item() == 2


def test_target_survives_a_lagging_vaastav_table(connection) -> None:
    """Vaastav trails the live season; the spine does not."""
    _seed_fixtures(connection)
    _seed_player(connection, goals=(1, 2))
    connection.execute("DELETE FROM player_match_fpl")
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor)

    assert frame["goals_scored"].item() == 2


def test_the_target_is_per_ninety_not_per_match(connection) -> None:
    """Half a match with a goal in it is twice the rate."""
    _seed_fixtures(connection)
    _seed_player(connection, minutes=45, goals=(1, 1))
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor)

    assert frame["goals_per_90"].item() == pytest.approx(2.0)


# --- Who the model learns from ----------------------------------------


def test_every_outfield_position_reaches_the_training_frame(
    connection,
) -> None:
    """Pooled means pooled: a defenders-only frame is the failure."""
    _seed_fixtures(connection)
    for element, position in ((1, "DEF"), (2, "MID"), (3, "FWD")):
        _seed_player(connection, element=element, position=position)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor)

    assert frame.height == 3


def test_goalkeepers_are_left_out_of_the_fit(connection) -> None:
    """Their goals are so rare the rows are only a drag on the mean."""
    _seed_fixtures(connection)
    _seed_player(connection, element=1, position="DEF")
    _seed_player(connection, element=2, position="GK")
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor)

    assert frame.height == 1


def test_position_reaches_the_model_as_indicator_columns(
    connection,
) -> None:
    """A tree cannot split on a string, and there is no encoder."""
    _seed_fixtures(connection)
    for element, position in ((1, "DEF"), (2, "MID"), (3, "FWD")):
        _seed_player(connection, element=element, position=position)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = _gw2(predictor).sort("element")

    assert frame["is_defender"].to_list() == [1.0, 0.0, 0.0]
    assert frame["is_midfielder"].to_list() == [0.0, 1.0, 0.0]
    assert frame["is_forward"].to_list() == [0.0, 0.0, 1.0]


def test_a_single_position_model_gets_no_indicator_columns() -> None:
    """Constant columns teach a tree nothing and cost it a split."""
    assert position_dummy_names(("DEF",)) == []
    assert position_dummy_names(("DEF", "MID")) == [
        "is_defender",
        "is_midfielder",
    ]


# --- Which rows are dropped -------------------------------------------


def test_short_appearances_are_dropped_from_the_fit(connection) -> None:
    """A goal in a cameo is a per-90 rate with enormous leverage."""
    _seed_fixtures(connection)
    _seed_player(connection, minutes=MINUTES_FLOOR - 1, goals=(1, 1))
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    assert predictor.build_training_data().is_empty()


def test_rows_with_no_form_behind_them_are_fitted_on(connection) -> None:
    """Debuts are fitted on, so the model can learn what the flag means.

    Excluded, the no-form flag was zero on every training row and the
    trees could never split on it: a debut's imputed rates read as a
    median player rather than as a guess.
    """
    _seed_fixtures(connection)
    _seed_player(connection)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = predictor.build_training_data().sort("gw")

    assert frame["gw"].to_list() == [1, 2]
    assert frame["has_no_form"].to_list() == [1.0, 0.0]


# --- The decomposition holds ------------------------------------------


def test_a_goal_is_worth_what_the_position_pays() -> None:
    """One rate, three prices, which is why the model predicts a rate."""
    assert GOALS_POINTS_BY_POSITION["DEF"] == 6.0
    assert GOALS_POINTS_BY_POSITION["MID"] == 5.0
    assert GOALS_POINTS_BY_POSITION["FWD"] == 4.0
    assert GoalsRatePredictor.COMPONENT is Component.GOALS


# --- Training scope is not scoring scope ------------------------------


def test_every_served_position_is_scored(connection) -> None:
    """One artefact writes rows for all three outfield positions.

    The rows must carry the position they came from, not the model's
    primary one: a midfielder filed as a defender has his goals priced
    at six points, and nothing downstream can tell -- the component name
    is legitimate either way.
    """
    _seed_fixtures(connection)
    for element, position in ((1, "DEF"), (2, "MID"), (3, "FWD")):
        _seed_player(connection, element=element, position=position)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    assert _gw2(predictor).height == 3
    scored = predictor.scoring_frame()
    assert sorted(scored["element"].unique().to_list()) == [1, 2, 3]

    stamped = (
        scored.with_columns(position=predictor._served_position())
        .unique(subset=["element"])
        .sort("element")
    )
    assert stamped["position"].to_list() == ["DEF", "MID", "FWD"]


def test_short_appearances_are_still_scored(connection) -> None:
    """A leg dropped from the fit still needs its component written.

    DEF declares five components now, and a leg missing any one of them
    is dropped from the composed prediction altogether -- so a stricter
    fit here would delete predictions the other four were happy to
    make.
    """
    _seed_fixtures(connection)
    _seed_player(connection, minutes=MINUTES_FLOOR - 1, goals=(1, 1))
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    assert predictor.build_training_data().is_empty()
    assert not predictor.scoring_frame().is_empty()


def test_the_scoring_floor_matches_the_sibling_components(
    connection,
) -> None:
    """The floor a leg must clear to be scored is the shared one."""
    from fantasy_football.modelling.defcon import (
        MINUTES_FLOOR as DEFCON_FLOOR,
    )

    assert SCORING_MINUTES_FLOOR == DEFCON_FLOOR
    assert MINUTES_FLOOR > SCORING_MINUTES_FLOOR


def test_no_form_rows_are_still_scored(connection) -> None:
    """A debutant has to be predicted for, however little is known."""
    _seed_fixtures(connection)
    _seed_player(connection)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    assert predictor.scoring_frame()["gw"].sort().to_list() == [1, 2]


def test_a_scored_debutant_is_flagged_rather_than_imputed_silently(
    connection,
) -> None:
    """The flag survives to the model rather than arriving as a null."""
    _seed_fixtures(connection)
    _seed_player(connection)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = predictor.scoring_frame().sort("gw")

    assert frame["has_no_form"].to_list() == [1.0, 0.0]


# --- Evaluation covers what is scored ---------------------------------


def test_cameos_are_tested_but_not_fitted(connection) -> None:
    """A leg below the training floor is scored live, so it is tested.

    Splitting folds from the training frame left such legs out of every
    test fold, so the metrics said nothing about rows the model predicts.
    """
    _seed_fixtures(connection)
    _seed_player(connection, minutes=MINUTES_FLOOR - 1, goals=(1, 1))
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    frame = predictor.evaluation_frame()

    assert frame.height == 2
    assert not frame[FIT_COLUMN].any()


def test_legs_with_no_target_are_not_tested(connection) -> None:
    """A leg with no goal count has nothing to be scored against."""
    _seed_fixtures(connection)
    _seed_player(connection)
    connection.execute("UPDATE player_match SET goals_scored = NULL")
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)

    assert predictor.evaluation_frame().is_empty()


def test_cross_validation_fits_only_on_fittable_rows(connection) -> None:
    """A fold tests every row but fits only on the marked ones."""
    _seed_fixtures(connection)
    _seed_player(connection, goals=(1, 0))
    # A goal in a cameo: tested, but below the floor the head learns from.
    connection.execute(
        f"UPDATE player_match SET minutes = {MINUTES_FLOOR - 1} WHERE gw = 1"
    )
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)
    frame = predictor.evaluation_frame()
    fold = Fold(train=frame, test=frame, test_key=FoldTestKey(SEASON))

    [result], _ = predictor.cross_validate([fold])

    assert result.predictions["gw"].sort().to_list() == [1, 2]
    # Fitted on the gw2 row alone, whose target is zero; the cameo goal
    # would pull the prediction up had it been fitted on.
    assert result.predictions["predicted_points"].to_list() == [0.0, 0.0]


def test_metrics_are_reported_for_no_form_rows_separately(
    connection,
) -> None:
    """A change in debutant performance must stay visible on its own."""
    _seed_fixtures(connection)
    _seed_player(connection)
    predictor = _predictor(GoalsRatePredictor, GOALS_SPEC, connection)
    frame = predictor.evaluation_frame()
    fold = Fold(train=frame, test=frame, test_key=FoldTestKey(SEASON))

    results, _ = predictor.cross_validate([fold])
    sliced = predictor.slice_metrics(results)

    assert sliced["no_form_rows"] == 1.0
    assert sliced["with_form_rows"] == 1.0
    assert "no_form_brier" in sliced
    assert "with_form_brier" in sliced


# --- The estimator -----------------------------------------------------


def test_fits_a_poisson_xgboost_with_no_imputer(connection) -> None:
    """Goals are a count with minutes as exposure, and nulls mean something.

    A squared-error forest put real scorers at exactly zero; an imputer
    would turn "no evidence yet" into the population median.
    """
    pipe = _predictor(
        GoalsRatePredictor, GOALS_SPEC, connection
    ).make_pipeline()

    assert [name for name, _ in pipe.steps] == ["model"]
    assert isinstance(pipe.named_steps["model"], XGBRegressor)
    assert pipe.named_steps["model"].objective == "count:poisson"


def test_pipeline_predicts_positive_rates_through_nulls(connection) -> None:
    """Fits on null features, predicts above zero, and records its inputs.

    The recorded names are what the registry's drift check compares a
    production model against, so they must survive the missing imputer.
    """
    pipe = _predictor(
        GoalsRatePredictor, GOALS_SPEC, connection
    ).make_pipeline()
    rows = 40
    x = pl.DataFrame(
        {
            name: [None if i % 3 == 0 else float(i % 5) for i in range(rows)]
            for name in GoalsRatePredictor.FEATURES
        }
    ).to_pandas()
    y = [float(i % 4 == 0) for i in range(rows)]

    pipe.fit(x, y, model__sample_weight=[90.0] * rows)

    assert (pipe.predict(x) > 0).all()
    assert list(pipe.named_steps["model"].feature_names_in_) == list(
        GoalsRatePredictor.FEATURES
    )


def test_reads_shrunk_xg_box_touches_and_elo() -> None:
    """The features the improvement notebook found worth their place."""
    for column in (
        "xg_per90_shrunk_rolling_5",
        "xg_per90_shrunk_rolling_10",
        "xg_per90_shrunk_season_to_date",
        "touches_opposition_box_per90_rolling_10",
        "team_elo",
        "opponent_elo",
        "elo_diff",
    ):
        assert column in GoalsRatePredictor.FEATURES
