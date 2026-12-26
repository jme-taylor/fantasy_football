"""Tests for the expanding-window xG prior."""

from typing import Any

import duckdb
import polars as pl
import pytest

from fantasy_football.constants import FPL_XG_START
from fantasy_football.features.shrinkage import (
    register_xg_prior,
    shrunk_rate_sql,
)
from fantasy_football.storage.tables import (
    PLAYER_MATCH,
    PLAYER_MATCH_FPL,
    PLAYER_WEEK,
)

# Ten full matches: exactly the minutes a player-season needs to count.
GAMEWEEKS = range(16, 26)


def _append(table, connection, data: dict) -> None:
    """Append a partial row set, filling unstated columns with nulls."""
    table.append(connection, table.conform(pl.DataFrame(data)))


def _seed_season(
    connection: duckdb.DuckDBPyConnection,
    season: str,
    rates: list[float],
    gameweeks: range = GAMEWEEKS,
    position: str = "DEF",
    first_element: int = 1,
) -> None:
    """Seed one full-match player per rate, scoring it at a steady rate.

    A steady rate means no match-to-match spread, so each player-season's
    noise variance is zero and the prior's variance is the plain
    variance of ``rates``.
    """
    for offset, rate in enumerate(rates):
        element = first_element + offset
        count = len(gameweeks)
        _append(
            PLAYER_MATCH_FPL,
            connection,
            {
                "season": [season] * count,
                "gw": list(gameweeks),
                "element": [element] * count,
                "fixture": list(gameweeks),
                "minutes": [90] * count,
                "expected_goals": [rate] * count,
            },
        )
        _append(
            PLAYER_WEEK,
            connection,
            {
                "season": [season] * count,
                "gw": list(gameweeks),
                "element": [element] * count,
                "position": [position] * count,
            },
        )


def _target(connection: duckdb.DuckDBPyConnection, season: str) -> None:
    """Give a season a ``player_match`` leg, so it gets a prior."""
    _append(
        PLAYER_MATCH,
        connection,
        {"season": [season], "gw": [1], "element": [999], "opponent": [1]},
    )


def _prior(
    connection: duckdb.DuckDBPyConnection, season: str, position: str = "DEF"
) -> tuple[Any, ...]:
    register_xg_prior(connection)
    row = connection.execute(
        "SELECT alpha, beta FROM xg_prior WHERE season = ? AND position = ?",
        [season, position],
    ).fetchone()
    assert row is not None, f"no {position} prior for {season}"
    return row


def test_prior_is_the_method_of_moments_gamma(db) -> None:
    """Mean 0.2 and variance 0.01 give alpha 4 and beta 20."""
    _seed_season(db, "2023-24", [0.1, 0.2, 0.3])
    _target(db, "2024-25")

    alpha, beta = _prior(db, "2024-25")

    assert alpha == pytest.approx(4.0)
    assert beta == pytest.approx(20.0)


def test_prior_never_sees_its_own_or_later_seasons(db) -> None:
    """A season's prior is fitted only on the seasons before it."""
    _seed_season(db, "2023-24", [0.1, 0.2, 0.3])
    _seed_season(db, "2024-25", [5.0, 9.0, 1.0], first_element=10)
    _seed_season(db, "2025-26", [7.0, 3.0, 2.0], first_element=20)
    _target(db, "2024-25")

    assert _prior(db, "2024-25") == pytest.approx((4.0, 20.0))


def test_fpl_weeks_before_xg_began_are_dropped(db) -> None:
    """FPL filed xG as 0 before it began, which is not "no chances"."""
    season, first_gw = FPL_XG_START
    _seed_season(db, season, [0.1, 0.2, 0.3])
    # A fourth player whose whole season predates FPL's xG.
    _seed_season(
        db, season, [0.0], gameweeks=range(1, first_gw), first_element=4
    )
    _target(db, "2023-24")

    assert _prior(db, "2023-24") == pytest.approx((4.0, 20.0))


def test_short_player_seasons_do_not_inform_the_prior(db) -> None:
    """Under the minutes threshold, a rate is mostly noise."""
    _seed_season(db, "2023-24", [0.1, 0.2, 0.3])
    _seed_season(
        db, "2023-24", [3.0], gameweeks=range(16, 20), first_element=4
    )
    _target(db, "2024-25")

    assert _prior(db, "2024-25") == pytest.approx((4.0, 20.0))


def test_no_prior_without_between_player_spread(db) -> None:
    """Identical rates leave no variance, so no Gamma, so null."""
    _seed_season(db, "2023-24", [0.2, 0.2, 0.2])
    _target(db, "2024-25")

    assert _prior(db, "2024-25") == (None, None)


def test_shrunk_rate_is_the_posterior_mean() -> None:
    """Prior mean with no minutes; pulled to the raw rate as they grow."""
    connection = duckdb.connect(":memory:")

    def rate(xg: float, minutes: float) -> Any:
        expression = shrunk_rate_sql(str(xg), str(minutes), "4.0", "20.0")
        row = connection.execute(f"SELECT {expression}").fetchone()
        assert row is not None
        return row[0]

    # One big chance in a 20-minute cameo barely moves a 0.2 prior.
    assert rate(0.8, 20.0) == pytest.approx(90 * 4.8 / (1800 + 20))
    # A season of evidence at 0.5 per 90 dominates the prior.
    assert rate(15.0, 2700.0) == pytest.approx(90 * 19 / 4500)
    # No minutes is no evidence: null, not the prior mean.
    assert rate(0.0, 0.0) is None
