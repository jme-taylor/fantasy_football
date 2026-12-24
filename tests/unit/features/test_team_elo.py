"""Tests for each side's ClubElo rating going into a fixture."""

from datetime import date, datetime

import duckdb
import polars as pl

from fantasy_football.features.team_elo import register_team_elo
from fantasy_football.storage.tables import CLUB_ELO_RATING, TEAM_FIXTURE

SEASON = "2025-26"


def _fixtures(
    db: duckdb.DuckDBPyConnection, rows: list[tuple[int, str, str, datetime]]
) -> None:
    """Store ``(gw, team, opposition, kickoff)`` fixtures, home side only."""
    TEAM_FIXTURE.append(
        db,
        pl.DataFrame(
            {
                "season": [SEASON] * len(rows),
                "gw": [gw for gw, *_ in rows],
                "team": [team for _, team, _, _ in rows],
                "is_home": [True] * len(rows),
                "opposition": [opposition for _, _, opposition, _ in rows],
                "kickoff_time": [kickoff for *_, kickoff in rows],
            }
        ),
    )


def _ratings(
    db: duckdb.DuckDBPyConnection, rows: list[tuple[date, str, float]]
) -> None:
    """Store ``(date, ClubElo club, elo)`` ratings."""
    CLUB_ELO_RATING.append(
        db,
        pl.DataFrame(
            {
                "date": [day for day, _, _ in rows],
                "club": [club for _, club, _ in rows],
                "elo": [elo for *_, elo in rows],
            }
        ),
    )


def _elo(db: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    register_team_elo(db)
    return db.sql("SELECT * FROM team_match_elo ORDER BY gw, team").pl()


def test_each_side_takes_the_page_before_kickoff(db) -> None:
    """A page dated the match day may already carry its result."""
    _fixtures(db, [(1, "Arsenal", "Spurs", datetime(2025, 8, 16, 15))])
    _ratings(
        db,
        [
            (date(2025, 8, 15), "Arsenal", 2000.0),
            (date(2025, 8, 15), "Tottenham", 1800.0),
            (date(2025, 8, 16), "Arsenal", 2100.0),
            (date(2025, 8, 16), "Tottenham", 1700.0),
        ],
    )

    row = _elo(db).row(0, named=True)

    assert row["team_elo"] == 2000.0
    assert row["opponent_elo"] == 1800.0
    assert row["elo_diff"] == 200.0


def test_an_unplayed_fixture_takes_the_newest_page(db) -> None:
    """Forward fixtures read the latest stored rating, however far off."""
    _fixtures(db, [(30, "Arsenal", "Spurs", datetime(2026, 4, 4, 15))])
    _ratings(
        db,
        [
            (date(2025, 12, 1), "Arsenal", 1990.0),
            (date(2025, 12, 20), "Arsenal", 2010.0),
            (date(2025, 12, 20), "Tottenham", 1820.0),
        ],
    )

    row = _elo(db).row(0, named=True)

    assert row["team_elo"] == 2010.0
    assert row["opponent_elo"] == 1820.0


def test_a_double_gameweek_does_not_fan_out(db) -> None:
    """Two fixtures in one gameweek are two rows, each with its own date."""
    _fixtures(
        db,
        [
            (2, "Arsenal", "Spurs", datetime(2025, 8, 20, 19)),
            (2, "Arsenal", "Chelsea", datetime(2025, 8, 23, 15)),
        ],
    )
    _ratings(
        db,
        [
            (date(2025, 8, 19), "Arsenal", 2000.0),
            (date(2025, 8, 22), "Arsenal", 2015.0),
            (date(2025, 8, 19), "Tottenham", 1800.0),
            (date(2025, 8, 22), "Chelsea", 1900.0),
        ],
    )

    frame = _elo(db)

    assert frame.height == 2
    by_opposition = dict(
        zip(frame["opposition"], frame["team_elo"], strict=True)
    )
    assert by_opposition == {"Spurs": 2000.0, "Chelsea": 2015.0}


def test_no_stored_rating_is_null(db) -> None:
    """Before any page is stored, the ratings are missing, not zero."""
    _fixtures(db, [(1, "Arsenal", "Spurs", datetime(2025, 8, 16, 15))])

    row = _elo(db).row(0, named=True)

    assert row["team_elo"] is None
    assert row["elo_diff"] is None


def test_clubelo_names_map_to_fpl_names(db) -> None:
    """ClubElo's "Tottenham" is FPL's "Spurs"."""
    _fixtures(db, [(1, "Spurs", "Arsenal", datetime(2025, 8, 16, 15))])
    _ratings(db, [(date(2025, 8, 15), "Tottenham", 1800.0)])

    assert _elo(db)["team_elo"].to_list() == [1800.0]
