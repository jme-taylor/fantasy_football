"""Each side's ClubElo rating going into a fixture.

Reads the ratings ``features/elo.py:build_team_elo`` has stored, and
never the network: the view has to be buildable offline and identical on
every read, like the other feature views. Run ``build_team_elo`` first to
bring the store up to date.

Each side takes its newest rating dated strictly before the kickoff
date. ClubElo updates a rating after each match, so a page dated the
match day could already carry its result. ``team_fixture`` lists unplayed
fixtures too, so the same view serves training and forward scoring: an
unplayed fixture takes the newest stored page. That makes it a fixture
attribute rather than form, so there is no inclusive variant.
"""

from typing import TYPE_CHECKING

from fantasy_football.features.elo import to_fpl_teams
from fantasy_football.storage.tables import CLUB_ELO_RATING

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

_VIEW_NAME = "team_match_elo"
_RATINGS_VIEW = "team_elo_rating"

#: The columns the view adds, keyed on ``(season, gw, team, opposition)``.
ELO_COLUMNS: tuple[str, ...] = ("team_elo", "opponent_elo", "elo_diff")

_TEAM_MATCH_ELO_SQL = f"""
SELECT
    f.season,
    f.gw,
    f.team,
    f.opposition,
    own.elo AS team_elo,
    opp.elo AS opponent_elo,
    own.elo - opp.elo AS elo_diff
FROM team_fixture AS f
ASOF LEFT JOIN {_RATINGS_VIEW} AS own
    ON  own.team = f.team
    AND f.kickoff_time::DATE > own.date
ASOF LEFT JOIN {_RATINGS_VIEW} AS opp
    ON  opp.team = f.opposition
    AND f.kickoff_time::DATE > opp.date
"""


def register_team_elo(connection: "DuckDBPyConnection") -> None:
    """Create the ``team_match_elo`` view.

    Parameters
    ----------
    connection : duckdb.DuckDBPyConnection
        An open connection carrying ``team_fixture`` and
        ``club_elo_rating``.
    """
    ratings = to_fpl_teams(
        CLUB_ELO_RATING.load(connection).select("club", "elo", "date")
    )
    connection.register(_RATINGS_VIEW, ratings)
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW {_VIEW_NAME} AS {_TEAM_MATCH_ELO_SQL}"
    )
