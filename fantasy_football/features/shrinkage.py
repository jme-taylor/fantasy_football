"""Empirical-Bayes shrinkage of a player's xG rate toward his position's.

A rolling xG per 90 built on a few cameos is mostly noise: one big
chance in twenty minutes reads as an elite striker. Shrinking it toward
the position's typical rate, by an amount that falls as the minutes
behind it grow, keeps the signal from regulars and damps the hot start.
See notebooks/261207_goals_improvement.ipynb.

The prior is a Gamma on xG per 90, one per season and position, fitted
by method of moments on every completed player-season *before* that
season -- an expanding window, so a season's prior never sees its own
matches. The posterior mean given ``xg`` over ``minutes`` is then

    90 * (alpha + xg) / (90 * beta + minutes)

which is the prior mean ``alpha / beta`` with no minutes, and tends to
the raw rate as the minutes grow. ``90 * beta`` is the minutes at which
the evidence and the prior weigh the same.

The prior is fitted on FPL's ``expected_goals`` rather than FCI's,
because FPL's goes back to 2022-23 and FCI's only to 2024-25. One
season of forwards is 30-40 player-seasons, too few to pin the
between-player variance, and that variance is what sets how hard the
shrinkage pulls. The two agree to within 0.5% where they overlap.
"""

from typing import TYPE_CHECKING

from fantasy_football.constants import FPL_XG_START, XG_PRIOR_MIN_MINUTES

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

_VIEW_NAME = "xg_prior"

_XG_PRIOR_SQL = f"""
WITH legs AS (
    SELECT
        f.season,
        f.element,
        pw.position,
        f.expected_goals AS xg,
        f.minutes::DOUBLE AS minutes
    FROM player_match_fpl AS f
    JOIN player_week AS pw
        ON  pw.season  = f.season
        AND pw.gw      = f.gw
        AND pw.element = f.element
    WHERE f.minutes > 0
      AND f.expected_goals IS NOT NULL
      AND (f.season, f.gw) >= ('{FPL_XG_START[0]}', {FPL_XG_START[1]})
),
per_minute AS (
    SELECT
        *,
        sum(xg) OVER player_season / sum(minutes) OVER player_season
            AS xg_per_minute
    FROM legs
    WINDOW player_season AS (PARTITION BY season, element)
),
player_seasons AS (
    SELECT
        season,
        element,
        -- A player listed at two positions in one season is filed under
        -- the one he played most of it at.
        mode(position) AS position,
        90.0 * sum(xg) / sum(minutes) AS rate,
        -- Sampling variance of that rate, from his own match-to-match
        -- spread around it. Subtracted from the spread across players,
        -- it leaves the spread that is real.
        8100.0 * sum((xg - xg_per_minute * minutes) ** 2)
            / sum(minutes) ** 2 AS noise_var
    FROM per_minute
    GROUP BY season, element
    HAVING sum(minutes) >= {XG_PRIOR_MIN_MINUTES}
),
moments AS (
    SELECT
        target.season,
        history.position,
        avg(history.rate) AS mean,
        var_samp(history.rate) - avg(history.noise_var) AS true_var
    FROM (SELECT DISTINCT season FROM player_match) AS target
    JOIN player_seasons AS history ON history.season < target.season
    GROUP BY target.season, history.position
)
SELECT
    season,
    position,
    -- No prior where the noise swallows the spread: a non-positive
    -- variance has no Gamma, and the features built on it come out null.
    CASE WHEN true_var > 0 THEN mean * mean / true_var END AS alpha,
    CASE WHEN true_var > 0 THEN mean / true_var END AS beta
FROM moments
"""


def xg_prior_sql() -> str:
    """Return the SELECT behind the ``xg_prior`` view.

    Returns
    -------
    str
        One row per season with ``player_match`` legs and position with
        earlier qualifying player-seasons: ``season``, ``position``,
        ``alpha`` and ``beta``. Seasons with no history have no row.
    """
    return _XG_PRIOR_SQL


def shrunk_rate_sql(xg: str, minutes: str, alpha: str, beta: str) -> str:
    """Return the posterior-mean xG per 90 for one window.

    Parameters
    ----------
    xg : str
        SQL summing the window's xG.
    minutes : str
        SQL summing the window's xG-bearing minutes.
    alpha : str
        SQL for the prior's ``alpha``, from ``xg_prior``.
    beta : str
        SQL for the prior's ``beta``, from ``xg_prior``.

    Returns
    -------
    str
        A SQL expression, null when the window holds no xG-bearing
        minutes -- no evidence is left for the model to read as such,
        rather than filled with the prior mean -- or there is no prior.
    """
    return (
        f"CASE WHEN {minutes} > 0 THEN "
        f"90.0 * ({alpha} + {xg}) / (90.0 * {beta} + {minutes}) END"
    )


def register_xg_prior(connection: "DuckDBPyConnection") -> None:
    """Create the ``xg_prior`` view.

    Parameters
    ----------
    connection : duckdb.DuckDBPyConnection
        An open connection carrying ``player_match_fpl``,
        ``player_week`` and ``player_match``.
    """
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW {_VIEW_NAME} AS {xg_prior_sql()}"
    )
