"""Team ELO ratings scraped from clubelo.com's daily ranking pages.

ClubElo's API (``api.clubelo.com``) has been down since late August 2026,
and every wrapper library calls it, so ratings come from the website's date
pages instead: ``https://clubelo.com/{YYYY-MM-DD}`` lists every club's rating
on that date. See GitHub issue #66.

The site only keeps pages back to ``CLUBELO_PAGES_START``. The 2024-25
match dates before that are backfilled from FCI's ``matches.csv``, which
records ClubElo's live pre-match ratings, converted to the date pages'
revised scale at a constant rate (see ``FCI_ELO_BACKFILL_SLOPE``). FCI is
used for nothing else: it is on a different scale, and stops at 2026-27 GW2.
"""

import io
import logging
import re
import time
from datetime import date, timedelta

import duckdb
import polars as pl
import requests
from bs4 import BeautifulSoup

from fantasy_football.constants import (
    CLUBELO_PAGES_START,
    CLUBELO_TO_FPL,
    FCI_ELO_BACKFILL_INTERCEPT,
    FCI_ELO_BACKFILL_SEASON,
    FCI_ELO_BACKFILL_SLOPE,
)
from fantasy_football.storage import engine
from fantasy_football.storage.tables import CLUB_ELO_RATING, TEAM_FIXTURE

logger = logging.getLogger(__name__)

_URL = "https://clubelo.com/{day}"
_FCI_URL = (
    "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/"
    f"data/{FCI_ELO_BACKFILL_SEASON}/{{path}}"
)
_FCI_GAMEWEEKS = range(1, 39)
# The first day the backfill can cover: FCI starts at 2024-25.
_FCI_BACKFILL_START = date(2024, 7, 1)
# Connect, read. The API outage hung ScraperFC for 75s+ with no timeout.
_TIMEOUT = (5, 30)
# Pause between page fetches, to go easy on a site with no API right now.
_FETCH_DELAY_SECONDS = 1.0

_RAW_SCHEMA = {"club": pl.Utf8, "elo": pl.Float64, "date": pl.Date}
_OUTPUT_SCHEMA = {"team": pl.Utf8, "elo": pl.Float64, "date": pl.Date}


class ClubEloUnavailableError(RuntimeError):
    """clubelo.com or FCI could not be reached, or served the wrong page."""


def parse_date_page(html: str, day: date) -> pl.DataFrame:
    """Read every English club's rating off a clubelo.com date page.

    The page lists clubs in per-country tables, one ``<tr>`` per club with
    the country flag linking to ``/ENG`` and the rating in ``<td class="r">``.

    Parameters
    ----------
    html: str
        The page body.
    day: date
        The date the page was requested for.

    Returns
    -------
    pl.DataFrame
        ``club`` (ClubElo's display name), ``elo`` and ``date``.

    Raises
    ------
    ClubEloUnavailableError
        If the page is for a different date. ClubElo keeps about two years
        of pages, and an older date silently serves today's page.
    """
    soup = BeautifulSoup(html, "html.parser")
    heading = soup.h1.get_text(strip=True) if soup.h1 else None
    if not heading and soup.h1 and soup.h1.a:
        # Today's date redirects to the home page, whose heading is an
        # empty link to the date, e.g. <a href="/2026-12-12/"></a>.
        heading = str(soup.h1.a.get("href", "")).strip("/")
    if heading != day.isoformat():
        raise ClubEloUnavailableError(
            f"clubelo.com served the page for {heading!r} when asked for "
            f"{day}; that date is outside the site's history"
        )
    rows = []
    for row in soup.select("tr"):
        club_cell = row.select_one(":scope > td.l")
        cell = row.select_one(":scope > td.r")
        if (
            club_cell is None
            or cell is None
            or club_cell.select_one('a[href="/ENG"]') is None
        ):
            continue
        name = club_cell.select_one("span.Ast")
        # Provisional ratings (lower-league clubs) carry a suffix: "1186p".
        rating = re.match(r"\d+(?:\.\d+)?", cell.get_text(strip=True))
        if name is None or rating is None:
            continue
        rows.append(
            {
                "club": name.get_text(strip=True),
                "elo": float(rating.group()),
                "date": day,
            }
        )
    if not rows:
        raise ClubEloUnavailableError(
            f"No English clubs found on the clubelo.com page for {day}; "
            "the page markup may have changed"
        )
    return pl.DataFrame(rows, schema=_RAW_SCHEMA)


def fetch_date_page(day: date, session: requests.Session) -> pl.DataFrame:
    """Download and parse the clubelo.com page for ``day``.

    Raises
    ------
    ClubEloUnavailableError
        If the request fails or times out, or the page is for another date.
    """
    url = _URL.format(day=day.isoformat())
    try:
        response = session.get(url, timeout=_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ClubEloUnavailableError(f"Could not fetch {url}: {exc}") from exc
    return parse_date_page(response.text, day)


def parse_fci_matches(
    matches: pl.DataFrame, teams: pl.DataFrame
) -> pl.DataFrame:
    """Convert FCI's per-match Elo to backfill rows on the date pages' scale.

    Each side of a match becomes one row, dated the day before kickoff like
    a date page, at ``FCI_ELO_BACKFILL_SLOPE * elo +
    FCI_ELO_BACKFILL_INTERCEPT``.

    Parameters
    ----------
    matches: pl.DataFrame
        FCI ``matches.csv`` rows: ``kickoff_time``, ``home_team``,
        ``away_team`` (FPL team codes) and ``home_team_elo``,
        ``away_team_elo``.
    teams: pl.DataFrame
        FCI ``teams.csv``: ``code`` and ``name`` (the FPL name).

    Returns
    -------
    pl.DataFrame
        ``club`` (ClubElo's name), ``elo`` and ``date``, for matches before
        ``CLUBELO_PAGES_START`` that carry a rating.

    Raises
    ------
    ValueError
        If a team has no ClubElo name in ``CLUBELO_TO_FPL``.
    """
    to_club = {
        fpl: club for club, names in CLUBELO_TO_FPL.items() for fpl in names
    }
    names = dict(zip(teams["code"], teams["name"], strict=True))
    sides = pl.concat(
        matches.select(
            date=pl.col("kickoff_time")
            .cast(pl.Utf8)
            .str.slice(0, 10)
            .str.to_date()
            - pl.duration(days=1),
            code=pl.col(f"{side}_team").cast(pl.Int64),
            live=pl.col(f"{side}_team_elo").cast(pl.Float64, strict=False),
        )
        for side in ("home", "away")
    ).filter(
        pl.col("date") < CLUBELO_PAGES_START, pl.col("live").is_not_null()
    )
    team_names = sides["code"].replace_strict(names, return_dtype=pl.Utf8)
    unmapped = sorted(set(team_names) - set(to_club))
    if unmapped:
        raise ValueError(f"No ClubElo name in CLUBELO_TO_FPL for {unmapped}")
    return (
        sides.with_columns(
            club=team_names.replace_strict(to_club),
            elo=FCI_ELO_BACKFILL_SLOPE * pl.col("live")
            + FCI_ELO_BACKFILL_INTERCEPT,
        )
        .select(*_RAW_SCHEMA)
        .sort("date", "club")
    )


def fetch_fci_backfill(session: requests.Session) -> pl.DataFrame:
    """Download FCI's 2024-25 matches and convert them with ``parse_fci_matches``.

    Raises
    ------
    ClubEloUnavailableError
        If a file can't be fetched.
    """

    def read(path: str) -> pl.DataFrame:
        url = _FCI_URL.format(path=path)
        try:
            response = session.get(url, timeout=_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ClubEloUnavailableError(
                f"Could not fetch {url}: {exc}"
            ) from exc
        return pl.read_csv(io.BytesIO(response.content), infer_schema=False)

    teams = read("teams/teams.csv").select(
        pl.col("code").cast(pl.Int64), "name"
    )
    matches = pl.concat(
        read(f"matches/GW{gw}/matches.csv").select(
            "kickoff_time",
            "home_team",
            "away_team",
            "home_team_elo",
            "away_team_elo",
        )
        for gw in _FCI_GAMEWEEKS
    )
    return parse_fci_matches(matches, teams)


def to_fpl_teams(raw: pl.DataFrame) -> pl.DataFrame:
    """Map ClubElo club names to FPL team names.

    Emits one row per FPL alias in ``CLUBELO_TO_FPL``, so a club renamed
    between seasons resolves under either name. Clubs not in the mapping
    (most of the Football League) are dropped.
    """
    aliases = pl.DataFrame(
        {
            "club": list(CLUBELO_TO_FPL),
            "team": list(CLUBELO_TO_FPL.values()),
        },
        schema={"club": pl.Utf8, "team": pl.List(pl.Utf8)},
    ).explode("team")
    return (
        raw.join(aliases, on="club", how="inner")
        .select(*_OUTPUT_SCHEMA)
        .sort("date", "team")
    )


def build_team_elo(
    connection: duckdb.DuckDBPyConnection,
    *,
    today: date | None = None,
    latest: bool = False,
) -> pl.DataFrame:
    """ClubElo ratings in force the day before every fixture.

    For every kickoff date in ``team_fixture`` this takes the clubelo.com
    page for the day before: ClubElo updates a rating after each match, so
    a rating dated the match day could already carry its result. Join with
    ``match_date > date`` (an as-of join) to pick it up.

    Past pages never change, so each is fetched once and stored in
    ``club_elo_rating``. Today's page is fetched fresh and not stored,
    since ratings can still move. Future dates have no page yet, so they
    come out with no rating.

    Dates before ``CLUBELO_PAGES_START`` aren't on the site. For 2024-25
    they're backfilled once from FCI (``fetch_fci_backfill``), one row per
    club on the day before each of its matches, and stored alongside the
    pages. Earlier seasons get no rating.

    Parameters
    ----------
    connection: duckdb.DuckDBPyConnection
        An open connection, with ``team_fixture`` populated.
    today: date | None
        Override for the current date, for tests.
    latest: bool
        Also fetch and store yesterday's page. An unplayed fixture takes
        the newest stored rating, and without this that is the page
        before the last kickoff, which misses that gameweek's results.
        Yesterday's page is past, so storing it is as safe as any other.

    Returns
    -------
    pl.DataFrame
        ``team`` (FPL name), ``elo`` and ``date`` (the page's date).

    Raises
    ------
    ClubEloUnavailableError
        If a page can't be fetched. Pages fetched before the failure stay
        stored.
    """
    today = today or date.today()
    kickoffs = engine.distinct(
        connection, TEAM_FIXTURE.name, "kickoff_time::DATE"
    )
    wanted = {d - timedelta(days=1) for d in kickoffs if d is not None}
    if latest:
        wanted.add(today - timedelta(days=1))
    too_early = {d for d in wanted if d < CLUBELO_PAGES_START}
    unrated = {d for d in too_early if d < _FCI_BACKFILL_START}
    if unrated:
        logger.warning(
            "%d match dates fall before %s, the start of FCI's Elo; they "
            "get no rating",
            len(unrated),
            _FCI_BACKFILL_START,
        )
    stored = engine.distinct(connection, CLUB_ELO_RATING.name, "date")
    needs_backfill = bool(too_early - unrated) and not any(
        d < CLUBELO_PAGES_START for d in stored
    )
    missing = sorted(d for d in wanted - too_early - stored if d <= today)
    if missing:
        logger.info("Fetching %d clubelo.com date pages", len(missing))

    todays: list[pl.DataFrame] = []
    with requests.Session() as session:
        if needs_backfill:
            logger.info("Backfilling 2024-25 ratings from FCI")
            CLUB_ELO_RATING.append(connection, fetch_fci_backfill(session))
        for i, day in enumerate(missing):
            if i:
                time.sleep(_FETCH_DELAY_SECONDS)
            page = fetch_date_page(day, session)
            if day < today:
                # One page at a time, so a failed run keeps its progress.
                CLUB_ELO_RATING.append(connection, page)
            else:
                todays.append(page)

    raw = pl.concat(
        [CLUB_ELO_RATING.load(connection).select(*_RAW_SCHEMA), *todays]
    )
    return to_fpl_teams(raw.filter(pl.col("date").is_in(list(wanted))))
