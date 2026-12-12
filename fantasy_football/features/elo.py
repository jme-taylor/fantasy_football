"""Team ELO ratings scraped from clubelo.com's daily ranking pages.

ClubElo's API (``api.clubelo.com``) has been down since late August 2026,
and every wrapper library calls it, so ratings come from the website's date
pages instead: ``https://clubelo.com/{YYYY-MM-DD}`` lists every club's rating
on that date. See GitHub issue #66.

Only ClubElo's own values are used. FCI's ``matches.csv`` also carries team
Elo, but it is a lagged snapshot on a different scale and stops at 2026-27
GW2, so it is deliberately not mixed in.
"""

import logging
import re
import time
from datetime import date, timedelta

import duckdb
import polars as pl
import requests
from bs4 import BeautifulSoup

from fantasy_football.constants import CLUBELO_PAGES_START, CLUBELO_TO_FPL
from fantasy_football.storage import engine
from fantasy_football.storage.tables import CLUB_ELO_RATING, TEAM_FIXTURE

logger = logging.getLogger(__name__)

_URL = "https://clubelo.com/{day}"
# Connect, read. The API outage hung ScraperFC for 75s+ with no timeout.
_TIMEOUT = (5, 30)
# Pause between page fetches, to go easy on a site with no API right now.
_FETCH_DELAY_SECONDS = 1.0

_RAW_SCHEMA = {"club": pl.Utf8, "elo": pl.Float64, "date": pl.Date}
_OUTPUT_SCHEMA = {"team": pl.Utf8, "elo": pl.Float64, "date": pl.Date}


class ClubEloUnavailableError(RuntimeError):
    """clubelo.com could not be reached, or served the wrong page."""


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
    if heading != day.isoformat():
        raise ClubEloUnavailableError(
            f"clubelo.com served the page for {heading!r} when asked for "
            f"{day}; that date is outside the site's history"
        )
    rows = []
    for cell in soup.select("td.r"):
        club_cell = cell.parent.find("td", class_="l")
        if club_cell is None or club_cell.find("a", href="/ENG") is None:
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
) -> pl.DataFrame:
    """ClubElo ratings in force the day before every fixture.

    For every kickoff date in ``team_fixture`` this takes the clubelo.com
    page for the day before: ClubElo updates a rating after each match, so
    a rating dated the match day could already carry its result. Join with
    ``match_date > date`` (an as-of join) to pick it up.

    Past pages never change, so each is fetched once and stored in
    ``club_elo_rating``. Today's page is fetched fresh and not stored,
    since ratings can still move. Dates before ``CLUBELO_PAGES_START``
    aren't on the site, and future dates have no page yet, so both are
    skipped and come out with no rating.

    Parameters
    ----------
    connection: duckdb.DuckDBPyConnection
        An open connection, with ``team_fixture`` populated.
    today: date | None
        Override for the current date, for tests.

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
    too_early = {d for d in wanted if d < CLUBELO_PAGES_START}
    if too_early:
        logger.warning(
            "%d match dates fall before %s, the start of clubelo.com's "
            "history; they get no rating",
            len(too_early),
            CLUBELO_PAGES_START,
        )
    stored = engine.distinct(connection, CLUB_ELO_RATING.name, "date")
    missing = sorted(d for d in wanted - too_early - stored if d <= today)
    if missing:
        logger.info("Fetching %d clubelo.com date pages", len(missing))

    todays: list[pl.DataFrame] = []
    with requests.Session() as session:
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
