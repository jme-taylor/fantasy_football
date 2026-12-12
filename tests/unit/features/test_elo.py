from datetime import date, datetime

import duckdb
import polars as pl
import pytest
import requests

from fantasy_football.constants import CLUBELO_TO_FPL
from fantasy_football.features import elo
from fantasy_football.features.elo import (
    ClubEloUnavailableError,
    build_team_elo,
    fetch_date_page,
    parse_date_page,
)
from fantasy_football.storage.tables import CLUB_ELO_RATING, TEAM_FIXTURE


def _row(country: str, club: str, rating: int | str) -> str:
    return (
        f'<tr><td class="l"><a href="/{country}"><img alt="{country}"></a> '
        f'<a href="/{club.replace(" ", "")}"><span class="NonAst">XXX</span>'
        f'<span class="Ast">{club}</span></a></td>'
        f'<td class="r">{rating}</td></tr>'
    )


def _page(day: date, clubs: dict[str, int | str]) -> str:
    """Build a cut-down clubelo.com date page with the markup we parse."""
    rows = "".join(_row("ENG", club, rating) for club, rating in clubs.items())
    return (
        f"<html><body><div class='blatt'><h1>{day.isoformat()}</h1>"
        f"<table>{rows}{_row('ESP', 'Barcelona', 1990)}"
        '<tr><td class="l"><i> Level 2 (24 teams)</i></td>'
        "<td><i>1584</i></td></tr></table></div></body></html>"
    )


class _FakeSession:
    """Serves canned pages per date, recording each request."""

    def __init__(self, pages: dict[date, str], fail_on: date | None = None):
        self.pages = pages
        self.fail_on = fail_on
        self.requested: list[date] = []
        self.timeouts: list[object] = []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def get(self, url: str, timeout: object = None) -> requests.Response:
        day = date.fromisoformat(url.rsplit("/", 1)[1])
        self.requested.append(day)
        self.timeouts.append(timeout)
        if day == self.fail_on:
            raise requests.ConnectTimeout("timed out")
        response = requests.Response()
        response.status_code = 200
        response._content = self.pages[day].encode()
        return response


@pytest.fixture(autouse=True)
def _no_fetch_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop the pause between page fetches."""
    monkeypatch.setattr(elo, "_FETCH_DELAY_SECONDS", 0)


def _fixtures(db: duckdb.DuckDBPyConnection, *kickoffs: date) -> None:
    """Store one team_fixture row per kickoff date, at 15:00."""
    TEAM_FIXTURE.append(
        db,
        pl.DataFrame(
            {
                "season": "2025-26",
                "gw": list(range(1, len(kickoffs) + 1)),
                "team": "Arsenal",
                "is_home": True,
                "opposition": "Spurs",
                "kickoff_time": [
                    datetime(d.year, d.month, d.day, 15) for d in kickoffs
                ],
            }
        ),
    )


def _use_session(
    monkeypatch: pytest.MonkeyPatch, session: _FakeSession
) -> None:
    monkeypatch.setattr(elo.requests, "Session", lambda: session)


def test_parse_date_page_reads_english_clubs_only() -> None:
    """Verify only ENG rows are read, with their ratings as floats."""
    day = date(2025, 5, 24)
    page = _page(day, {"Arsenal": 1984, "Ipswich": "1667p"})

    result = parse_date_page(page, day)

    assert result.to_dicts() == [
        {"club": "Arsenal", "elo": 1984.0, "date": day},
        {"club": "Ipswich", "elo": 1667.0, "date": day},
    ]


def test_parse_date_page_rejects_a_page_for_another_date() -> None:
    """Verify an out-of-window date, which serves today's page, raises."""
    page = _page(date(2026, 12, 11), {"Arsenal": 2039})

    with pytest.raises(ClubEloUnavailableError, match="outside"):
        parse_date_page(page, date(2024, 12, 1))


def test_parse_date_page_raises_when_no_clubs_found() -> None:
    """Verify a markup change surfaces as an error, not an empty frame."""
    day = date(2025, 5, 24)
    page = f"<html><h1>{day.isoformat()}</h1></html>"

    with pytest.raises(ClubEloUnavailableError, match="markup"):
        parse_date_page(page, day)


def test_fetch_date_page_sets_a_timeout_and_wraps_errors() -> None:
    """Verify requests carry a timeout and failures raise a clear error."""
    day = date(2025, 5, 24)
    session = _FakeSession({}, fail_on=day)

    with pytest.raises(ClubEloUnavailableError, match="Could not fetch"):
        fetch_date_page(day, session)  # type: ignore[arg-type]

    assert session.timeouts == [elo._TIMEOUT]


def test_build_team_elo_takes_the_day_before_and_maps_aliases(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify each kickoff reads the previous day's page, per FPL alias."""
    eve = date(2025, 5, 24)
    _fixtures(db, date(2025, 5, 25))
    session = _FakeSession(
        {eve: _page(eve, {"Ipswich": 1667, "Tottenham": 1836, "Hull": 1550})}
    )
    _use_session(monkeypatch, session)

    result = build_team_elo(db, today=date(2026, 1, 1))

    assert session.requested == [eve]
    assert result.to_dicts() == [
        {"team": "Hull City", "elo": 1550.0, "date": eve},
        {"team": "Ipswich", "elo": 1667.0, "date": eve},
        {"team": "Ipswich Town", "elo": 1667.0, "date": eve},
        {"team": "Spurs", "elo": 1836.0, "date": eve},
    ]


def test_build_team_elo_stores_every_english_club(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unmapped English clubs are stored, though not returned."""
    eve = date(2025, 5, 24)
    _fixtures(db, date(2025, 5, 25))
    page = _page(eve, {"Arsenal": 1984, "Middlesbrough": 1604})
    _use_session(monkeypatch, _FakeSession({eve: page}))

    result = build_team_elo(db, today=date(2026, 1, 1))

    assert result["team"].to_list() == ["Arsenal"]
    assert CLUB_ELO_RATING.load(db)["club"].to_list() == [
        "Arsenal",
        "Middlesbrough",
    ]


def test_build_team_elo_reuses_stored_pages(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a past page is fetched once, then read from the table."""
    eve = date(2025, 5, 24)
    _fixtures(db, date(2025, 5, 25))
    _use_session(
        monkeypatch, _FakeSession({eve: _page(eve, {"Arsenal": 1984})})
    )
    build_team_elo(db, today=date(2026, 1, 1))

    second = _FakeSession({})
    _use_session(monkeypatch, second)
    result = build_team_elo(db, today=date(2026, 1, 1))

    assert second.requested == []
    assert result["elo"].to_list() == [1984.0]


def test_build_team_elo_does_not_store_todays_page(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify today's ratings are returned but refetched on the next call."""
    today = date(2026, 12, 11)
    _fixtures(db, date(2026, 12, 12))
    session = _FakeSession({today: _page(today, {"Arsenal": 2039})})
    _use_session(monkeypatch, session)

    first = build_team_elo(db, today=today)
    build_team_elo(db, today=today)

    assert first["elo"].to_list() == [2039.0]
    assert session.requested == [today, today]
    assert CLUB_ELO_RATING.load(db).is_empty()


def test_build_team_elo_skips_dates_outside_the_site_history(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pre-window and future pages aren't requested."""
    _fixtures(db, date(2024, 8, 17), date(2027, 1, 1))
    session = _FakeSession({})
    _use_session(monkeypatch, session)

    result = build_team_elo(db, today=date(2026, 12, 11))

    assert session.requested == []
    assert result.is_empty()


def test_build_team_elo_keeps_progress_before_raising(
    db: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a failed fetch raises but keeps the pages already stored."""
    ok, bad = date(2025, 5, 1), date(2025, 5, 2)
    _fixtures(db, date(2025, 5, 2), date(2025, 5, 3))
    session = _FakeSession({ok: _page(ok, {"Arsenal": 1990})}, fail_on=bad)
    _use_session(monkeypatch, session)

    with pytest.raises(ClubEloUnavailableError):
        build_team_elo(db, today=date(2026, 1, 1))

    assert CLUB_ELO_RATING.load(db)["date"].to_list() == [ok]


def test_fpl_aliases_are_unique_across_clubs() -> None:
    """Verify no FPL club name maps to more than one ClubElo club.

    The alias join is on the FPL name, so a duplicate alias would fan a
    fixture out onto two different ELO series.
    """
    aliases = [name for names in CLUBELO_TO_FPL.values() for name in names]
    assert len(aliases) == len(set(aliases))
