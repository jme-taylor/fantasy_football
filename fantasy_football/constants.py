from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_FOLDER = PROJECT_ROOT.joinpath("data")
RAW_DATA_FOLDER = DATA_FOLDER.joinpath("raw")
TRANSFORMED_DATA_FOLDER = DATA_FOLDER.joinpath("transformed")
MODELS_FOLDER = PROJECT_ROOT.joinpath("models")
MLFLOW_DB_PATH = MODELS_FOLDER.joinpath("mlflow.db")
# Single-file duckdb database; source of truth for player-week data.
# Lives under the gitignored data/ folder.
DATABASE_PATH = DATA_FOLDER.joinpath("fantasy_football.duckdb")

FPL_ID = "7515957"

# What every manager starts the season with, in tenths of a million.
# Their opening squad and bank total exactly this, which is what makes a
# reconstructed set of purchase prices checkable.
BUDGET = 1000
CURRENT_SEASON = "2026-27"

# Data ingestion stop date
VASTAAV_LAST_SEASON = "2024-2025"
FPL_CORE_INSIGHTS_FIRST_SEASON = "2025-2026"
# Earliest season with Randdalf/fplcache bootstrap snapshots (Aug 2022),
# the source of point-in-time chance_of_playing_this_round.
FPLCACHE_FIRST_SEASON = "2022-23"

# Earliest season with player-week data, and therefore the earliest season
# worth resolving player identity for.
EARLIEST_IDENTITY_SEASON = "2016-17"

# Seasons that are complete but absent from cleaned_merged_seasons.csv, so
# they have to be bridged in from Vaastav's per-season merged_gw.csv. Without
# an entry here a completed season has no loader at all: the aggregate stops
# at 2023-24 and the FCI loader only serves CURRENT_SEASON. A rebuild would
# then silently drop the season, which flips every 2026-27 club to
# "promoted" and reroutes prev_season_* features two seasons back.
VASTAAV_BRIDGE_SEASONS: list[str] = ["2024-25", "2025-26"]

# Prediction model tunables
ROLLING_WINDOW: int = 5
# The longer window a few stats are also rolled over, where five
# appearances is too few to settle a rate (box touches, shrunk xG).
LONG_ROLLING_WINDOW: int = 10

# FPL's per-match expected_goals starts at this gameweek of 2022-23. The
# weeks before it, and every earlier season, are filed as 0 rather than
# null, so they must be dropped rather than read as "no chances".
FPL_XG_START: tuple[str, int] = ("2022-23", 16)
# A player-season needs this many minutes to inform the xG prior. Fewer,
# and its rate is mostly noise, which the method-of-moments fit would
# read as between-player spread.
XG_PRIOR_MIN_MINUTES: int = 900

# The count a player must reach in a match to be paid defensive-
# contribution points. Defenders need 10 CBIT; midfielders and forwards
# need 12, and their count includes recoveries as well.
DEFCON_THRESHOLD_BY_POSITION: dict[str, int] = {
    "DEF": 10,
    "MID": 12,
    "FWD": 12,
}

# A player counts as "fit" for positional-availability features when their
# chance_of_playing_this_round is at or above this percentage. FPL reports
# chance on a 0/25/50/75/100 scale, so 75 means "likely to play".
FIT_THRESHOLD: int = 75

# Earliest date clubelo.com serves a ratings page for. The site keeps a
# rolling ~2-year window; older dates silently serve today's page. Match
# dates before this get no ELO rating (see features/elo.py, issue #66).
CLUBELO_PAGES_START: date = date(2024, 12, 31)

# 2024-25 match dates before CLUBELO_PAGES_START are backfilled from FCI's
# per-match Elo instead. FCI holds ClubElo's live ratings as they were at
# the time; the date pages show ClubElo's since-revised history, which
# squeezes the gaps between clubs. Over Jan-May 2025 the revised rating is
# a near-constant 0.84x the live one (0.82-0.86 across 55 days), plus an
# intercept fitted on January 2025, the overlap nearest the gap. Clubs
# still sit ~20 points either side of this line, so treat backfilled
# ratings as approximate. Every club_elo_rating row dated before
# CLUBELO_PAGES_START is a backfill.
FCI_ELO_BACKFILL_SEASON: str = "2024-2025"
FCI_ELO_BACKFILL_SLOPE: float = 0.84
FCI_ELO_BACKFILL_INTERCEPT: float = 333.0

# MLflow experiment for the minutes-played classifier (single experiment;
# the model is one classifier across all positions, not per-position).
MINUTES_EXPERIMENT: str = "minutes_played_classification"

# MLflow Model Registry name and alias for the minutes classifier. Every
# training run registers a new version under MINUTES_REGISTERED_MODEL; the
# backfill loads whichever version carries the MINUTES_PRODUCTION_ALIAS alias.
# Promotion (moving the alias onto a version) is manual via the MLflow UI.
MINUTES_REGISTERED_MODEL: str = "minutes_played_classifier"
MINUTES_PRODUCTION_ALIAS: str = "production"

# Number of top players per position used for precision@k, sized to the
# number of squad slots FPL gives each position.
PRECISION_K_BY_POSITION: dict[str, int] = {
    "GK": 2,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}

# MLflow tracking store (sqlite file under the gitignored models/ folder).
MLFLOW_TRACKING_URI: str = f"sqlite:///{MLFLOW_DB_PATH}"

# Mapping from the club name on clubelo.com's ranking pages to every FPL
# club name that club has carried. It is one-to-many because FPL renames
# clubs between seasons: team_fixture says "Ipswich" in 2024-25 and
# "Ipswich Town" in 2026-27, and an as-of ELO join matches on the club name
# the season actually uses. Emitting a row per alias lets both names resolve
# to the same ELO series.
# Update this when the team set changes (promotions/relegations).
CLUBELO_TO_FPL: dict[str, list[str]] = {
    "Arsenal": ["Arsenal"],
    "Aston Villa": ["Aston Villa"],
    "Bournemouth": ["Bournemouth"],
    "Brentford": ["Brentford"],
    "Brighton": ["Brighton"],
    "Burnley": ["Burnley"],
    "Chelsea": ["Chelsea"],
    "Coventry": ["Coventry City"],
    "Crystal Palace": ["Crystal Palace"],
    "Everton": ["Everton"],
    "Fulham": ["Fulham"],
    "Hull": ["Hull City"],
    "Ipswich": ["Ipswich", "Ipswich Town"],
    "Leeds": ["Leeds"],
    "Leicester": ["Leicester"],
    "Liverpool": ["Liverpool"],
    "Luton": ["Luton"],
    "Man City": ["Man City"],
    "Man United": ["Man Utd"],
    "Newcastle": ["Newcastle"],
    "Norwich": ["Norwich"],
    "Forest": ["Nott'm Forest"],
    "Sheffield United": ["Sheffield Utd"],
    "Southampton": ["Southampton"],
    "Sunderland": ["Sunderland"],
    "Tottenham": ["Spurs"],
    "Watford": ["Watford"],
    "West Brom": ["West Brom"],
    "West Ham": ["West Ham"],
    "Wolves": ["Wolves"],
}

# Mapping from the club slug embedded in an FCI ``match_id`` to the club's
# canonical FPL name. FCI slugs are full legal club names
# ("manchester-united") where FPL uses short ones ("Man Utd"), so the two
# cannot be reconciled by string normalisation alone. It is many-to-one
# because FCI respells slugs between seasons: Brighton is
# "brighton-&-hove-albion" in 2024-25 and "brighton-hove-albion" in 2025-26,
# and both must resolve to the same club.
# This is what lets per-match FCI stats join to a specific player_match leg
# rather than being summed to gameweek grain -- see storage/lookups.py.
# A club FPL has since renamed keeps its first name here; the later ones
# go in FPL_TEAM_ALIASES.
# Update this when the team set changes (promotions/relegations).
FCI_SLUG_TO_FPL: dict[str, str] = {
    "afc-bournemouth": "Bournemouth",
    "arsenal": "Arsenal",
    "aston-villa": "Aston Villa",
    "brentford": "Brentford",
    "brighton-&-hove-albion": "Brighton",
    "brighton-hove-albion": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry-city": "Coventry City",
    "crystal-palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull-city": "Hull City",
    "ipswich-town": "Ipswich",
    "leeds-united": "Leeds",
    "leicester-city": "Leicester",
    "liverpool": "Liverpool",
    "manchester-city": "Man City",
    "manchester-united": "Man Utd",
    "newcastle-united": "Newcastle",
    "nottingham-forest": "Nott'm Forest",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "tottenham-hotspur": "Spurs",
    "west-ham-united": "West Ham",
    "wolverhampton-wanderers": "Wolves",
}

# Later FPL names for a club, keyed by its canonical name in
# FCI_SLUG_TO_FPL. team_fixture says "Ipswich" in 2024-25 and "Ipswich
# Town" in 2026-27; storage/lookups.py resolves each slug to whichever
# name the season actually uses, while the canonical name keeps the
# club's rolling form in one partition across the rename.
FPL_TEAM_ALIASES: dict[str, list[str]] = {
    "Ipswich": ["Ipswich Town"],
}

# First season with player <> team mapping
PLAYER_TEAM_MAPPING_FIRST_SEASON = "2020-21"
