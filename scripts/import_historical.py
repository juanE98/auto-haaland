"""
Historical Data Import Script

Downloads per-gameweek CSVs from the vaastav/Fantasy-Premier-League GitHub
repository and engineers training features matching the feature processor output.

Usage:
    python scripts/import_historical.py --seasons 2021-22,2022-23,2023-24 \
        --output-dir data/historical/
    python scripts/import_historical.py --seasons 2023-24 --output-dir data/historical/ \
        --upload-s3 --bucket fpl-ml-data-prod
"""

import argparse
import io
import logging
import os
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

# Add project root and lambdas/common to path for imports
# lambdas/common is needed because feature_config uses 'from common...' for Lambda compat
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "lambdas"))

from lambdas.common.feature_categories.fixture_features import (  # noqa: E402
    FIXTURE_FEATURES,
)
from lambdas.common.feature_categories.interaction_features import (  # noqa: E402
    INTERACTION_FEATURES,
)
from lambdas.common.feature_categories.opponent_features import (  # noqa: E402
    OPPONENT_FEATURES,
)
from lambdas.common.feature_categories.position_features import (  # noqa: E402
    POSITION_FEATURES,
)
from lambdas.common.feature_categories.team_features import TEAM_FEATURES  # noqa: E402
from lambdas.common.feature_config import (  # noqa: E402
    BOOTSTRAP_FEATURES,
    FEATURE_COLS,
    compute_derived_features,
    compute_prior_features,
    compute_prior_fwd_ict_per_90,
    compute_prior_team_context,
    compute_rolling_features,
    get_prior_team_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Immutable vaastav/Fantasy-Premier-League source revision for reproducible imports
GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
    "9779cdbc0c07f6c900c2d0c181ddf6bb9c800f88/data"
)

# Mapping from position string to numeric element_type
POSITION_MAP = {"GK": 1, "DEF": 2, "MID": 3, "FWD": 4}

MATCH_STATS = {
    "total_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "bps",
    "ict_index",
    "threat",
    "creativity",
    "influence",
    "bonus",
    "yellow_cards",
    "saves",
    "expected_goals",
    "expected_assists",
    "starts",
    "red_cards",
    "own_goals",
    "penalties_saved",
    "penalties_missed",
    "defensive_contribution",
    "clearances_blocks_interceptions",
    "tackles",
    "recoveries",
}


def aggregate_gameweek_rows(gw_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse double-gameweek fixture rows into one player-week row."""
    if gw_df.empty:
        return gw_df.copy()

    player_key = "element" if "element" in gw_df.columns else "name"
    if not gw_df.duplicated(player_key).any():
        result = gw_df.copy()
        if "fixture_count" not in result.columns:
            result["fixture_count"] = 1
        if "opponent_team" in result.columns and "opponent_team_ids" not in result:
            result["opponent_team_ids"] = result["opponent_team"].map(
                lambda opponent: [int(opponent)] if pd.notna(opponent) else []
            )
        return result

    aggregations = {
        column: ("sum" if column in MATCH_STATS else "last")
        for column in gw_df.columns
        if column != player_key
    }
    grouped = gw_df.groupby(player_key, as_index=False, sort=False).agg(aggregations)
    fixture_counts = gw_df.groupby(player_key).size()
    grouped["fixture_count"] = grouped[player_key].map(fixture_counts)
    if "opponent_team" in gw_df.columns:
        opponent_team_ids = gw_df.groupby(player_key)["opponent_team"].agg(
            lambda opponents: [
                int(opponent) for opponent in opponents if pd.notna(opponent)
            ]
        )
        grouped["opponent_team_ids"] = grouped[player_key].map(opponent_team_ids)
    return grouped


def convert_season_format(vaastav_season: str) -> str:
    """
    Convert vaastav season format to internal format.

    Args:
        vaastav_season: Season string like "2023-24"

    Returns:
        Internal format like "2023_24"
    """
    return vaastav_season.replace("-", "_")


def fetch_csv(url: str, timeout: float = 30.0) -> pd.DataFrame | None:
    """
    Fetch a CSV file from a URL.

    Args:
        url: URL to fetch
        timeout: Request timeout in seconds

    Returns:
        DataFrame or None if the URL returns 404
    """
    try:
        response = httpx.get(url, timeout=timeout, follow_redirects=True)
        if response.status_code == 404:
            logger.debug(f"404 for {url}")
            return None
        response.raise_for_status()
        return pd.read_csv(io.StringIO(response.text), encoding="utf-8")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return None
        logger.warning(f"HTTP error fetching {url}: {e}")
        return None
    except Exception as e:
        logger.warning(f"Error fetching {url}: {e}")
        return None


def fetch_gameweek_csv(season: str, gameweek: int) -> pd.DataFrame | None:
    """
    Fetch a gameweek CSV from the vaastav repo.

    Args:
        season: Vaastav season format (e.g. "2023-24")
        gameweek: Gameweek number

    Returns:
        DataFrame with gameweek data or None if not found
    """
    url = f"{GITHUB_RAW_BASE}/{season}/gws/gw{gameweek}.csv"
    return fetch_csv(url)


def fetch_teams_csv(season: str) -> pd.DataFrame | None:
    """
    Fetch teams.csv from the vaastav repo.

    Args:
        season: Vaastav season format (e.g. "2023-24")

    Returns:
        DataFrame with team data or None if not found
    """
    url = f"{GITHUB_RAW_BASE}/{season}/teams.csv"
    return fetch_csv(url)


def fetch_players_raw_csv(season: str) -> pd.DataFrame | None:
    """Fetch the end-of-season player table used for stable player codes."""
    return fetch_csv(f"{GITHUB_RAW_BASE}/{season}/players_raw.csv")


def previous_season(season: str) -> str:
    """Return the Vaastav season immediately preceding ``season``."""
    start_year = int(season.split("-", 1)[0]) - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def build_prior_feature_map(
    current_players: pd.DataFrame,
    previous_players: pd.DataFrame,
) -> dict[int, dict[str, float]]:
    """Map current player IDs to previous-season features using stable codes."""
    summaries = build_prior_summary_map(current_players, previous_players)
    return {
        player_id: compute_prior_features(summary["history_past"])
        for player_id, summary in summaries.items()
    }


def build_prior_summary_map(
    current_players: pd.DataFrame,
    previous_players: pd.DataFrame,
) -> dict[int, dict[str, list[dict]]]:
    """Map prior records to current player IDs using stable player codes."""
    previous_by_code = {
        int(row["code"]): row.to_dict()
        for _, row in previous_players.iterrows()
        if pd.notna(row.get("code"))
    }
    summaries = {}
    for _, row in current_players.iterrows():
        player_id = int(row["id"])
        code = int(row["code"]) if pd.notna(row.get("code")) else None
        prior = previous_by_code.get(code)
        summaries[player_id] = {"history_past": [prior] if prior else []}
    return summaries


def build_team_strength_map(teams_df: pd.DataFrame) -> dict[int, int]:
    """
    Build a mapping from team ID to strength rating.

    The vaastav teams.csv has a 'strength' column (1-5 scale).

    Args:
        teams_df: DataFrame from teams.csv

    Returns:
        Dict mapping team ID to strength (1-5)
    """
    strength_map = {}
    for _, row in teams_df.iterrows():
        team_id = int(row.get("id", row.get("team_id", 0)))
        strength = int(row.get("strength", 3))
        strength_map[team_id] = strength
    return strength_map


def build_team_attack_defence_map(
    teams_df: pd.DataFrame,
) -> dict[int, dict[str, int]]:
    """
    Build a mapping from team ID to attack/defence strength ratings.

    The vaastav teams.csv has strength_attack_home, strength_attack_away,
    strength_defence_home, strength_defence_away columns (~1000-1400 scale).

    Args:
        teams_df: DataFrame from teams.csv

    Returns:
        Dict mapping team ID to {"attack_home", "attack_away",
        "defence_home", "defence_away"}
    """
    ad_map: dict[int, dict[str, int]] = {}
    for _, row in teams_df.iterrows():
        team_id = int(row.get("id", row.get("team_id", 0)))
        ad_map[team_id] = {
            "attack_home": int(row.get("strength_attack_home", 1200)),
            "attack_away": int(row.get("strength_attack_away", 1200)),
            "defence_home": int(row.get("strength_defence_home", 1200)),
            "defence_away": int(row.get("strength_defence_away", 1200)),
        }
    return ad_map


def build_team_name_map(teams_df: pd.DataFrame) -> dict[str, int]:
    """
    Build a mapping from team name/short_name to team ID.

    The vaastav gameweek CSVs use team names (e.g. "Man Utd") rather than
    numeric IDs, so this mapping is needed to convert them.

    Args:
        teams_df: DataFrame from teams.csv

    Returns:
        Dict mapping team name to team ID
    """
    name_map = {}
    for _, row in teams_df.iterrows():
        team_id = int(row["id"])
        name_map[row["name"]] = team_id
        name_map[row["short_name"]] = team_id
    return name_map


def get_gameweek_player_team_ids(
    gw_df: pd.DataFrame,
    team_name_to_id: dict[str, int] | None = None,
) -> dict[int, int]:
    """Return the player-to-team roster recorded in a gameweek CSV."""
    teams_by_player: dict[int, set[int]] = {}
    unresolved_players = set()
    for _, row in gw_df.iterrows():
        if pd.isna(row.get("element")):
            continue
        player_id = int(row["element"])
        team_raw = row.get("team", row.get("team_id"))
        try:
            team_id = (
                (team_name_to_id or {}).get(team_raw)
                if isinstance(team_raw, str)
                else int(team_raw)
            )
        except (TypeError, ValueError):
            team_id = None
        if not team_id:
            unresolved_players.add(player_id)
            continue
        teams_by_player.setdefault(player_id, set()).add(team_id)

    player_team_ids = {}
    for player_id in teams_by_player.keys() | unresolved_players:
        team_ids = teams_by_player.get(player_id, set())
        if player_id in unresolved_players:
            logger.warning(
                "Could not reconstruct team for player %s from gameweek CSV",
                player_id,
            )
        elif len(team_ids) != 1:
            logger.warning("Conflicting gameweek teams for player %s", player_id)
        else:
            player_team_ids[player_id] = team_ids.pop()
    return player_team_ids


def engineer_historical_features(
    gw_df: pd.DataFrame,
    gameweek: int,
    player_history: dict[int, list[dict]],
    team_strength_map: dict[int, int],
    team_name_to_id: dict[str, int] | None = None,
    team_attack_defence_map: dict[int, dict[str, int]] | None = None,
    prior_features_by_player_id: dict[int, dict[str, float]] | None = None,
    prior_team_context: dict[int, dict[str, float]] | None = None,
    player_team_ids: dict[int, int] | None = None,
) -> pd.DataFrame:
    """
    Engineer training features from a single gameweek's data.

    Uses rolling history from prior gameweeks to calculate features,
    then uses the current gameweek's total_points as the target.

    Args:
        gw_df: DataFrame for the current gameweek
        gameweek: Current gameweek number
        player_history: Dict mapping player name to list of prior GW dicts
        team_strength_map: Dict mapping team ID to strength (1-5)
        team_name_to_id: Optional mapping from team name to numeric ID
        team_attack_defence_map: Optional mapping from team ID to
            attack/defence strengths

    Returns:
        DataFrame with engineered features and actual_points target
    """
    features = []
    gw_df = aggregate_gameweek_rows(gw_df)
    if player_team_ids is None:
        player_team_ids = get_gameweek_player_team_ids(gw_df, team_name_to_id)

    for _, row in gw_df.iterrows():
        player_name = str(row.get("name", ""))
        # Use 'element' as player_id if available, otherwise hash the name
        player_id = int(row["element"]) if "element" in row else hash(player_name)

        # Get prior history for this player
        history = player_history.get(player_id, [])

        # Calculate rolling features from prior gameweeks only
        if history:
            rolling = compute_rolling_features(history)
            form_score = rolling.get("points_last_5", 0.0)
        else:
            rolling = {name: 0.0 for name in FEATURE_COLS if "_last_" in name}
            form_score = 0.0

        # Opponent strength from team strength map
        opponent_team = int(row.get("opponent_team", 0))
        opponent_strength = int(
            row.get("difficulty") or team_strength_map.get(opponent_team, 3)
        )

        # Home/away
        was_home = row.get("was_home", False)
        if isinstance(was_home, str):
            home_away = 1 if was_home.lower() in ("true", "1", "yes") else 0
        else:
            home_away = 1 if was_home else 0

        # Opponent attack/defence strength (home/away aware)
        if team_attack_defence_map and opponent_team:
            ad = team_attack_defence_map.get(opponent_team, {})
            if home_away == 1:
                # Player is home, so opponent is away
                opp_attack_strength = ad.get("attack_away", 1200)
                opp_defence_strength = ad.get("defence_away", 1200)
            else:
                # Player is away, so opponent is home
                opp_attack_strength = ad.get("attack_home", 1200)
                opp_defence_strength = ad.get("defence_home", 1200)
        else:
            opp_attack_strength = 1200
            opp_defence_strength = 1200

        # Selected by percent (crowd signal from vaastav CSV)
        selected_by_percent = float(row.get("selected", 0) or 0)

        # Chance of playing: not available historically, default 100
        chance_of_playing = 100

        # Actual points (target)
        actual_points = int(row.get("total_points", 0))

        # Team ID (vaastav GW CSVs use team name strings, not numeric IDs)
        team_id = player_team_ids.get(player_id)
        if team_id is None:
            continue

        # Position (vaastav GW CSVs use strings like "DEF", "FWD", etc.)
        pos_raw = row.get("element_type", row.get("position", 0))
        if isinstance(pos_raw, str):
            position = POSITION_MAP.get(pos_raw, 0)
        else:
            position = int(pos_raw)

        # Static features
        static = {
            "form_score": round(form_score, 2),
            "opponent_strength": opponent_strength,
            "home_away": home_away,
            "chance_of_playing": chance_of_playing,
            "position": position,
            "opponent_attack_strength": opp_attack_strength,
            "opponent_defence_strength": opp_defence_strength,
            "selected_by_percent": selected_by_percent,
            "now_cost": int(row.get("value", 0) or 0),
        }

        # Derived features
        derived = compute_derived_features(history, rolling, static)
        early_season = {
            "history_game_count": float(min(len(history), 10)),
            **compute_prior_features([]),
            **(prior_features_by_player_id or {}).get(player_id, {}),
        }
        early_season["prior_fwd_ict_per_90"] = compute_prior_fwd_ict_per_90(
            early_season["prior_ict_per_90"], position
        )
        opponent_team_ids = row.get("opponent_team_ids", [])
        if not isinstance(opponent_team_ids, list):
            opponent_team_ids = []
        if not opponent_team_ids and opponent_team:
            opponent_team_ids = [opponent_team]
        prior_team_features = get_prior_team_features(
            prior_team_context or {}, team_id, opponent_team_ids
        )

        # Bootstrap features (default values for historical data)
        # These aren't available from vaastav CSV data, so use sensible defaults
        bootstrap = {feat: 0.0 for feat in BOOTSTRAP_FEATURES}
        # A few can be approximated from available data:
        bootstrap["status_available"] = 1.0  # Assume available if they played

        # Team and opponent features (default values for historical data)
        # Full computation requires live API data not available historically
        team_feats = {feat: 0.0 for feat in TEAM_FEATURES}
        opponent_feats = {feat: 0.0 for feat in OPPONENT_FEATURES}

        # Fixture, position, and interaction features (default values)
        fixture_feats = {feat: 0.0 for feat in FIXTURE_FEATURES}
        fixture_feats["fdr_current"] = 3.0  # Default medium difficulty
        fixture_feats["fdr_next_3_avg"] = 3.0
        fixture_feats["fdr_next_5_avg"] = 3.0
        fixture_count = int(row.get("fixture_count", 1) or 1)
        fixture_feats["dgw_fixture_count"] = float(fixture_count)
        fixture_feats["is_double_gameweek"] = 1.0 if fixture_count > 1 else 0.0
        fixture_feats["days_since_last_game"] = 7.0
        fixture_feats["kickoff_hour"] = 15.0  # Default 3pm
        fixture_feats["is_weekend_game"] = 1.0

        position_feats = {feat: 0.0 for feat in POSITION_FEATURES}
        interaction_feats = {feat: 0.0 for feat in INTERACTION_FEATURES}

        # Build feature row
        feature_row = {
            "player_id": player_id,
            "player_name": player_name,
            "team_id": team_id,
            "gameweek": gameweek,
        }
        feature_row.update(rolling)
        feature_row.update(static)
        feature_row.update(bootstrap)
        feature_row.update(team_feats)
        feature_row.update(opponent_feats)
        feature_row.update(fixture_feats)
        feature_row.update(position_feats)
        feature_row.update(interaction_feats)
        feature_row.update(derived)
        feature_row.update(early_season)
        feature_row.update(prior_team_features)
        feature_row["actual_points"] = actual_points

        features.append(feature_row)

    metadata = [
        "player_id",
        "player_name",
        "team_id",
        "gameweek",
        "chance_of_playing",
    ]
    return pd.DataFrame(features).reindex(
        columns=metadata + FEATURE_COLS + ["actual_points"]
    )


def process_season(
    season: str,
    output_dir: str,
    min_gameweek: int = 1,
    max_gameweek: int = 38,
) -> list[str]:
    """
    Process a full season of historical data.

    Downloads GW CSVs and teams.csv, engineers features from GW `min_gameweek`
    onwards (earlier GWs used only for building rolling history).

    Args:
        season: Vaastav season format (e.g. "2023-24")
        output_dir: Directory to write Parquet files
        min_gameweek: First gameweek to generate training rows for
        max_gameweek: Last gameweek to process

    Returns:
        List of output file paths
    """
    internal_season = convert_season_format(season)
    season_dir = Path(output_dir) / f"season_{internal_season}"
    season_dir.mkdir(parents=True, exist_ok=True)

    # Fetch teams data
    logger.info(f"Fetching teams data for {season}...")
    teams_df = fetch_teams_csv(season)
    if teams_df is None:
        logger.error(f"Could not fetch teams.csv for {season}")
        return []

    team_strength_map = build_team_strength_map(teams_df)
    team_name_to_id = build_team_name_map(teams_df)
    team_attack_defence_map = build_team_attack_defence_map(teams_df)
    logger.info(f"Built team strength map with {len(team_strength_map)} teams")

    current_players = fetch_players_raw_csv(season)
    prior_players = fetch_players_raw_csv(previous_season(season))
    prior_summary_map = (
        build_prior_summary_map(current_players, prior_players)
        if current_players is not None and prior_players is not None
        else {}
    )
    prior_feature_map = {
        player_id: compute_prior_features(summary["history_past"])
        for player_id, summary in prior_summary_map.items()
    }
    # Fetch all gameweek CSVs
    logger.info(f"Fetching gameweek CSVs for {season}...")
    gw_data: dict[int, pd.DataFrame] = {}

    for gw in range(1, max_gameweek + 1):
        df = fetch_gameweek_csv(season, gw)
        if df is not None:
            gw_data[gw] = df
            logger.info(f"  GW{gw}: {len(df)} rows")
        else:
            logger.info(f"  GW{gw}: not found (skipping)")
        # Brief pause to avoid rate limiting
        time.sleep(0.2)

    if not gw_data:
        logger.error(f"No gameweek data found for {season}")
        return []

    logger.info(f"Downloaded {len(gw_data)} gameweeks for {season}")

    # Build rolling history and generate features
    # player_history: maps player_id -> list of dicts with total_points, minutes
    player_history: dict[int, list[dict]] = {}
    output_files = []

    for gw in sorted(gw_data.keys()):
        player_team_ids = get_gameweek_player_team_ids(gw_data[gw], team_name_to_id)
        gw_df = aggregate_gameweek_rows(gw_data[gw])
        prior_team_context = compute_prior_team_context(
            player_team_ids, prior_summary_map
        )

        if gw >= min_gameweek:
            # Engineer features using accumulated history
            features_df = engineer_historical_features(
                gw_df,
                gw,
                player_history,
                team_strength_map,
                team_name_to_id,
                team_attack_defence_map,
                prior_feature_map,
                prior_team_context,
                player_team_ids,
            )

            if len(features_df) > 0:
                output_path = season_dir / f"gw{gw}_features_training.parquet"
                features_df.to_parquet(output_path, engine="pyarrow", index=False)
                output_files.append(str(output_path))
                logger.info(
                    f"  Saved GW{gw} features: {len(features_df)} rows "
                    f"-> {output_path}"
                )

        # Update player history with this gameweek's data (for future GWs)
        for _, row in gw_df.iterrows():
            player_id = (
                int(row["element"]) if "element" in row else hash(str(row.get("name")))
            )
            if player_id not in player_history:
                player_history[player_id] = []

            player_history[player_id].append(
                {
                    "total_points": int(row.get("total_points", 0)),
                    "minutes": int(row.get("minutes", 0)),
                    "goals_scored": int(row.get("goals_scored", 0)),
                    "assists": int(row.get("assists", 0)),
                    "clean_sheets": int(row.get("clean_sheets", 0)),
                    "bps": int(row.get("bps", 0)),
                    "ict_index": float(row.get("ict_index", 0) or 0),
                    "threat": float(row.get("threat", 0) or 0),
                    "creativity": float(row.get("creativity", 0) or 0),
                    "influence": float(row.get("influence", 0) or 0),
                    "bonus": int(row.get("bonus", 0) or 0),
                    "yellow_cards": int(row.get("yellow_cards", 0) or 0),
                    "saves": int(row.get("saves", 0) or 0),
                    "transfers_in": int(row.get("transfers_in", 0) or 0),
                    "transfers_out": int(row.get("transfers_out", 0) or 0),
                    "selected": int(row.get("selected", 0) or 0),
                    "round": gw,
                    # New Phase 1 fields (xG/xA may be missing in older data)
                    "expected_goals": float(row.get("expected_goals", 0) or 0),
                    "expected_assists": float(row.get("expected_assists", 0) or 0),
                    "starts": int(row.get("starts", 0) or 0),
                    "red_cards": int(row.get("red_cards", 0) or 0),
                    "own_goals": int(row.get("own_goals", 0) or 0),
                    "penalties_saved": int(row.get("penalties_saved", 0) or 0),
                    "penalties_missed": int(row.get("penalties_missed", 0) or 0),
                    "defensive_contribution": float(
                        row.get("defensive_contribution", 0) or 0
                    ),
                    "clearances_blocks_interceptions": float(
                        row.get("clearances_blocks_interceptions", 0) or 0
                    ),
                    "tackles": float(row.get("tackles", 0) or 0),
                    "recoveries": float(row.get("recoveries", 0) or 0),
                }
            )

    logger.info(
        f"Season {season} complete: {len(output_files)} feature files generated"
    )
    return output_files


def upload_to_s3(
    output_dir: str,
    bucket: str,
    s3_prefix: str = "processed",
) -> int:
    """
    Upload local Parquet files to S3.

    Args:
        output_dir: Local directory containing Parquet files
        bucket: S3 bucket name
        s3_prefix: Prefix for S3 keys

    Returns:
        Number of files uploaded
    """
    import boto3

    s3_client = boto3.client(
        "s3",
        region_name=os.getenv("AWS_DEFAULT_REGION", "ap-southeast-2"),
        endpoint_url=os.getenv("AWS_ENDPOINT_URL"),
    )

    output_path = Path(output_dir)
    parquet_files = list(output_path.rglob("*.parquet"))

    uploaded = 0
    for file_path in parquet_files:
        # Build S3 key: processed/season_2023_24/gw5_features_training.parquet
        relative = file_path.relative_to(output_path)
        s3_key = f"{s3_prefix}/{relative}"

        logger.info(f"Uploading {file_path} -> s3://{bucket}/{s3_key}")
        s3_client.upload_file(str(file_path), bucket, s3_key)
        uploaded += 1

    logger.info(f"Uploaded {uploaded} files to s3://{bucket}/{s3_prefix}/")
    return uploaded


def main():
    """Main entry point for historical data import."""
    parser = argparse.ArgumentParser(
        description="Import historical FPL data from vaastav/Fantasy-Premier-League"
    )
    parser.add_argument(
        "--seasons",
        type=str,
        required=True,
        help="Comma-separated seasons (e.g. 2021-22,2022-23,2023-24)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/historical/",
        help="Output directory for Parquet files (default: data/historical/)",
    )
    parser.add_argument(
        "--min-gameweek",
        type=int,
        default=1,
        help="First gameweek to generate training rows for (default: 1)",
    )
    parser.add_argument(
        "--max-gameweek",
        type=int,
        default=38,
        help="Last gameweek to process (default: 38)",
    )
    parser.add_argument(
        "--upload-s3",
        action="store_true",
        help="Upload output files to S3",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default="fpl-ml-data-prod",
        help="S3 bucket name (default: fpl-ml-data-prod)",
    )

    args = parser.parse_args()

    seasons = [s.strip() for s in args.seasons.split(",")]
    all_files = []

    for season in seasons:
        logger.info(f"Processing season {season}...")
        files = process_season(
            season=season,
            output_dir=args.output_dir,
            min_gameweek=args.min_gameweek,
            max_gameweek=args.max_gameweek,
        )
        all_files.extend(files)

    logger.info(f"Total: {len(all_files)} feature files generated")

    if args.upload_s3:
        upload_to_s3(args.output_dir, args.bucket)

    return all_files


if __name__ == "__main__":
    main()
