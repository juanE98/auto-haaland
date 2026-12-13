"""
Unit tests for feature_processor Lambda handler.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import pytest

from lambdas.common.feature_config import (
    FEATURE_COLS,
    calculate_minutes_pct,
    calculate_rolling_average,
)
from lambdas.feature_processor.handler import (
    engineer_features,
    get_opponent_info,
    get_team_fixtures,
    get_team_strength,
    get_upcoming_fixtures,
    handler,
    load_player_histories_from_s3,
    save_features_to_s3,
)


def test_zip_lambda_requirements_do_not_include_pyarrow():
    requirements = (
        Path(__file__).parents[2] / "lambdas" / "requirements.txt"
    ).read_text()
    assert "pyarrow==" not in requirements


def test_save_features_as_json():
    s3_client = MagicMock()
    source = pd.DataFrame({"player_id": [1], "form_score": [2.5]})

    key = save_features_to_s3(
        s3_client, source, "test-bucket", 1, "2026_27", "prediction"
    )

    assert key == "processed/season_2026_27/gw1_features_prediction.json"
    body = s3_client.put_object.call_args.kwargs["Body"]
    assert json.loads(body) == [{"player_id": 1, "form_score": 2.5}]
    assert s3_client.put_object.call_args.kwargs["ContentType"] == "application/json"


class TestCalculateRollingAverage:
    """Tests for calculate_rolling_average function."""

    def test_rolling_average_3_games(self):
        """Test rolling average with exactly 3 games."""
        points = [5, 8, 3]
        result = calculate_rolling_average(points, window=3)
        assert result == pytest.approx(5.33, rel=0.01)

    def test_rolling_average_5_games(self):
        """Test rolling average with exactly 5 games."""
        points = [5, 8, 3, 10, 4]
        result = calculate_rolling_average(points, window=5)
        assert result == pytest.approx(6.0, rel=0.01)

    def test_rolling_average_more_than_window(self):
        """Test rolling average takes only last N games."""
        points = [2, 2, 2, 10, 10, 10]  # Last 3: [10, 10, 10]
        result = calculate_rolling_average(points, window=3)
        assert result == pytest.approx(10.0, rel=0.01)

    def test_rolling_average_insufficient_data(self):
        """Test rolling average with fewer games than window."""
        points = [5, 8]  # Only 2 games, window is 3
        result = calculate_rolling_average(points, window=3)
        # Should average available data: (5 + 8) / 2 = 6.5
        assert result == pytest.approx(6.5, rel=0.01)

    def test_rolling_average_empty_list(self):
        """Test rolling average with empty list."""
        result = calculate_rolling_average([], window=3)
        assert result == 0.0

    def test_rolling_average_single_game(self):
        """Test rolling average with single game."""
        result = calculate_rolling_average([12], window=5)
        assert result == 12.0


class TestCalculateMinutesPct:
    """Tests for calculate_minutes_pct function."""

    def test_full_minutes(self):
        """Test player who played all 90 minutes."""
        history = [{"minutes": 90}, {"minutes": 90}, {"minutes": 90}]
        result = calculate_minutes_pct(history, window=3)
        assert result == pytest.approx(1.0, rel=0.01)

    def test_partial_minutes(self):
        """Test player with partial minutes."""
        history = [{"minutes": 45}, {"minutes": 90}, {"minutes": 45}]
        # Total: 180, Max: 270 -> 180/270 = 0.667
        result = calculate_minutes_pct(history, window=3)
        assert result == pytest.approx(0.667, rel=0.01)

    def test_no_minutes(self):
        """Test player who didn't play."""
        history = [{"minutes": 0}, {"minutes": 0}]
        result = calculate_minutes_pct(history, window=5)
        assert result == 0.0

    def test_empty_history(self):
        """Test with empty history."""
        result = calculate_minutes_pct([], window=5)
        assert result == 0.0

    def test_window_larger_than_history(self):
        """Test when window is larger than available history."""
        history = [{"minutes": 90}, {"minutes": 45}]
        # Total: 135, Max: 180 -> 135/180 = 0.75
        result = calculate_minutes_pct(history, window=5)
        assert result == pytest.approx(0.75, rel=0.01)


class TestGetTeamStrength:
    """Tests for get_team_strength function."""

    def test_get_existing_team_strength(self):
        """Test getting strength for existing team."""
        teams = [
            {"id": 1, "name": "Arsenal", "strength": 4},
            {"id": 10, "name": "Liverpool", "strength": 5},
        ]
        result = get_team_strength(teams, team_id=10)
        assert result == 5

    def test_get_team_strength_not_found(self):
        """Test default strength when team not found."""
        teams = [{"id": 1, "name": "Arsenal", "strength": 4}]
        result = get_team_strength(teams, team_id=99)
        assert result == 3  # Default

    def test_get_team_strength_missing_field(self):
        """Test default when strength field missing."""
        teams = [{"id": 1, "name": "Arsenal"}]  # No strength field
        result = get_team_strength(teams, team_id=1)
        assert result == 3  # Default

    def test_get_team_strength_null_field(self):
        """Preseason API nulls should use the neutral default."""
        teams = [{"id": 1, "name": "Arsenal", "strength": None}]
        assert get_team_strength(teams, team_id=1) == 3


class TestGetOpponentInfo:
    """Tests for get_opponent_info function."""

    def test_home_game(self):
        """Test player's team playing at home."""
        fixtures = [
            {"team_h": 10, "team_a": 1}  # Liverpool (10) vs Arsenal (1) at home
        ]
        teams = [
            {
                "id": 1,
                "name": "Arsenal",
                "strength": 4,
                "strength_attack_home": 1300,
                "strength_attack_away": 1250,
                "strength_defence_home": 1280,
                "strength_defence_away": 1230,
            },
            {
                "id": 10,
                "name": "Liverpool",
                "strength": 5,
                "strength_attack_home": 1350,
                "strength_attack_away": 1300,
                "strength_defence_home": 1320,
                "strength_defence_away": 1270,
            },
        ]

        opponent_strength, is_home, opp_attack, opp_defence = get_opponent_info(
            player_team_id=10, fixtures=fixtures, teams=teams
        )

        assert opponent_strength == 4  # Arsenal's strength
        assert is_home == 1
        # Opponent (Arsenal) is away, so use away variants
        assert opp_attack == 1250
        assert opp_defence == 1230

    def test_away_game(self):
        """Test player's team playing away."""
        fixtures = [
            {"team_h": 1, "team_a": 10}  # Arsenal (1) vs Liverpool (10) at Arsenal
        ]
        teams = [
            {
                "id": 1,
                "name": "Arsenal",
                "strength": 4,
                "strength_attack_home": 1300,
                "strength_attack_away": 1250,
                "strength_defence_home": 1280,
                "strength_defence_away": 1230,
            },
            {
                "id": 10,
                "name": "Liverpool",
                "strength": 5,
                "strength_attack_home": 1350,
                "strength_attack_away": 1300,
                "strength_defence_home": 1320,
                "strength_defence_away": 1270,
            },
        ]

        opponent_strength, is_home, opp_attack, opp_defence = get_opponent_info(
            player_team_id=10, fixtures=fixtures, teams=teams
        )

        assert opponent_strength == 4  # Arsenal's strength
        assert is_home == 0
        # Opponent (Arsenal) is home, so use home variants
        assert opp_attack == 1300
        assert opp_defence == 1280

    def test_no_fixture_found(self):
        """Test when team has no fixture (blank gameweek)."""
        fixtures = [{"team_h": 1, "team_a": 2}]  # Fixture doesn't include team 10
        teams = [{"id": 1, "strength": 4}, {"id": 2, "strength": 3}]

        opponent_strength, is_home, opp_attack, opp_defence = get_opponent_info(
            player_team_id=10, fixtures=fixtures, teams=teams
        )

        assert opponent_strength == 3  # Default
        assert is_home == 0
        assert opp_attack == 1200  # Default
        assert opp_defence == 1200  # Default

    def test_null_preseason_strengths_use_defaults(self):
        fixtures = [{"team_h": 1, "team_a": 2}]
        teams = [
            {
                "id": 2,
                "strength": None,
                "strength_attack_away": None,
                "strength_defence_away": None,
            }
        ]

        result = get_opponent_info(1, fixtures, teams)

        assert result == (3, 1, 1200, 1200)

    def test_selects_fixture_for_requested_gameweek(self):
        fixtures = [
            {"event": 1, "team_h": 1, "team_a": 2},
            {"event": 2, "team_h": 1, "team_a": 3},
        ]
        teams = [
            {"id": 2, "strength": 2},
            {"id": 3, "strength": 5},
        ]

        result = get_opponent_info(1, fixtures, teams, gameweek=2)

        assert result[0] == 5

    def test_ignores_unscheduled_fixture_for_requested_gameweek(self):
        fixtures = [
            {"event": None, "team_h": 1, "team_a": 2},
            {"event": 2, "team_h": 1, "team_a": 3},
        ]
        teams = [
            {"id": 2, "strength": 2},
            {"id": 3, "strength": 5},
        ]

        result = get_opponent_info(1, fixtures, teams, gameweek=2)

        assert result[0] == 5

    def test_prefers_fixture_difficulty_over_missing_team_strength(self):
        fixtures = [
            {
                "event": 1,
                "team_h": 1,
                "team_a": 2,
                "team_h_difficulty": 4,
                "team_a_difficulty": 2,
            }
        ]
        teams = [{"id": 2, "strength": None}]

        result = get_opponent_info(1, fixtures, teams, gameweek=1)

        assert result[0] == 4


def test_get_team_fixtures_ignores_unscheduled_fixture():
    fixtures = [
        {"event": None, "team_h": 1, "team_a": 2},
        {"event": 1, "team_h": 1, "team_a": 3},
        {"event": 2, "team_h": 4, "team_a": 1},
    ]

    result = get_team_fixtures(fixtures, team_id=1, before_gw=3)

    assert [fixture["event"] for fixture in result] == [2, 1]


def test_get_upcoming_fixtures_ignores_unscheduled_fixture():
    fixtures = [
        {"event": None, "team_h": 1, "team_a": 2},
        {"event": 2, "team_h": 1, "team_a": 3},
        {"event": 3, "team_h": 4, "team_a": 1},
    ]

    result = get_upcoming_fixtures(fixtures, team_id=1, current_gw=2)

    assert [fixture["event"] for fixture in result] == [2, 3]


class TestEngineerFeatures:
    """Tests for engineer_features function."""

    @pytest.fixture
    def sample_bootstrap(self):
        """Sample bootstrap data."""
        return {
            "elements": [
                {
                    "id": 350,
                    "web_name": "Salah",
                    "team": 10,
                    "element_type": 3,
                    "form": "8.5",
                    "chance_of_playing_next_round": 100,
                    "minutes": 900,
                    "selected_by_percent": "45.3",
                    "now_cost": 130,
                },
                {
                    "id": 328,
                    "web_name": "Haaland",
                    "team": 11,
                    "element_type": 4,
                    "form": "7.2",
                    "chance_of_playing_next_round": 75,
                    "minutes": 810,
                    "selected_by_percent": "52.1",
                    "now_cost": 120,
                },
            ],
            "teams": [
                {
                    "id": 1,
                    "name": "Arsenal",
                    "strength": 4,
                    "strength_attack_home": 1300,
                    "strength_attack_away": 1250,
                    "strength_defence_home": 1280,
                    "strength_defence_away": 1230,
                },
                {
                    "id": 10,
                    "name": "Liverpool",
                    "strength": 5,
                    "strength_attack_home": 1350,
                    "strength_attack_away": 1300,
                    "strength_defence_home": 1320,
                    "strength_defence_away": 1270,
                },
                {
                    "id": 11,
                    "name": "Man City",
                    "strength": 5,
                    "strength_attack_home": 1380,
                    "strength_attack_away": 1330,
                    "strength_defence_home": 1350,
                    "strength_defence_away": 1300,
                },
            ],
        }

    @pytest.fixture
    def sample_fixtures(self):
        """Sample fixtures data."""
        return [
            {"team_h": 10, "team_a": 1},  # Liverpool vs Arsenal (home)
            {"team_h": 2, "team_a": 11},  # Someone vs Man City (away)
        ]

    @pytest.fixture
    def sample_histories(self):
        """Sample player histories."""
        return {
            350: [
                {
                    "total_points": 8,
                    "minutes": 90,
                    "round": 18,
                    "goals_scored": 1,
                    "assists": 0,
                    "clean_sheets": 0,
                    "bps": 28,
                    "ict_index": "85.3",
                    "threat": "45.0",
                    "creativity": "55.0",
                    "influence": "30.0",
                    "bonus": 2,
                    "yellow_cards": 0,
                    "saves": 0,
                    "transfers_in": 5000,
                    "transfers_out": 2000,
                },
                {
                    "total_points": 12,
                    "minutes": 90,
                    "round": 19,
                    "goals_scored": 1,
                    "assists": 1,
                    "clean_sheets": 0,
                    "bps": 35,
                    "ict_index": "92.1",
                    "threat": "60.0",
                    "creativity": "30.0",
                    "influence": "40.0",
                    "bonus": 3,
                    "yellow_cards": 0,
                    "saves": 0,
                    "transfers_in": 8000,
                    "transfers_out": 1000,
                },
                {
                    "total_points": 6,
                    "minutes": 90,
                    "round": 20,
                    "goals_scored": 0,
                    "assists": 1,
                    "clean_sheets": 1,
                    "bps": 22,
                    "ict_index": "78.5",
                    "threat": "38.0",
                    "creativity": "62.0",
                    "influence": "25.0",
                    "bonus": 1,
                    "yellow_cards": 1,
                    "saves": 0,
                    "transfers_in": 3000,
                    "transfers_out": 4000,
                },
            ]
        }

    def test_engineer_features_historical_mode(
        self, sample_bootstrap, sample_fixtures, sample_histories
    ):
        """Test feature engineering in historical mode."""
        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=[{**fixture, "event": 20} for fixture in sample_fixtures],
            player_histories=sample_histories,
            mode="historical",
            gameweek=20,
        )

        assert len(df) == 2  # 2 players

        # Check Salah's features (has history)
        salah = df[df["player_id"] == 350].iloc[0]
        assert salah["player_name"] == "Salah"
        assert salah["gameweek"] == 20
        # Current-GW points are the target and must not leak into features.
        assert salah["points_last_3"] == pytest.approx(10.0)  # (8+12)/2
        assert salah["actual_points"] == 6
        assert salah["home_away"] == 1  # Home game
        assert salah["opponent_strength"] == 4  # Arsenal
        assert "actual_points" in df.columns  # Historical mode includes target

    def test_engineer_features_prediction_mode(
        self, sample_bootstrap, sample_fixtures, sample_histories
    ):
        """Test feature engineering in prediction mode."""
        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=sample_fixtures,
            player_histories=sample_histories,
            mode="prediction",
            gameweek=20,
        )

        assert len(df) == 2
        assert "actual_points" not in df.columns  # Prediction mode excludes target

    def test_engineer_features_fallback_no_history(
        self, sample_bootstrap, sample_fixtures
    ):
        """Test fallback to bootstrap when no history available."""
        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=sample_fixtures,
            player_histories={},  # Empty histories
            mode="prediction",
            gameweek=10,
        )

        # Should use form field as fallback
        salah = df[df["player_id"] == 350].iloc[0]
        assert salah["points_last_3"] == 8.5  # Falls back to form
        assert salah["points_last_5"] == 8.5  # Falls back to form
        assert salah["form_score"] == 8.5

    def test_engineer_features_form_x_difficulty(
        self, sample_bootstrap, sample_fixtures
    ):
        """Test interaction feature calculation."""
        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=[{**fixture, "event": 10} for fixture in sample_fixtures],
            player_histories={},
            mode="prediction",
            gameweek=10,
        )

        salah = df[df["player_id"] == 350].iloc[0]
        # form_x_difficulty = form_score * opponent_strength
        # 8.5 * 4 = 34.0
        assert salah["form_x_difficulty"] == pytest.approx(34.0, rel=0.01)

    def test_engineer_features_form_matches_training_definition(
        self, sample_bootstrap, sample_fixtures, sample_histories
    ):
        """Live form uses points_last_5, as training does, not bootstrap form."""
        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=[{**fixture, "event": 21} for fixture in sample_fixtures],
            player_histories=sample_histories,
            mode="prediction",
            gameweek=21,
        )

        salah = df[df["player_id"] == 350].iloc[0]
        # Mean of 8, 12 and 6, not the bootstrap form of 8.5
        assert salah["points_last_5"] == pytest.approx(8.67)
        assert salah["form_score"] == salah["points_last_5"]
        assert salah["form_x_difficulty"] == pytest.approx(
            salah["points_last_5"] * salah["opponent_strength"], abs=0.01
        )

    def test_engineer_features_produces_all_109_features(
        self, sample_bootstrap, sample_fixtures, sample_histories
    ):
        """Test that engineer_features produces all 109 ML features.

        This is a regression test to ensure the feature processor
        computes all feature categories and doesn't regress to fewer features.
        """
        # Add fixture event data for proper opponent/fixture detection
        fixtures_with_events = [
            {"team_h": 10, "team_a": 1, "event": 20},  # Liverpool vs Arsenal
            {"team_h": 2, "team_a": 11, "event": 20},  # Someone vs Man City
        ]

        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=fixtures_with_events,
            player_histories=sample_histories,
            mode="historical",
            gameweek=20,
        )

        # Verify all model features are present
        missing_features = set(FEATURE_COLS) - set(df.columns)
        assert (
            len(missing_features) == 0
        ), f"Missing {len(missing_features)} features: {sorted(missing_features)}"

        # Verify exact model schema plus response metadata
        metadata_cols = [
            "player_id",
            "player_name",
            "team_id",
            "gameweek",
            "chance_of_playing",
        ]
        target_cols = ["actual_points"]
        feature_cols_in_df = [
            c for c in df.columns if c not in metadata_cols + target_cols
        ]
        assert (
            len(feature_cols_in_df) == 109
        ), f"Expected 109 features, got {len(feature_cols_in_df)}"

    def test_engineer_features_no_history_produces_all_features(
        self, sample_bootstrap, sample_fixtures
    ):
        """Test that all 109 features are produced even without player history.

        Ensures the fallback paths also compute all feature categories.
        """
        fixtures_with_events = [
            {"team_h": 10, "team_a": 1, "event": 10},
            {"team_h": 2, "team_a": 11, "event": 10},
        ]

        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=fixtures_with_events,
            player_histories={},  # No history
            mode="prediction",
            gameweek=10,
        )

        missing_features = set(FEATURE_COLS) - set(df.columns)
        assert (
            len(missing_features) == 0
        ), f"Missing {len(missing_features)} features: {sorted(missing_features)}"

    def test_engineer_features_uses_prior_and_aggregated_history_count(
        self, sample_bootstrap, sample_fixtures
    ):
        summaries = {
            350: {
                "history": [
                    {"round": 1, "total_points": 8, "minutes": 90},
                    {"round": 1, "total_points": 3, "minutes": 70},
                    {"round": 2, "total_points": 2, "minutes": 90},
                ],
                "history_past": [
                    {
                        "season_name": "2025/26",
                        "total_points": 200,
                        "minutes": 2250,
                        "goals_scored": 20,
                        "assists": 10,
                        "bonus": 30,
                        "ict_index": "180.0",
                    }
                ],
            },
            328: {
                "history": [],
                "history_past": [
                    {
                        "season_name": "2025/26",
                        "minutes": 1800,
                        "ict_index": "160.0",
                    }
                ],
            },
        }

        df = engineer_features(
            bootstrap=sample_bootstrap,
            fixtures=sample_fixtures,
            player_histories=summaries,
            mode="prediction",
            gameweek=3,
        )

        salah = df[df["player_id"] == 350].iloc[0]
        assert salah["history_game_count"] == 2
        assert salah["points_last_1"] == 2
        assert salah["points_last_3"] == pytest.approx(6.5)
        assert salah["prior_points_per_90"] == pytest.approx(8.0)
        assert salah["prior_fwd_ict_per_90"] == 0.0
        assert salah["prior_season_available"] == 1.0
        haaland = df[df["player_id"] == 328].iloc[0]
        assert haaland["prior_fwd_ict_per_90"] == pytest.approx(8.0)

    def test_live_team_priors_average_dgw_and_exclude_unscheduled_fixtures(self):
        bootstrap = {
            "elements": [
                {"id": 10, "web_name": "Target", "team": 1, "element_type": 3},
                {"id": 20, "web_name": "Opponent A", "team": 2, "element_type": 2},
                {"id": 30, "web_name": "Opponent B", "team": 3, "element_type": 2},
                {"id": 40, "web_name": "No Prior", "team": 4, "element_type": 4},
                {"id": 50, "web_name": "Unscheduled", "team": 5, "element_type": 2},
            ],
            "teams": [{"id": team_id, "strength": 3} for team_id in range(1, 6)],
        }
        summaries = {
            10: {
                "history": [],
                "history_past": [
                    {"minutes": 1800, "goals_scored": 38, "goals_conceded": 30}
                ],
            },
            20: {
                "history": [],
                "history_past": [
                    {"minutes": 900, "goals_scored": 10, "goals_conceded": 18}
                ],
            },
            30: {
                "history": [],
                "history_past": [
                    {"minutes": 1800, "goals_scored": 20, "goals_conceded": 20}
                ],
            },
            40: {"history": [], "history_past": []},
            50: {
                "history": [],
                "history_past": [
                    {"minutes": 900, "goals_scored": 10, "goals_conceded": 90}
                ],
            },
        }
        fixtures = [
            {"event": 6, "team_h": 1, "team_a": 2},
            {"event": 6, "team_h": 3, "team_a": 1},
            {"event": None, "team_h": 1, "team_a": 5},
        ]

        with (
            patch(
                "lambdas.feature_processor.handler.get_team_fixtures", return_value=[]
            ),
            patch(
                "lambdas.feature_processor.handler.get_upcoming_fixtures",
                return_value=[],
            ),
        ):
            result = engineer_features(bootstrap, fixtures, summaries, "prediction", 6)

        target = result[result["player_id"] == 10].iloc[0]
        assert target["prior_team_goals_per_match"] == pytest.approx(1.0)
        assert target["prior_team_squad_minutes"] == 1800
        assert target["prior_team_context_available"] == 1.0
        assert target["prior_opponent_goals_conceded_per_90"] == pytest.approx(1.4)
        assert target["prior_opponent_squad_minutes"] == pytest.approx(1350)
        assert target["prior_opponent_context_available"] == 1.0

        missing = result[result["player_id"] == 40].iloc[0]
        assert (
            missing[
                [
                    "prior_team_goals_per_match",
                    "prior_team_squad_minutes",
                    "prior_team_context_available",
                    "prior_opponent_goals_conceded_per_90",
                    "prior_opponent_squad_minutes",
                    "prior_opponent_context_available",
                ]
            ].tolist()
            == [0.0] * 6
        )


class TestFeatureProcessorHandler:
    """Tests for feature processor Lambda handler."""

    @patch("lambdas.feature_processor.handler.get_s3_client")
    @patch("lambdas.feature_processor.handler.load_bootstrap_from_s3")
    @patch("lambdas.feature_processor.handler.load_fixtures_from_s3")
    @patch("lambdas.feature_processor.handler.load_player_histories_from_s3")
    @patch("lambdas.feature_processor.handler.save_features_to_s3")
    def test_handler_returns_correct_structure(
        self,
        mock_save,
        mock_load_histories,
        mock_load_fixtures,
        mock_load_bootstrap,
        mock_get_s3,
    ):
        """Test handler returns correct response structure."""
        # Setup mocks
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        mock_load_bootstrap.return_value = {
            "elements": [
                {
                    "id": 1,
                    "web_name": "Player",
                    "team": 1,
                    "element_type": 3,
                    "form": "5.0",
                    "chance_of_playing_next_round": 100,
                    "minutes": 900,
                    "now_cost": 80,
                    "selected_by_percent": "30.0",
                }
            ],
            "teams": [{"id": 1, "strength": 3}],
        }
        mock_load_fixtures.return_value = [{"team_h": 1, "team_a": 2}]
        mock_load_histories.return_value = {}
        mock_save.return_value = "processed/season_2024_25/gw20_features_training.json"

        event = {"gameweek": 20, "season": "2024_25", "mode": "historical"}

        result = handler(event, None)

        assert result["statusCode"] == 200
        assert result["gameweek"] == 20
        assert result["season"] == "2024_25"
        assert result["mode"] == "historical"
        assert "features_file" in result
        assert "rows_processed" in result
        assert "timestamp" in result

    def test_handler_missing_gameweek(self):
        """Test handler returns error when gameweek missing."""
        event = {"season": "2024_25"}
        result = handler(event, None)

        assert result["statusCode"] == 400
        assert "Missing required field: gameweek" in result["error"]

    def test_handler_missing_season(self):
        """Test handler returns error when season missing."""
        event = {"gameweek": 20}
        result = handler(event, None)

        assert result["statusCode"] == 400
        assert "Missing required field: season" in result["error"]

    def test_handler_invalid_mode(self):
        """Test handler returns error for invalid mode."""
        event = {"gameweek": 20, "season": "2024_25", "mode": "invalid_mode"}
        result = handler(event, None)

        assert result["statusCode"] == 400
        assert "Invalid mode" in result["error"]

    @patch("lambdas.feature_processor.handler.get_s3_client")
    @patch("lambdas.feature_processor.handler.load_bootstrap_from_s3")
    def test_handler_s3_not_found_error(self, mock_load_bootstrap, mock_get_s3):
        """Test handler handles missing S3 data gracefully."""
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Simulate S3 NoSuchKey error
        from botocore.exceptions import ClientError

        mock_load_bootstrap.side_effect = ClientError(
            {"Error": {"Code": "NoSuchKey", "Message": "Not found"}}, "GetObject"
        )

        event = {"gameweek": 20, "season": "2024_25"}

        result = handler(event, None)

        assert result["statusCode"] == 404
        assert "error" in result
        assert "not found" in result["error"].lower()


class TestLoadPlayerHistoriesFromS3:
    """Tests for load_player_histories_from_s3 with combined file support."""

    def test_load_combined_histories_file(self):
        """Test loading the combined player histories JSON file."""
        mock_s3 = Mock()
        combined_data = {
            "350": {
                "history": [{"round": 1, "total_points": 8}],
                "history_past": [{"season_name": "2025/26", "total_points": 200}],
            },
            "328": {"history": [{"round": 1, "total_points": 12}]},
        }
        mock_s3.get_object.return_value = {
            "Body": Mock(
                read=Mock(return_value=json.dumps(combined_data).encode("utf-8"))
            )
        }

        result = load_player_histories_from_s3(mock_s3, "test-bucket", 20, "2026_27")

        # Keys should be converted to int
        assert 350 in result
        assert 328 in result
        assert result[350] == combined_data["350"]
        assert result[328] == {
            "history": [{"round": 1, "total_points": 12}],
            "history_past": [],
        }

        # Should have tried the combined file
        mock_s3.get_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="raw/season_2026_27/gw20_player_histories.json",
        )

    def test_combined_histories_drop_stale_prior_seasons(self):
        """Only the immediately preceding season counts as prior-season data."""
        mock_s3 = Mock()
        combined_data = {
            "350": {
                "history": [],
                "history_past": [
                    {"season_name": "2025/26", "minutes": 1477},
                ],
            },
            "328": {
                "history": [],
                "history_past": [
                    {"season_name": "2016/17", "minutes": 353},
                    {"season_name": "2020/21", "minutes": 2779},
                ],
            },
        }
        mock_s3.get_object.return_value = {
            "Body": Mock(
                read=Mock(return_value=json.dumps(combined_data).encode("utf-8"))
            )
        }

        result = load_player_histories_from_s3(mock_s3, "test-bucket", 15, "2026_27")

        assert result[350]["history_past"] == combined_data["350"]["history_past"]
        assert result[328]["history_past"] == []

    def test_individual_files_drop_stale_prior_seasons(self):
        """The individual-file fallback applies the same prior-season rule."""
        from botocore.exceptions import ClientError

        mock_s3 = Mock()
        player_data = {
            "history": [],
            "history_past": [{"season_name": "2020/21", "minutes": 2779}],
        }

        def get_object_side_effect(**kwargs):
            if kwargs["Key"].endswith("_player_histories.json"):
                raise ClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not found"}},
                    "GetObject",
                )
            return {
                "Body": Mock(
                    read=Mock(return_value=json.dumps(player_data).encode("utf-8"))
                )
            }

        mock_s3.get_object.side_effect = get_object_side_effect
        mock_s3.list_objects_v2.return_value = {
            "Contents": [{"Key": "raw/season_2026_27/gw15_players/player_328.json"}]
        }

        result = load_player_histories_from_s3(mock_s3, "test-bucket", 15, "2026_27")

        assert result[328] == {"history": [], "history_past": []}

    def test_fallback_to_individual_files(self):
        """Test fallback to individual player files when combined file missing."""
        from botocore.exceptions import ClientError

        mock_s3 = Mock()

        # First call (combined file) raises NoSuchKey
        # Second call (list_objects_v2) returns individual files
        # Third+ calls (get_object for individual files) return player data
        def get_object_side_effect(**kwargs):
            key = kwargs["Key"]
            if key.endswith("_player_histories.json"):
                raise ClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not found"}},
                    "GetObject",
                )
            elif "player_350" in key:
                return {
                    "Body": Mock(
                        read=Mock(
                            return_value=json.dumps({"history": [{"round": 1}]}).encode(
                                "utf-8"
                            )
                        )
                    )
                }
            return {"Body": Mock(read=Mock(return_value=b'{"history": []}'))}

        mock_s3.get_object.side_effect = get_object_side_effect
        mock_s3.list_objects_v2.return_value = {
            "Contents": [{"Key": "raw/season_2024_25/gw20_players/player_350.json"}]
        }

        result = load_player_histories_from_s3(mock_s3, "test-bucket", 20, "2024_25")

        assert 350 in result
        assert result[350] == {"history": [{"round": 1}], "history_past": []}

    def test_string_to_int_key_conversion(self):
        """Test that JSON string keys are converted to int player IDs."""
        mock_s3 = Mock()
        combined_data = {
            "1": {"history": []},
            "999": {"history": [{"round": 5}]},
        }
        mock_s3.get_object.return_value = {
            "Body": Mock(
                read=Mock(return_value=json.dumps(combined_data).encode("utf-8"))
            )
        }

        result = load_player_histories_from_s3(mock_s3, "test-bucket", 10, "2024_25")

        # All keys should be int, not str
        for key in result:
            assert isinstance(key, int), f"Expected int key, got {type(key)}"
        assert 1 in result
        assert 999 in result
