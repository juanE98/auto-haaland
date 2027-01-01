"""
Unit tests for data_fetcher Lambda handler.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

import lambdas.data_fetcher.handler as data_fetcher
from lambdas.data_fetcher.handler import handler, save_to_s3


def prediction_events(gameweek):
    events = []
    if gameweek > 1:
        events.append({"id": gameweek - 1, "finished": True})
    events.append(
        {
            "id": gameweek,
            "finished": False,
            "deadline_time": "2099-08-31T12:00:00Z",
        }
    )
    return events


class TestPredictionWindow:
    def test_rejects_when_previous_gameweek_is_unfinished(self):
        bootstrap = {
            "events": [
                {"id": 1, "finished": False},
                {"id": 2, "deadline_time": "2099-08-31T12:00:00Z"},
            ]
        }

        with pytest.raises(
            data_fetcher.PreviousGameweekUnfinishedError, match="previous gameweek"
        ):
            data_fetcher.validate_prediction_window(bootstrap, 2)

    def test_state_machine_skips_only_when_previous_gameweek_is_unfinished(self):
        definition = json.loads(Path("statemachine/pipeline.asl.json").read_text())
        catches = definition["States"]["FetchData"]["Catch"]

        assert catches[0]["ErrorEquals"] == [
            data_fetcher.PreviousGameweekUnfinishedError.__name__
        ]
        assert definition["States"][catches[0]["Next"]]["Type"] == "Succeed"
        assert catches[1]["ErrorEquals"] == ["States.ALL"]
        assert catches[1]["Next"] == "NotifyFailure"

    def test_rejects_after_target_deadline(self):
        bootstrap = {
            "events": [
                {"id": 1, "deadline_time": "2026-08-01T12:00:00Z"},
            ]
        }

        with pytest.raises(ValueError, match="deadline"):
            data_fetcher.validate_prediction_window(
                bootstrap,
                1,
                now=datetime(2026, 8, 2, tzinfo=timezone.utc),
            )

    def test_rejects_malformed_target_deadline(self):
        bootstrap = {"events": [{"id": 1, "deadline_time": "not-a-date"}]}

        with pytest.raises(
            data_fetcher.PredictionWindowError, match="Invalid deadline"
        ):
            data_fetcher.validate_prediction_window(bootstrap, 1)

    def test_allows_gw1_before_deadline(self):
        bootstrap = {
            "events": [
                {"id": 1, "deadline_time": "2026-08-03T12:00:00Z"},
            ]
        }

        data_fetcher.validate_prediction_window(
            bootstrap,
            1,
            now=datetime(2026, 8, 2, tzinfo=timezone.utc),
        )


class TestDataFetcherHandler:
    """Tests for data_fetcher Lambda handler."""

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_with_explicit_gameweek(self, mock_fpl_class, mock_get_s3):
        """Test handler with explicit gameweek in event."""
        # Mock S3 client
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Mock FPL client
        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(20),
            "elements": [],
        }
        mock_fpl.get_fixtures.return_value = [{"id": 1}]
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # Test event
        event = {"gameweek": 20, "fetch_player_details": False}

        # Invoke handler
        result = handler(event, None)

        # Assertions
        assert result["statusCode"] == 200
        assert result["gameweek"] == 20
        assert result["season"] == "2024_25"
        assert result["files_count"] == 2  # bootstrap + fixtures
        assert len(result["files_saved"]) == 2
        mock_fpl.get_fixtures.assert_called_once_with()

        # Verify S3 calls
        assert mock_s3.put_object.call_count == 2

        # Verify bootstrap was saved
        bootstrap_call = mock_s3.put_object.call_args_list[0]
        assert bootstrap_call[1]["Key"] == "raw/season_2024_25/gw20_bootstrap.json"

        # Verify fixtures were saved
        fixtures_call = mock_s3.put_object.call_args_list[1]
        assert fixtures_call[1]["Key"] == "raw/season_2024_25/gw20_fixtures.json"

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_auto_detect_gameweek(self, mock_fpl_class, mock_get_s3):
        """Test handler auto-detects current gameweek if not provided."""
        # Mock S3 client
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Mock FPL client
        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_current_gameweek.return_value = 22  # Auto-detected
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(22),
            "elements": [],
        }
        mock_fpl.get_fixtures.return_value = []
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # Test event (no gameweek specified — defaults fetch histories)
        event = {}

        # Invoke handler
        result = handler(event, None)

        # Assertions
        assert result["statusCode"] == 200
        assert result["gameweek"] == 22
        mock_fpl.get_current_gameweek.assert_called_once()
        # bootstrap + fixtures + combined histories (empty)
        assert result["files_count"] == 3

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_with_player_details(self, mock_fpl_class, mock_get_s3):
        """Test handler saves combined histories file when fetching players."""
        # Mock S3 client
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Mock FPL client
        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(20),
            "elements": [
                {"id": 350, "web_name": "Salah"},
                {"id": 328, "web_name": "Haaland"},
            ],
        }
        mock_fpl.get_fixtures.return_value = []
        mock_fpl.get_player_summary.return_value = {"history": []}
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # Test event
        event = {"gameweek": 20, "fetch_player_details": True}

        # Invoke handler
        result = handler(event, None)

        # Assertions
        assert result["statusCode"] == 200
        # bootstrap + fixtures + 1 combined histories file
        assert result["files_count"] == 3

        # Verify player summaries were fetched
        assert mock_fpl.get_player_summary.call_count == 2
        mock_fpl.get_player_summary.assert_any_call(350)
        mock_fpl.get_player_summary.assert_any_call(328)

        # Verify combined file was saved (3rd put_object call)
        histories_call = mock_s3.put_object.call_args_list[2]
        assert (
            histories_call[1]["Key"] == "raw/season_2024_25/gw20_player_histories.json"
        )
        saved_data = json.loads(histories_call[1]["Body"])
        assert "350" in saved_data
        assert "328" in saved_data

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_fpl_api_error(self, mock_fpl_class, mock_get_s3):
        """Test handler handles FPL API errors gracefully."""
        from common.fpl_api import FPLApiError

        # Mock S3 client
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Mock FPL client to raise error
        mock_fpl = MagicMock()
        mock_fpl.get_season_string.side_effect = FPLApiError("API unavailable")
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # Test event
        event = {"gameweek": 20}

        # Invoke handler
        result = handler(event, None)

        # Assertions
        assert result["statusCode"] == 500
        assert "error" in result
        assert "FPL API error" in result["error"]

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_no_current_gameweek(self, mock_fpl_class, mock_get_s3):
        """Test handler when current gameweek cannot be determined."""
        # Mock S3 client
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Mock FPL client
        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_current_gameweek.return_value = None  # Season not started
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # Test event (no gameweek)
        event = {}

        # Invoke handler
        result = handler(event, None)

        # Assertions
        assert result["statusCode"] == 400
        assert "Could not determine current gameweek" in result["error"]

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_default_fetches_player_histories(
        self, mock_fpl_class, mock_get_s3
    ):
        """Test handler fetches player histories by default (no event override)."""
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(20),
            "elements": [{"id": 1, "web_name": "Player1"}],
        }
        mock_fpl.get_fixtures.return_value = []
        mock_fpl.get_player_summary.return_value = {"history": [{"round": 1}]}
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        # No fetch_player_details in event — should default to True
        event = {"gameweek": 20}
        result = handler(event, None)

        assert result["statusCode"] == 200
        # bootstrap + fixtures + combined histories
        assert result["files_count"] == 3
        mock_fpl.get_player_summary.assert_called_once_with(1)

    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_skip_player_details_when_false(self, mock_fpl_class, mock_get_s3):
        """Test handler skips player histories when fetch_player_details=False."""
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(20),
            "elements": [{"id": 1, "web_name": "Player1"}],
        }
        mock_fpl.get_fixtures.return_value = []
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        event = {"gameweek": 20, "fetch_player_details": False}
        result = handler(event, None)

        assert result["statusCode"] == 200
        # bootstrap + fixtures only
        assert result["files_count"] == 2
        mock_fpl.get_player_summary.assert_not_called()

    @patch("lambdas.data_fetcher.handler.time.sleep")
    @patch("lambdas.data_fetcher.handler.get_s3_client")
    @patch("lambdas.data_fetcher.handler.FPLApiClient")
    def test_handler_batching_with_many_players(
        self, mock_fpl_class, mock_get_s3, mock_sleep
    ):
        """Test handler fetches all players without cap, using batched delays."""
        mock_s3 = Mock()
        mock_get_s3.return_value = mock_s3

        # Create 120 players (more than PLAYER_BATCH_SIZE of 50)
        players = [{"id": i, "web_name": f"Player{i}"} for i in range(1, 121)]

        mock_fpl = MagicMock()
        mock_fpl.get_season_string.return_value = "2024_25"
        mock_fpl.get_bootstrap_static.return_value = {
            "events": prediction_events(20),
            "elements": players,
        }
        mock_fpl.get_fixtures.return_value = []
        mock_fpl.get_player_summary.return_value = {"history": []}
        mock_fpl.__enter__.return_value = mock_fpl
        mock_fpl.__exit__.return_value = None
        mock_fpl_class.return_value = mock_fpl

        event = {"gameweek": 20, "fetch_player_details": True}
        result = handler(event, None)

        assert result["statusCode"] == 200
        # All 120 players fetched (no cap)
        assert mock_fpl.get_player_summary.call_count == 120
        # 3 batches: 50 + 50 + 20 → 2 delays between batches
        assert mock_sleep.call_count == 2

        # Verify combined file contains all 120 players
        histories_call = mock_s3.put_object.call_args_list[2]
        saved_data = json.loads(histories_call[1]["Body"])
        assert len(saved_data) == 120


class TestSaveToS3:
    """Tests for save_to_s3 helper function."""

    def test_save_to_s3_success(self):
        """Test successful S3 save."""
        # Mock S3 client
        mock_s3 = Mock()

        # Test data
        test_data = {"player_id": 350, "points": 12}

        # Call function
        save_to_s3(
            s3_client=mock_s3, bucket="test-bucket", key="test/key.json", data=test_data
        )

        # Assertions
        mock_s3.put_object.assert_called_once()
        call_kwargs = mock_s3.put_object.call_args[1]

        assert call_kwargs["Bucket"] == "test-bucket"
        assert call_kwargs["Key"] == "test/key.json"
        assert call_kwargs["ContentType"] == "application/json"

        # Verify JSON content
        saved_json = call_kwargs["Body"]
        assert json.loads(saved_json) == test_data

    def test_save_to_s3_with_nested_data(self):
        """Test S3 save with nested JSON structure."""
        mock_s3 = Mock()

        nested_data = {
            "events": [{"id": 1, "name": "GW1"}, {"id": 2, "name": "GW2"}],
            "metadata": {"season": "2024_25"},
        }

        save_to_s3(
            s3_client=mock_s3, bucket="test-bucket", key="nested.json", data=nested_data
        )

        # Verify structure is preserved
        call_kwargs = mock_s3.put_object.call_args[1]
        saved_json = json.loads(call_kwargs["Body"])

        assert len(saved_json["events"]) == 2
        assert saved_json["metadata"]["season"] == "2024_25"
