"""Tests for the CLI API client."""

from unittest.mock import MagicMock, patch

from cli.fpl import FPLClient


@patch("cli.fpl.httpx.get")
def test_sends_api_key_header_when_set(mock_get, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    mock_get.return_value = MagicMock(json=lambda: {})

    FPLClient("https://example.test/prod/").get_top(gameweek=5)

    assert mock_get.call_args.kwargs["headers"] == {"x-api-key": "test-key"}


@patch("cli.fpl.httpx.get")
def test_sends_no_headers_without_api_key(mock_get, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    mock_get.return_value = MagicMock(json=lambda: {})

    FPLClient("http://localhost:3000").get_top(gameweek=5)

    assert mock_get.call_args.kwargs["headers"] == {}
