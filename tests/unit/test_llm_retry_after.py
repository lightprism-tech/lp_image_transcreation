"""Tests for LLM client retry-after handling."""
import pytest
from unittest.mock import patch, MagicMock
from src.reasoning.llm_client import LLMClient, _parse_retry_after


class TestParseRetryAfter:
    def test_none_response(self):
        assert _parse_retry_after(None) == 0.0

    def test_header_numeric(self):
        resp = MagicMock()
        resp.headers = {"Retry-After": "5.0"}
        resp.text = ""
        assert _parse_retry_after(resp) == 5.0

    def test_header_case_insensitive(self):
        resp = MagicMock()
        resp.headers = {"retry-after": "3"}
        resp.text = ""
        assert _parse_retry_after(resp) == 3.0

    def test_body_message(self):
        resp = MagicMock()
        resp.headers = {}
        resp.text = "Rate limit exceeded. Please try again in 2.5s."
        assert _parse_retry_after(resp) == 2.5

    def test_no_retry_info(self):
        resp = MagicMock()
        resp.headers = {}
        resp.text = "Some other error"
        assert _parse_retry_after(resp) == 0.0

    def test_header_non_numeric(self):
        resp = MagicMock()
        resp.headers = {"Retry-After": "not-a-number"}
        resp.text = ""
        assert _parse_retry_after(resp) == 0.0


class TestGroqRetryBehavior:
    def test_429_retries_with_backoff(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("LLM_MODEL", "llama-3.3-70b-versatile")

        import requests
        mock_resp_429 = MagicMock()
        mock_resp_429.status_code = 429
        mock_resp_429.headers = {"Retry-After": "1"}
        mock_resp_429.text = ""
        mock_resp_429.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_resp_429
        )

        mock_resp_ok = MagicMock()
        mock_resp_ok.status_code = 200
        mock_resp_ok.raise_for_status = MagicMock()
        mock_resp_ok.json.return_value = {
            "choices": [{"message": {"content": '{"action": "preserve", "rationale": "ok"}'}}]
        }

        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] <= 2:
                return mock_resp_429
            return mock_resp_ok

        with patch("src.reasoning.llm_client.requests.post", side_effect=side_effect):
            with patch("src.reasoning.llm_client.time.sleep"):
                client = LLMClient()
                result = client.generate_reasoning("test prompt")

        assert result["action"] == "preserve"
        assert call_count[0] == 3

    def test_max_retries_returns_fallback(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("LLM_MODEL", "llama-3.3-70b-versatile")

        import requests
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {"Retry-After": "0.1"}
        mock_resp.text = ""
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_resp
        )

        with patch("src.reasoning.llm_client.requests.post", return_value=mock_resp):
            with patch("src.reasoning.llm_client.time.sleep"):
                client = LLMClient()
                result = client.generate_reasoning("test prompt")

        assert result["action"] == "preserve"
        assert "Unavailable" in result.get("rationale", "") or "error" in result
