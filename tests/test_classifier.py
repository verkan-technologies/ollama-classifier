"""Tests for OllamaClassifier (mocked client)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from ollama_classifier.classifier import OllamaClassifier


def test_classifier_requires_labels() -> None:
    with pytest.raises(ValueError):
        OllamaClassifier("m", [])


@patch("ollama_classifier.classifier.Client")
def test_classify(mock_client_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.chat.return_value = {"message": {"content": "positive"}}

    clf = OllamaClassifier("llama3", ["positive", "negative"])
    assert clf.classify("great") == "positive"
    mock_client.chat.assert_called_once()
    call_kw = mock_client.chat.call_args[1]
    assert call_kw["model"] == "llama3"
    assert "options" in call_kw

    mock_client.chat.return_value = {"message": {"content": " POSITIVE "}}
    assert clf.classify("x") == "positive"
