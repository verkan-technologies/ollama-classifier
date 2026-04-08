"""Ollama-backed text classification."""

from __future__ import annotations

from collections.abc import Callable

from ollama import Client
from ollama_classifier.io import normalize_label


class OllamaClassifier:
    """Classify text into one of several labels using an Ollama chat model."""

    def __init__(
        self,
        model: str,
        labels: list[str],
        host: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        if not labels:
            raise ValueError("labels must be non-empty")
        self.model = model
        self.labels = list(labels)
        self._client = Client(host=host) if host else Client()
        self.temperature = temperature

    def _build_prompt(self, text: str) -> str:
        labels_str = ", ".join(self.labels)
        return (
            "You are a classifier. Respond with exactly one label from this list, "
            f"and nothing else: {labels_str}.\n\n"
            f"Text:\n{text}\n\nLabel:"
        )

    def classify(self, text: str) -> str:
        """Return a single label for ``text``."""
        prompt = self._build_prompt(text)
        response = self._client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": self.temperature},
        )
        content = (response.get("message") or {}).get("content") or ""
        return normalize_label(content, self.labels)

    def classify_batch(
        self,
        texts: list[str],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[str]:
        """Classify each string; optional ``progress(done, total)`` callback."""
        out: list[str] = []
        total = len(texts)
        for i, t in enumerate(texts):
            classified_label = self.classify(t)
            normalized_label = normalize_label(classified_label, self.labels)
            out.append(normalized_label)
            if progress:
                progress(i + 1, total)
        return out
