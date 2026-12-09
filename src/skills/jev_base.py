"""
Base module for evaluating argumentative quality properties using the JEV model
(typesafe/jev-*) via the nano-gpt decisions endpoint.

JEV is a **non-generative** model: instead of free-form chat completions, it
receives a ``state`` string plus a structured ``questions`` object and answers
with structured choices and per-choice probabilities.

This module mirrors the public interface of ``base.BaseQualitySkill``
(``evaluate`` + ``__call__`` returning a ``QualityEvaluation``) so the rest of
the project can consume JEV-based skills without changes, but it does NOT
inherit from ``BaseQualitySkill`` because the request payload and the response
parsing are completely different.
"""

from __future__ import annotations

import os
import random
import time
from abc import ABC, abstractmethod
from typing import Optional

import requests
from dotenv import load_dotenv

from .base import QualityEvaluation

load_dotenv()


class JevBaseQualitySkill(ABC):
    """
    Abstract base class for a JEV-based quality evaluation skill.

    Subclasses must define:
    - skill_name: short identifier (e.g. "cogency")
    - _build_questions(text, topic): constructs the ``questions`` payload

    The public interface mirrors ``BaseQualitySkill``:
    - evaluate(text, topic=None) -> QualityEvaluation
    - __call__(text, topic=None) -> QualityEvaluation
    """

    skill_name: str = "jev_base"

    # Key under ``questions`` in the request (and under ``answers`` in the reply).
    question_key: str = "quality"

    MAX_RETRIES: int = 5
    REQUEST_TIMEOUT: int = 30
    _API_URL: str = "https://nano-gpt.com/api/v1/decisions"
    _API_KEY_ENV: str = "NANOGPT_API_KEY"

    def __init__(self, model_name: str = "typesafe/jev-1.13",
                 temperature: float = 0.0, prompt_style: str = "definition"):
        self.model_name = model_name
        self.prompt_style = prompt_style
        # JEV is not generative: ``temperature`` is accepted only for signature
        # compatibility with the LLM-based skills and is intentionally unused.
        self.temperature = temperature

    @abstractmethod
    def _build_questions(self, text: str, topic: Optional[str] = None) -> dict:
        """
        Build the ``questions`` payload for the JEV request.

        Subclasses should return a dict such as::

            {
                self.question_key: {
                    "type": "choice",
                    "instructions": "Classify the ... of the argument as high or low.",
                    "criteria": {"high": "...", "low": "..."},
                }
            }
        """
        ...

    def _build_state(self, text: str, topic: Optional[str] = None) -> str:
        """Build the ``state`` field from the argument text and optional topic."""
        state = f"Argument:\n{text}"
        if topic:
            state += f"\nTopic: {topic}"
        return state

    def call(self, text: str, topic: Optional[str] = None) -> dict:
        """
        Send the request to the JEV decisions endpoint and return the raw
        response as a dict (or ``{"error": ...}`` when the API key is missing
        or all retries are exhausted).
        """
        api_key = os.environ.get(self._API_KEY_ENV)
        if not api_key:
            return {"error": f"API key not set (env var {self._API_KEY_ENV})"}

        payload = {
            "model": self.model_name,
            "state": self._build_state(text, topic),
            "questions": self._build_questions(text, topic),
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_exception: Optional[Exception] = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = requests.post(
                    self._API_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.REQUEST_TIMEOUT,
                )

                if response.status_code == 429:
                    # Rate limit — retry with exponential backoff + jitter
                    wait = (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(wait)
                    continue

                response.raise_for_status()
                return response.json()

            except requests.exceptions.RequestException as exc:
                last_exception = exc
                if attempt < self.MAX_RETRIES:
                    wait = (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(wait)

        # All retries exhausted
        return {"error": str(last_exception) if last_exception else "request failed"}

    def evaluate(self, text: str, topic: Optional[str] = None) -> QualityEvaluation:
        """
        Evaluate the argumentative quality of *text* (optionally within *topic*)
        using the JEV decisions endpoint.

        Returns a QualityEvaluation where:
        - *label* is the predicted label (High / Low / Error).
        - *justification* contains the model probabilities as plain text.
        - *score* stays None (JEV provides probabilities, not a scalar score).
        """
        data = self.call(text, topic)

        if "error" in data:
            return QualityEvaluation(
                score=None,  # type: ignore[arg-type]
                label="Error",
                justification=None,  # type: ignore[arg-type]
                metadata={"error": data["error"]},
            )

        answer = (data.get("answers") or {}).get(self.question_key) or {}
        choice = str(answer.get("choice") or "").strip().lower()
        label = {"high": "High", "low": "Low"}.get(choice)

        if label is None:
            return QualityEvaluation(
                score=None,  # type: ignore[arg-type]
                label="Error",
                justification=None,  # type: ignore[arg-type]
                metadata={
                    "error": f"Unexpected choice {choice!r} for question {self.question_key!r}",
                    "raw_response": data,
                },
            )

        probabilities = answer.get("probabilities") or {}
        # Plain-text justification with the model probabilities, e.g. "high=0.98, low=0.02"
        justification = ", ".join(
            f"{key}={value}" for key, value in probabilities.items()
        ) or str(answer)

        return QualityEvaluation(
            score=None,  # type: ignore[arg-type]
            label=label,
            justification=justification,
            metadata={"raw_response": data, "usage": data.get("usage")},
        )

    def __call__(self, text: str, topic: Optional[str] = None) -> QualityEvaluation:
        """Convenience alias for evaluate()."""
        return self.evaluate(text, topic)