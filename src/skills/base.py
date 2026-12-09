"""
Base module for evaluating argumentative quality properties via few-shot prompting.

Provides a generic evaluator that takes a text (and optionally a topic) and
returns a structured evaluation for a single quality dimension.
"""

import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

import requests

load_dotenv()


@dataclass
class QualityEvaluation:
    """Structured output for a single quality evaluation."""
    score: float
    label: str
    justification: str
    metadata: dict = field(default_factory=dict)


class BaseQualitySkill(ABC):
    """
    Abstract base class for a quality evaluation skill.

    Subclasses must define:
    - skill_name: short identifier (e.g. "cogency")
    - _build_prompt(text, topic): constructs the few-shot prompt
    """

    skill_name: str = "base"

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature

    @abstractmethod
    def _build_prompt(self, text: str, topic: Optional[str] = None) -> str:
        """
        Build the few-shot prompt for the given text and optional topic.

        Subclasses should include:
        - System instruction describing the quality dimension.
        - Few-shot examples (text + topic + expected evaluation).
        - The input text to evaluate.
        """
        ...

    MAX_RETRIES: int = 5
    REQUEST_TIMEOUT: int = 30
    # _API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    _API_URL: str = "https://nano-gpt.com/api/v1/chat/completions"

    def evaluate(self, text: str, topic: Optional[str] = None) -> QualityEvaluation:
        """
        Evaluate the argumentative quality of *text* (optionally within *topic*)
        by calling the OpenRouter API with retry logic.

        Returns a QualityEvaluation where:
        - *label* is the predicted label (High / Low / Error).
        - *justification* contains the full model output (reasoning + label).
        - *score* remains None.
        """
        prompt = self._build_prompt(text, topic)
        # api_key = os.environ.get("OPENROUTER_API_KEY")
        api_key = os.environ.get("NANOGPT_API_KEY")
        if not api_key:
            return QualityEvaluation(
                score=None,  # type: ignore[arg-type]
                label="Error",
                justification=None,  # type: ignore[arg-type]
                metadata={"error": "API_KEY not set"},
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            # "reasoning": {"effort": "none"},
            "temperature": self.temperature,
            "max_tokens": 1024,
        }

        # print(payload)

        last_exception: Optional[Exception] = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = requests.post(
                    # self._OPENROUTER_URL,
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
                data = response.json()

                # print(data)
                # print()

                full_output: str = ""
                choices = data.get("choices", [])
                if choices:
                    full_output = choices[0].get("message", {}).get("content", "")
                    # print(full_output)

                # Save the full output as justification
                justification = full_output.strip()

                # Extract the final label: look for "High" or "Low" (case-insensitive)
                # as a standalone word in the response.
                match = re.search(r"\b(High|Low)\b", justification, re.IGNORECASE)
                if match:
                    label = match.group(1).capitalize()
                else:
                    label = "Error"

                    # print(payload)
                    # raise
                    last_exception = ValueError(
                        f"Could not find High/Low in model output: '{justification}'"
                    )

                return QualityEvaluation(
                    score=None,  # type: ignore[arg-type]
                    label=label,
                    justification=justification,
                    metadata={"raw_response": justification},
                )

            except requests.exceptions.Timeout as exc:
                last_exception = exc
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)

            except requests.exceptions.RequestException as exc:
                last_exception = exc
                # Non-rate-limit HTTP errors or connection issues
                if attempt < self.MAX_RETRIES:
                    wait = (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(wait)

        # All retries exhausted
        return QualityEvaluation(
            score=None,  # type: ignore[arg-type]
            label="Error",
            justification=None,  # type: ignore[arg-type]
            metadata={"error": str(last_exception)} if last_exception else {},
        )

    def __call__(self, text: str, topic: Optional[str] = None) -> QualityEvaluation:
        """Convenience alias for evaluate()."""
        return self.evaluate(text, topic)