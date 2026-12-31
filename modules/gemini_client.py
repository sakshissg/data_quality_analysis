"""
gemini_client.py
-----------------
Thin wrapper around the `google-genai` SDK (the current, actively maintained
Google Gen AI Python SDK). The older `google-generativeai` package and the
`gemini-1.5-*` model family are both fully retired (they now return HTTP 404),
so this module intentionally targets `google-genai` and defaults to the
`gemini-flash-latest` alias, which Google keeps pointed at their current
recommended free-tier Flash model.

Design goals:
- Never crash the Streamlit app if the API key is missing/invalid or the
  network call fails -> callers get (None, error_message) or raise a
  friendly GeminiError.
- Provide a `generate_json` helper that is defensive about LLMs wrapping
  JSON in markdown code fences or adding stray prose.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from google import genai
from google.genai import types


DEFAULT_MODEL = "gemini-flash-latest"

AVAILABLE_MODELS = [
    "gemini-flash-latest",       # auto-updating alias -> Google's current free-tier Flash model
    "gemini-flash-lite-latest",  # cheaper / higher rate-limit alias
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


class GeminiError(RuntimeError):
    """Raised for any Gemini API failure we want to surface cleanly in the UI."""


@dataclass
class GeminiClient:
    api_key: str
    model: str = DEFAULT_MODEL

    def __post_init__(self) -> None:
        if not self.api_key:
            raise GeminiError("No Gemini API key configured.")
        self._client = genai.Client(api_key=self.api_key)

    def generate_text(self, prompt: str, temperature: float = 0.3, max_output_tokens: int = 1024) -> str:
        """Return plain text from the model. Raises GeminiError on failure."""
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - surface any SDK/network error uniformly
            raise GeminiError(f"Gemini request failed: {exc}") from exc

        text = getattr(response, "text", None)
        if not text:
            raise GeminiError("Gemini returned an empty response.")
        return text.strip()

    def generate_json(self, prompt: str, temperature: float = 0.2, max_output_tokens: int = 1536) -> Any:
        """
        Ask the model for JSON and parse it defensively. Strips ``` fences,
        trims leading/trailing prose, and retries a lenient regex extraction
        of the first {...} or [...] block if a strict parse fails.
        """
        instructed_prompt = (
            f"{prompt}\n\n"
            "Respond with ONLY valid JSON. No markdown code fences, no explanations, "
            "no leading or trailing text - the entire response must be parseable by json.loads()."
        )
        raw = self.generate_text(instructed_prompt, temperature=temperature, max_output_tokens=max_output_tokens)
        return _parse_json_lenient(raw)


def _parse_json_lenient(raw: str) -> Any:
    cleaned = raw.strip()
    # Strip ```json ... ``` or ``` ... ``` fences if present
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: grab the first top-level {...} or [...] block
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise GeminiError(f"Could not parse JSON from Gemini response:\n{raw[:500]}")


def resolve_api_key(sidebar_value: Optional[str]) -> Optional[str]:
    """
    Resolution order: explicit sidebar input > Streamlit secrets > .env / environment.
    Returns None if nothing is configured anywhere.
    """
    if sidebar_value:
        return sidebar_value.strip()

    try:
        import streamlit as st

        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass  # secrets.toml not present / not configured - that's fine

    env_key = os.environ.get("GOOGLE_API_KEY")
    return env_key.strip() if env_key else None
