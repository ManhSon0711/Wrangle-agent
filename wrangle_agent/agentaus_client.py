"""Thin client for the Agentaus chat-completions API.

Every call to the model goes through ask_agentaus(), so the API details
(endpoint, auth, quirks) live in one place.
"""

from __future__ import annotations

import os

import requests
from dotenv import load_dotenv

API_URL = "https://agentaus.com.au/api/v1/chat/completions"
TIMEOUT_SECONDS = 180


class AgentausError(RuntimeError):
    """Raised when the API key is missing or the API call fails."""


def ask_agentaus(system: str, user: str) -> str:
    """
    - Input: a system prompt (role and rules for the model) and a user prompt (the task)
    - Output: the model's reply as text
    - Goal: one place for every Agentaus call. Replaces the built-in persona with our
      own system prompt (system_prompt_overwrite), which also saves input tokens
    - Example: ask_agentaus("You are a data expert.", "Is 'uniid' an identifier?")
      -> "Yes, 'uniid' most likely stands for university ID..."
    """
    load_dotenv()
    key = os.getenv("AGENTAUS_API_KEY")
    if not key:
        raise AgentausError("AGENTAUS_API_KEY missing: create a .env file (see .env.example)")

    try:
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {key}", "Accept": "*/*"},
            json={
                "model": "agentaus",
                "stream": False,
                "system_prompt_overwrite": True,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.RequestException as exc:
        raise AgentausError(f"Agentaus request failed: {exc}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise AgentausError(f"Unexpected Agentaus response format: {exc}") from exc