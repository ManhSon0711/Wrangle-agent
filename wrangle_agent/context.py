"""Load the user's free-text context files.

The user describes the data (context.txt) and the goal (goal.txt) in plain
language. The text is passed to Agentaus as it is: the model reads free text
well, so no special format is required.
"""

from __future__ import annotations

from pathlib import Path

MAX_CHARS = 20_000   # keep prompts small; very long documents are cut with a note


def load_text(path: str | None, fallback: str = "") -> str:
    """
    - Input: path to a .txt or .md file (or None), and a fallback text
    - Output: the file's text, cut to MAX_CHARS, or the fallback if no path is given
    - Goal: let users describe the data and the goal in plain language, in a file
      instead of a one-line command-line option
    - Example: load_text("data/sample_goal.txt") -> "I want to train a model that..."
    """
    if not path:
        return fallback
    text = Path(path).read_text(encoding="utf-8").strip()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n[... text cut: file longer than the limit ...]"
    return text