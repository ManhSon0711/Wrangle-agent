"""Tests for loading free-text context files."""

from wrangle_agent.context import MAX_CHARS, load_text


def test_fallback_when_no_file():
    assert load_text(None, fallback="Canberra housing") == "Canberra housing"


def test_reads_file_and_cuts_long_text(tmp_path):
    short = tmp_path / "goal.txt"
    short.write_text("  predict price  \n", encoding="utf-8")
    assert load_text(str(short)) == "predict price"

    long = tmp_path / "context.txt"
    long.write_text("x" * (MAX_CHARS + 100), encoding="utf-8")
    assert load_text(str(long)).endswith("[... text cut: file longer than the limit ...]")