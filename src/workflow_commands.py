"""Helpers for GitHub Actions workflow commands (`::warning::` and the like)."""


def command_data(text: str) -> str:
    """Text a workflow command line can carry: a line break in a file name cannot
    start a command of its own (GitHub's toolkit encodes the same way)."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
