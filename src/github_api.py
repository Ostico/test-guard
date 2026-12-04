"""Thin HTTP client wrappers for GitHub API calls."""

from __future__ import annotations

from typing import Any, cast

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

GITHUB_API_URL = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
DEFAULT_TIMEOUT = 30
DEFAULT_PER_PAGE = 100


def create_session(token: str) -> requests.Session:
    """Create a configured requests session for GitHub API calls.

    Configures exponential backoff retry strategy for transient GitHub API errors:
    - 429 (rate limit): backoff_factor=1 gives 1s, 2s, 4s delays
    - 5xx errors: transient server issues that may resolve on retry
    Retries GET, POST and PATCH. GET and PATCH (a comment edit with a fixed body) are
    idempotent; a retried POST can duplicate a comment or check run if the first
    attempt reached GitHub before the error.
    """
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
    )
    # Exponential backoff: 1s, 2s, 4s for transient errors (429, 5xx)
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PATCH"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_json(
    session: requests.Session,
    url: str,
    params: dict[str, str | int] | None = None,
) -> Any:
    """GET JSON response and raise on HTTP errors."""
    response = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    return response.json()


def try_get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """GET a JSON object; None on any failure (status, transport, retries, bad JSON).

    The session raises RetryError instead of returning a 5xx/429 once retries run out,
    so callers that fall back on failure must not rely on resp.ok alone.
    """
    try:
        resp = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
        data = resp.json() if resp.ok else None
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def get_paginated(
    session: requests.Session,
    url: str,
    params: dict[str, str | int] | None = None,
) -> list[Any]:
    """GET paginated JSON responses and flatten into one list."""
    all_items: list[Any] = []
    first_params: dict[str, str | int] = {"per_page": DEFAULT_PER_PAGE}
    if params is not None:
        first_params.update(params)

    next_url: str | None = url
    next_params: dict[str, str | int] | None = first_params

    while next_url is not None:
        response = session.get(next_url, params=next_params, timeout=DEFAULT_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            all_items.extend(cast(list[Any], payload))
        next_link = response.links.get("next", {}).get("url")
        next_url = next_link if isinstance(next_link, str) else None
        # After first page, set next_params=None because Link URLs already include query params.
        # Passing params again would duplicate them (e.g., per_page=100&per_page=100).
        next_params = None

    return all_items


def post_json(
    session: requests.Session,
    url: str,
    body: dict[str, Any],
) -> requests.Response:
    """POST JSON body and return raw response without raising.

    Intentionally does not call raise_for_status(). Callers are responsible for
    checking response.ok and handling errors. This allows callers to implement
    custom error handling (e.g., logging, retries, or graceful degradation).
    """
    return session.post(url, json=body, timeout=DEFAULT_TIMEOUT)


def patch_json(
    session: requests.Session,
    url: str,
    body: dict[str, Any],
) -> requests.Response:
    """PATCH JSON body and return raw response without raising (see post_json)."""
    return session.patch(url, json=body, timeout=DEFAULT_TIMEOUT)


def get_text(
    session: requests.Session,
    url: str,
    accept: str = "application/vnd.github.raw+json",
) -> str | None:
    """GET text content with an Accept override; best-effort on errors.

    Overrides the session's default Accept header to request raw file content
    instead of JSON. Returns None on any error (404, 403, etc.) rather than raising,
    allowing callers to handle missing or inaccessible files gracefully.
    """
    response = session.get(url, headers={"Accept": accept}, timeout=DEFAULT_TIMEOUT)
    if response.ok:
        return response.text
    return None
