"""The transport to Linear's GraphQL API: one authenticated POST per document, every failure a `LinearError`.

Linear has one endpoint. A personal API key goes bare in the `Authorization` header (an OAuth
token would carry `Bearer`), and is in no URL, log line or error. Linear answers a refused
request with an `errors` list whatever the HTTP status: `extensions.code` tells the refused key
(`AUTHENTICATION_ERROR`) and the spent rate limit (`RATELIMITED`) from the rest, and
`extensions.userPresentableMessage` is the sentence meant for a person."""
import re
from typing import Optional

import requests

from common.logging import info, trace

API_URL = "https://api.linear.app/graphql"
TIMEOUT = 20
_OPERATION_RE = re.compile(r"\b(?:query|mutation)\s+(\w+)")


class LinearError(Exception):
    """A Linear call that did not work; the text is for the LLM."""


class LinearClient:
    """Runs GraphQL documents against Linear with one API key."""

    def __init__(self, api_key: str):
        self._api_key = str(api_key or "").strip()

    def run(self, document: str, variables: Optional[dict] = None) -> dict:
        """The `data` of the answer; `LinearError` for a refusal, an outage or an answer that is no data."""
        if not self._api_key:
            raise LinearError("No Linear API key is set (linear.api_key in config.yaml)")
        operation = _OPERATION_RE.search(document)
        name = operation.group(1) if operation else "document"
        try:
            response = requests.post(API_URL, json={"query": document, "variables": variables or {}},
                                     headers={"Authorization": self._api_key}, timeout=TIMEOUT)
        except requests.Timeout:
            raise LinearError("Linear did not answer in time")
        except requests.ConnectionError:
            raise LinearError("Could not connect to Linear")
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            raise LinearError(f"Linear answered HTTP {response.status_code} with something that is not JSON")
        errors = payload.get("errors")
        if errors:
            raise LinearError(self._refusal(errors, response.status_code, name))
        if response.status_code in (401, 403):
            raise LinearError("Linear refused the API key (linear.api_key in config.yaml)")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise LinearError(f"Linear answered HTTP {response.status_code} without data")
        trace(f"Linear: {name} answered")
        return data

    @staticmethod
    def _refusal(errors, status: int, name: str) -> str:
        first = errors[0] if isinstance(errors, list) and errors and isinstance(errors[0], dict) else {}
        extensions = first.get("extensions") if isinstance(first.get("extensions"), dict) else {}
        code = extensions.get("code", "")
        message = extensions.get("userPresentableMessage") or first.get("message") or "no reason given"
        info(f"Linear: {name} refused (HTTP {status}, {code or 'no code'}): {message}")
        if code == "AUTHENTICATION_ERROR" or status == 401:
            return "Linear refused the API key (linear.api_key in config.yaml)"
        if code == "RATELIMITED":
            return "Linear's rate limit for this API key is spent for now; it refills by itself"
        if code == "FORBIDDEN" or status == 403:
            return f"Linear does not allow this with the API key's permissions: {message}"
        return f"Linear refused the request: {message}"
