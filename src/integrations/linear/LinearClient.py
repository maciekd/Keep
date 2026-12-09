"""The transport to Linear's GraphQL API: one authenticated POST per document, every failure a `LinearError`.

Linear has one endpoint. A personal API key goes bare in the `Authorization` header (an OAuth
token would carry `Bearer`), and is in no URL, log line or error. Linear answers a refused
request with an `errors` list whatever the HTTP status: `extensions.code` tells the refused key
(`AUTHENTICATION_ERROR`) and the spent rate limit (`RATELIMITED`) from the rest, and
`extensions.userPresentableMessage` is the sentence meant for a person.

A file is not GraphQL (https://linear.app/developers/how-to-upload-a-file-to-linear and
/file-storage-authentication): `fileUpload` hands out a signed address the bytes are PUT to —
the address is its own authorization, so the key is not sent there — and a stored file is read
from `UPLOAD_HOST` with the Authorization header the API takes. That host is the only address
beside the API the key ever goes to (`is_asset`): the address of a file comes out of an issue's
text, which anybody who can write to the workspace chooses."""
import re
from typing import Optional
from urllib.parse import urlsplit

import requests

from common.logging import info, trace

API_URL = "https://api.linear.app/graphql"
UPLOAD_HOST = "uploads.linear.app"
TIMEOUT = 20
FILE_TIMEOUT = 60
# What Linear's upload guide sends with the bytes, beside the headers `fileUpload` hands out.
UPLOAD_CACHE_CONTROL = "public, max-age=31536000"
_CHUNK = 64 * 1024
_OPERATION_RE = re.compile(r"\b(?:query|mutation)\s+(\w+)")


class LinearError(Exception):
    """A Linear call that did not work; the text is for the LLM."""


def is_asset(url: str) -> bool:
    """Whether the address is a file in Linear's own storage — the one place a file is fetched from."""
    try:
        parts = urlsplit(str(url or "").strip())
        return parts.scheme == "https" and parts.hostname == UPLOAD_HOST and parts.port in (None, 443)
    except ValueError:
        return False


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

    def upload(self, url: str, data: bytes, content_type: str, headers: Optional[dict] = None) -> None:
        """The bytes PUT to the signed address `fileUpload` handed out, with the headers it named."""
        sent = {"Content-Type": content_type, "Cache-Control": UPLOAD_CACHE_CONTROL, **(headers or {})}
        try:
            response = requests.put(url, data=data, headers=sent, timeout=FILE_TIMEOUT)
        except requests.Timeout:
            raise LinearError("Linear's file storage did not answer in time")
        except requests.RequestException as e:
            raise LinearError(f"Could not reach Linear's file storage ({type(e).__name__})")
        if not response.ok:
            info(f"Linear: an upload of {len(data)} bytes was refused (HTTP {response.status_code})")
            raise LinearError(f"Linear's file storage refused the upload (HTTP {response.status_code})")
        trace(f"Linear: uploaded {len(data)} bytes ({content_type})")

    def asset(self, url: str, limit: int) -> tuple[bytes, str]:
        """A stored file's bytes and content type, read with the API key — from `UPLOAD_HOST`
        alone, and given up at `limit` bytes. requests drops the Authorization header when a
        redirect leaves the host, so the key stays with Linear wherever the bytes come from."""
        if not is_asset(url):
            raise LinearError("Not a file in Linear's storage")
        if not self._api_key:
            raise LinearError("No Linear API key is set (linear.api_key in config.yaml)")
        try:
            with requests.get(url, headers={"Authorization": self._api_key}, timeout=FILE_TIMEOUT, stream=True) as response:
                if not response.ok:
                    raise LinearError(f"Linear's file storage answered HTTP {response.status_code}")
                data = bytearray()
                for chunk in response.iter_content(_CHUNK):
                    data += chunk
                    if len(data) > limit:
                        raise LinearError(f"The file is larger than {limit // (1024 * 1024)} MB")
                trace(f"Linear: read a stored file of {len(data)} bytes")
                return bytes(data), str(response.headers.get("Content-Type") or "").split(";")[0].strip()
        except requests.Timeout:
            raise LinearError("Linear's file storage did not answer in time")
        except requests.RequestException as e:
            raise LinearError(f"Could not reach Linear's file storage ({type(e).__name__})")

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
