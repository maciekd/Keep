"""Signs Keep in to a ChatGPT plan with OpenAI's device code and keeps the login's tokens fresh.

The route of `cloud_backend: chatgpt_plan` (docs/plans/SUBSCRIPTIONS_PLAN.md): the sign-in the
Codex CLI, OpenClaw and Hermes use — a code the owner types at auth.openai.com, nothing to
install and no browser on the server — and the address it opens, `chatgpt.com/backend-api/codex`,
whose requests draw on the plan's own limits. The server (`assistant/llm/ChatGPTPlanLLM`, the
`chatgpt_login` command, `assistant/PlanUsage`) and the installer (`common/install`) both sign
in through here, so the module reads no config.yaml and imports nothing of the assistant.

The tokens live in `cache/oauth/chatgpt.json`, owner-only. The access token is refreshed a few
minutes before it expires; a refresh token is spent by its use, so the new pair is written
before it is handed out, and a lock keeps two threads, and a file lock two processes, from
spending the same one. No token, code verifier, device code or account id is ever part of a
log line or an error's text."""
import base64
import fcntl
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

from common import PrivateFile
from common.logging import error, info, trace
from common.Paths import CACHE_DIR

ISSUER = "https://auth.openai.com"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"     # the Codex client's: the one this address signs in
VERIFY_URL = f"{ISSUER}/codex/device"
REDIRECT_URI = f"{ISSUER}/deviceauth/callback"
CODEX_BASE = "https://chatgpt.com/backend-api/codex"
USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
TOKEN_PATH = CACHE_DIR / "oauth" / "chatgpt.json"
AUTH_CLAIM = "https://api.openai.com/auth"
ORIGINATOR = "keep"
CODE_LIFETIME_SECONDS = 15 * 60
REFRESH_MARGIN_SECONDS = 5 * 60
TIMEOUT = 30
REFRESH_TIMEOUT = 10                           # a refresh holds the lock every tier's request passes
REFRESH_RETRY_SECONDS = 30                     # after a refresh that failed while the old token still works
# What a token request answers when the refresh token is spent or revoked: only a new sign-in helps.
DEAD_GRANTS = ("invalid_grant", "invalid_token", "refresh_token_reused", "refresh_token_expired",
               "refresh_token_invalidated")
PROOF_MODEL = "gpt-6.3-astra"
PERSONAL_FIELDS = ("email", "user_id", "account_id")
PENDING = (403, 404)                           # what a poll answers until the code is typed

_lock = threading.RLock()
_refresh_retry_at = 0.0


class LoginError(Exception):
    """A sign-in step that failed, in words fit for the owner."""


class NotSignedIn(LoginError):
    """There is no login, or it was revoked: only a new sign-in helps."""


@dataclass(frozen=True)
class DeviceCode:
    user_code: str            # what the owner types
    device_auth_id: str
    interval: float           # seconds between two polls
    expires_at: float         # epoch seconds
    url: str = VERIFY_URL

    @property
    def instructions(self) -> str:
        return f"open {self.url} and enter the code {self.user_code}"


def user_agent() -> str:
    """How Keep names itself to OpenAI."""
    from common import Version   # git is asked once, and not by a module that only signs in
    return f"Keep/{Version.version()}"


def _server_message(response) -> str:
    """A failed answer's own words, cut short — the bodies of these addresses carry no token."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    detail = body.get("error") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("code") or detail.get("type")
    if not detail and isinstance(body, dict):
        detail = body.get("error_description") or body.get("message") or body.get("detail")
    return f"HTTP {response.status_code}" + (f": {str(detail)[:200]}" if detail else "")


# --- the sign-in ---

def begin() -> DeviceCode:
    """Ask OpenAI for a device code: what `wait` (or `poll`) then waits to see typed."""
    try:
        response = requests.post(f"{ISSUER}/api/accounts/deviceauth/usercode", json={"client_id": CLIENT_ID},
                                 timeout=TIMEOUT)
    except requests.RequestException as e:
        raise LoginError(f"OpenAI's sign-in could not be reached ({type(e).__name__})") from e
    if response.status_code != 200:
        info(f"ChatGPT login: the device code request was refused ({response.status_code})")
        raise LoginError(f"OpenAI refused to start a sign-in ({_server_message(response)})")
    device = response.json()
    try:
        interval = max(3.0, float(device.get("interval") or 5))
    except (TypeError, ValueError):
        interval = 5.0
    info("ChatGPT login: device code issued, waiting for it to be typed")
    return DeviceCode(str(device["user_code"]), str(device["device_auth_id"]), interval,
                      time.time() + CODE_LIFETIME_SECONDS)


def poll(code: DeviceCode) -> bool:
    """One look at whether the code was typed: True once it was — the tokens are then kept —
    False while OpenAI is still waiting."""
    try:
        response = requests.post(f"{ISSUER}/api/accounts/deviceauth/token",
                                 json={"device_auth_id": code.device_auth_id, "user_code": code.user_code},
                                 timeout=TIMEOUT)
    except requests.RequestException as e:
        trace(f"ChatGPT login: a poll did not get through ({type(e).__name__}), the next one asks again")
        return False
    if response.status_code in PENDING:
        return False
    if response.status_code == 429 or response.status_code >= 500:
        trace(f"ChatGPT login: a poll was answered {response.status_code}, the next one asks again")
        return False
    if response.status_code != 200:
        info(f"ChatGPT login: the poll was refused ({response.status_code})")
        raise LoginError(f"OpenAI ended the sign-in ({_server_message(response)})")
    grant = response.json()
    try:
        token = requests.post(f"{ISSUER}/oauth/token", timeout=TIMEOUT, data={
            "grant_type": "authorization_code", "code": grant["authorization_code"], "redirect_uri": REDIRECT_URI,
            "client_id": CLIENT_ID, "code_verifier": grant["code_verifier"]})
    except requests.RequestException as e:
        raise LoginError(f"OpenAI's sign-in could not be reached ({type(e).__name__})") from e
    if token.status_code != 200:
        info(f"ChatGPT login: the token exchange was refused ({token.status_code})")
        raise LoginError(f"OpenAI refused the sign-in ({_server_message(token)})")
    _keep(token.json(), None)
    info(f"ChatGPT login: signed in, plan {plan() or 'unknown'}")
    return True


def wait(code: DeviceCode, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.time, stop: Optional[Callable[[], bool]] = None) -> bool:
    """Block until the code is typed: True. Raises `LoginError` when it expires first or
    OpenAI ends the sign-in. `stop` is asked before every poll and ends the wait with False —
    a caller whose sign-in was replaced by a newer one."""
    while clock() < code.expires_at:
        sleep(code.interval)
        if stop is not None and stop():
            trace("ChatGPT login: the wait was called off")
            return False
        if poll(code):
            return True
    info("ChatGPT login: the code expired before it was typed")
    raise LoginError("the code expired before it was entered")


def log_out() -> bool:
    """Forget the login. True when there was one."""
    with _lock:
        there = TOKEN_PATH.exists()
        TOKEN_PATH.unlink(missing_ok=True)
    info("ChatGPT login: the tokens are deleted" if there else "ChatGPT login: no tokens to delete")
    return there


# --- the tokens ---

def _read() -> Optional[dict]:
    try:
        tokens = json.loads(TOKEN_PATH.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        error(f"ChatGPT login: {TOKEN_PATH.name} is unreadable ({type(e).__name__}) — treated as not signed in")
        return None
    return tokens if isinstance(tokens, dict) and tokens.get("access_token") else None


def _keep(answer: dict, old: Optional[dict]) -> dict:
    """Write the tokens of a token answer; a refresh that names no new refresh token keeps the old."""
    tokens = {"access_token": answer.get("access_token") or "",
              "refresh_token": answer.get("refresh_token") or (old or {}).get("refresh_token") or ""}
    if not tokens["access_token"]:
        raise LoginError("OpenAI's answer held no access token")
    with _lock:
        TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        PrivateFile.write(TOKEN_PATH, json.dumps(tokens))
    return tokens


def claims(access_token: str) -> dict:
    """The claims of an access token, {} for anything that is not a JWT."""
    try:
        part = access_token.split(".")[1]
        decoded = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        return decoded if isinstance(decoded, dict) else {}
    except (IndexError, ValueError, AttributeError):
        return {}


def _auth_claims(tokens: Optional[dict]) -> dict:
    auth = claims((tokens or {}).get("access_token", "")).get(AUTH_CLAIM)
    return auth if isinstance(auth, dict) else {}


def signed_in() -> bool:
    return _read() is not None


def plan() -> Optional[str]:
    """The plan the login is on as OpenAI names it ("plus", "pro", "team"), None when unknown."""
    return _auth_claims(_read()).get("chatgpt_plan_type") or None


def account_id() -> Optional[str]:
    return _auth_claims(_read()).get("chatgpt_account_id") or None


def access_token(force_refresh: bool = False, now: Optional[float] = None, refused: Optional[str] = None) -> str:
    """A token that is good for the coming request, refreshed first when it is about to
    expire — or, with `force_refresh`, when the address has just refused it: `refused` is the
    token it refused, and when the file holds another by now (a thread or a process was
    faster) that one is handed out and no refresh token is spent.

    A refresh is one request at a time, in this process (`_lock`) and across processes on
    the checkout (`_file_lock`): a refresh token is spent by its use, so two refreshes of
    the same one would end the login. Inside the margin the old token still works, so a
    thread that finds a refresh under way goes on with it, and so does one whose refresh
    fails on the network — asked again `REFRESH_RETRY_SECONDS` later."""
    global _refresh_retry_at
    tokens = _read()
    if tokens is None:
        raise NotSignedIn("not signed in to ChatGPT — chatgpt_login")
    now = time.time() if now is None else now
    if not (force_refresh or _due(tokens, now)):
        return tokens["access_token"]
    usable = not force_refresh and not _expired(tokens, now)
    if usable and now < _refresh_retry_at:
        return tokens["access_token"]
    if not _lock.acquire(blocking=not usable):
        trace("ChatGPT login: another thread is refreshing — this request goes on with the token it has")
        return tokens["access_token"]
    try:
        with _file_lock():
            tokens = _read()    # another thread or process may have refreshed, or signed out, meanwhile
            if tokens is None:
                raise NotSignedIn("not signed in to ChatGPT — chatgpt_login")
            if force_refresh and refused and tokens["access_token"] != refused:
                trace("ChatGPT login: the refused token was replaced already — no second refresh")
                return tokens["access_token"]
            if not (force_refresh or _due(tokens, now)):
                return tokens["access_token"]
            if not tokens.get("refresh_token"):
                if not usable:
                    raise NotSignedIn("the ChatGPT sign-in has expired — chatgpt_login")
                return tokens["access_token"]
            trace("ChatGPT login: refreshing the access token"
                  + (" (the address refused it)" if force_refresh else " (it is about to expire)"))
            try:
                return _refresh(tokens)["access_token"]
            except NotSignedIn:
                raise
            except LoginError as e:
                if not usable:
                    raise
                _refresh_retry_at = now + REFRESH_RETRY_SECONDS
                info(f"ChatGPT login: the refresh did not go through ({e}) — the token is good for a while yet, "
                     f"asking again in {REFRESH_RETRY_SECONDS}s")
                return tokens["access_token"]
    finally:
        _lock.release()


def _expiry(tokens: dict) -> Optional[float]:
    expires = claims(tokens["access_token"]).get("exp")
    return float(expires) if isinstance(expires, (int, float)) and not isinstance(expires, bool) else None


def _due(tokens: dict, now: float) -> bool:
    expires = _expiry(tokens)
    return expires is not None and expires - now < REFRESH_MARGIN_SECONDS


def _expired(tokens: dict, now: float) -> bool:
    expires = _expiry(tokens)
    return expires is not None and expires <= now


@contextmanager
def _file_lock():
    """The lock two processes on one checkout share — the server and an installer run, two
    servers of a test — while one of them reads, refreshes and writes the tokens."""
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TOKEN_PATH.with_name(TOKEN_PATH.name + ".lock"), "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _refresh(tokens: dict) -> dict:
    try:
        response = requests.post(f"{ISSUER}/oauth/token", timeout=REFRESH_TIMEOUT, data={
            "grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": CLIENT_ID})
    except requests.RequestException as e:
        raise LoginError(f"OpenAI's sign-in could not be reached to refresh the login ({type(e).__name__})") from e
    if response.status_code == 401 or (response.status_code == 400 and _error_code(response) in DEAD_GRANTS):
        info(f"ChatGPT login: the refresh was refused ({response.status_code}) — the login is no longer valid, "
             "its tokens are deleted")
        TOKEN_PATH.unlink(missing_ok=True)
        raise NotSignedIn("the ChatGPT sign-in is no longer valid — chatgpt_login")
    if response.status_code != 200:
        info(f"ChatGPT login: the refresh failed ({response.status_code})")
        raise LoginError(f"OpenAI did not refresh the login ({_server_message(response)})")
    fresh = _keep(response.json(), tokens)
    info("ChatGPT login: access token refreshed")
    return fresh


def _error_code(response) -> str:
    """The code of a refused token request, "" when the answer names none."""
    try:
        body = response.json()
    except ValueError:
        return ""
    detail = body.get("error") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        detail = detail.get("code") or detail.get("type")
    return str(detail or "")


def headers(force_refresh: bool = False, refused: Optional[str] = None) -> dict:
    """What every request to the Codex address carries (`force_refresh`, `refused`: see `access_token`)."""
    token = access_token(force_refresh, refused=refused)
    out = {"Authorization": f"Bearer {token}", "originator": ORIGINATOR, "User-Agent": user_agent()}
    account = claims(token).get(AUTH_CLAIM)
    if isinstance(account, dict) and account.get("chatgpt_account_id"):
        out["ChatGPT-Account-ID"] = account["chatgpt_account_id"]
    return out


# --- what the login can be asked ---

def _get(url: str) -> Optional[dict]:
    if not signed_in():
        trace("ChatGPT login: not signed in, nothing to ask")
        return None
    try:
        sent = headers()
        response = requests.get(url, headers={**sent, "Accept": "application/json"}, timeout=TIMEOUT)
        if response.status_code == 401:
            again = headers(force_refresh=True, refused=sent["Authorization"].removeprefix("Bearer "))
            response = requests.get(url, headers={**again, "Accept": "application/json"}, timeout=TIMEOUT)
    except (requests.RequestException, LoginError) as e:
        info(f"ChatGPT login: {url.rsplit('/', 1)[-1].split('?')[0]} gave no answer ({type(e).__name__}: {e})")
        return None
    if response.status_code != 200:
        info(f"ChatGPT login: {url.rsplit('/', 1)[-1].split('?')[0]} answered {response.status_code}")
        return None
    try:
        answer = response.json()
    except ValueError:
        return None
    return answer if isinstance(answer, dict) else None


def usage() -> Optional[dict]:
    """The plan's limits as ChatGPT's usage address gives them (`PlanUsage.note_codex_usage`
    reads them), None when not signed in or the address gave no answer. Who the account is —
    the address says that too — is left out: nothing here needs it."""
    answer = _get(USAGE_URL)
    return None if answer is None else {key: value for key, value in answer.items() if key not in PERSONAL_FIELDS}


def models() -> list:
    """The model ids the login may use at the Codex address, [] when it cannot be asked."""
    answer = _get(f"{CODEX_BASE}/models?client_version=1.0.0") or {}
    rows = answer.get("models") or answer.get("data") or []
    return [name for row in rows if isinstance(row, dict) and (name := row.get("slug") or row.get("id"))]


def prove(model: str = PROOF_MODEL) -> None:
    """One smallest request through the Codex address, as proof that the login answers.
    Raises `LoginError` saying why when it does not."""
    body = {"model": model, "instructions": "Reply with the single word OK.", "store": False, "stream": True,
            "reasoning": {"effort": "low"},
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}
    try:
        with requests.post(f"{CODEX_BASE}/responses", json=body, stream=True, timeout=120,
                           headers={**headers(), "Accept": "text/event-stream"}) as response:
            if response.status_code != 200:
                info(f"ChatGPT login: the proof request was refused ({response.status_code})")
                raise LoginError(f"ChatGPT refused the test request ({_server_message(response)})")
            for raw in response.iter_lines():
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                kind = event.get("type", "")
                if kind == "response.completed":
                    info(f"ChatGPT login: {model} answered the proof request")
                    return
                if kind in ("response.failed", "error"):
                    failure = (event.get("response") or {}).get("error") or event
                    raise LoginError(f"ChatGPT failed the test request ({str(failure.get('message') or kind)[:200]})")
    except requests.RequestException as e:
        raise LoginError(f"ChatGPT could not be reached ({type(e).__name__})") from e
    raise LoginError("ChatGPT ended the test request without an answer")
