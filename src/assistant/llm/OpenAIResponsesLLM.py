"""Talks to OpenAI's Responses API with an API key, and is the wire `ChatGPTPlanLLM` speaks to a plan's address.

The backend of `cloud_backend: openai` (docs/plans/SUBSCRIPTIONS_PLAN.md). `ChatGPTLLM` — chat
completions — stays what Grok, OpenRouter and the local OpenAI-compatible servers are built on;
this is the wire OpenAI's own current models are served on, and the only one a ChatGPT plan's
login opens. A credential differs in the address, the headers and whether the tokens are billed,
which is all a subclass states (`_url`, `_headers`, `PLAN`).

What the cache needs (measured 2026-12-14, the plan's "What the ChatGPT spike found"): OpenAI
caches by prefix and has no breakpoints, and a Keep-sized prompt sent as `instructions` was read
back 13% on a growing history where the same prompt as a `developer` message at the head of
`input` was read 99%. So the system prompt goes there — the part in front of the last
CACHE_BREAKPOINT_MARKER first, the volatile rest as a message of its own — under a
`prompt_cache_key` that stays the same for the install and the model. (The plan's address
keys its cache by the `session_id` header instead, and reads nothing without it.)

Every request is streamed on the wire: the plan's address answers nothing else, and a blocking
call collects the stream. The history is sent as text — reasoning items are never sent back —
so nothing is stored at OpenAI (`store: false`)."""
import json
import threading
import time
import uuid
from dataclasses import replace
from typing import Generator, Iterator, Optional

import httpx

from common.ConfigManager import config
from common.logging import error, info, trace
from common.Paths import CACHE_DIR
from common.RequestKilledException import RequestKilledException
from .AbstractLLM import AbstractLLM, LLMRefusalError, LLMUnavailable, Thinking, note_thinking
from .CancellableConnection import CancellableConnection
from .ChatGPTLLM import ChatGPTLLM
from .LLMUsage import LLMUsage

INSTALL_ID_PATH = CACHE_DIR / "openai_cache_id"
_install_id_lock = threading.Lock()
_install_id: Optional[str] = None


def install_id() -> str:
    """A random id of this install's own, made once: what OpenAI's prompt cache is keyed by.
    It names nobody — it is no account's and not the telemetry's."""
    global _install_id
    with _install_id_lock:
        if _install_id is None:
            try:
                _install_id = INSTALL_ID_PATH.read_text().strip() or None
            except OSError:
                _install_id = None
            if _install_id is None:
                _install_id = uuid.uuid4().hex
                try:
                    INSTALL_ID_PATH.parent.mkdir(parents=True, exist_ok=True)
                    INSTALL_ID_PATH.write_text(_install_id)
                    info("OpenAI cache: made this install's cache id")
                except OSError as e:
                    error(f"OpenAI cache: the cache id could not be kept ({e}) — it lasts until the restart")
        return _install_id


class OpenAIStatusError(Exception):
    """An answer with an error status, or an error event of an open stream. `status_code` and
    `body` are what `api_error_message` reads the server's own words from."""

    def __init__(self, status_code: int, body, message: str = ""):
        self.status_code = status_code
        self.body = body if isinstance(body, dict) else {"error": {"message": str(body)[:300]}}
        detail = self.body.get("error") if isinstance(self.body.get("error"), dict) else {}
        self.kind = str(detail.get("type") or "")
        self.code = str(detail.get("code") or "")
        super().__init__(message or detail.get("message") or f"HTTP {status_code}")

    def is_(self, *names: str) -> bool:
        """Whether the error's type or its code is one of `names` — OpenAI says which error it
        is in either field, depending on the address and on whether the stream was open."""
        return self.kind in names or self.code in names


class Outage:
    """What one route knows about being refused, shared by every instance on it.

    `credits`: the account has nothing left to pay with (an API key out of quota) or the
    plan's limit is reached — every request is refused until `until`, or until a probe or a
    user's own request finds it lifted: one such request is let through every
    `RECHECK_SECONDS`, so a chat is never locked out by a reading that went stale. `rate`: too
    many requests at once — background work backs off, a user's request still goes out."""

    RECHECK_SECONDS = 60
    RATE_BACKOFF_SECONDS = 30
    RATE_BACKOFF_MAX_SECONDS = 600

    def __init__(self):
        self.lock = threading.Lock()
        self.kind: Optional[str] = None
        self.until: Optional[float] = None      # epoch seconds; None: until a request goes through
        self.reason = ""
        self.backoff = self.RATE_BACKOFF_SECONDS
        self.recheck_at = 0.0

    def active(self, background: bool, now: Optional[float] = None) -> Optional[str]:
        now = time.time() if now is None else now
        with self.lock:
            if self.kind is None or (self.until is not None and now >= self.until):
                return None
            if background:
                return self.reason
            if self.kind == "rate":
                return None
            if now >= self.recheck_at:
                self.recheck_at = now + self.RECHECK_SECONDS
                trace("OpenAI: refused for a limit — letting this request through to see whether it still holds")
                return None
            return self.reason

    def refuse(self, reason: str, until: Optional[float], now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            first = self.kind != "credits"
            self.kind, self.until, self.reason = "credits", until, reason
            self.recheck_at = now + self.RECHECK_SECONDS
        if first:
            error(f"OpenAI: {reason}")

    def slow_down(self, model: str, now: Optional[float] = None) -> str:
        now = time.time() if now is None else now
        with self.lock:
            if self.kind == "rate" and self.until is not None and now < self.until:
                return self.reason
            wait, self.backoff = self.backoff, min(self.backoff * 2, self.RATE_BACKOFF_MAX_SECONDS)
            self.kind, self.until = "rate", now + wait
            self.reason = f"{model}: rate limited by OpenAI (429) — background requests wait {wait:.0f}s"
            info(f"OpenAI: {self.reason}")
            return self.reason

    def clear(self) -> None:
        with self.lock:
            if self.kind is not None:
                info(f"OpenAI: takes requests again (was: {self.reason})")
            self.kind, self.until, self.reason = None, None, ""
            self.backoff, self.recheck_at = self.RATE_BACKOFF_SECONDS, 0.0

    @property
    def out_of_credits(self) -> bool:
        with self.lock:
            return self.kind == "credits" and self.until is None


class OpenAIResponsesLLM(AbstractLLM):
    """Talks to OpenAI's Responses API with an API key, and is the wire `ChatGPTPlanLLM` speaks
    to a plan's address (see the module docstring)."""

    URL = "https://api.openai.com/v1/responses"
    PLAN = False                    # True: the tokens draw on a subscription's limits, nobody is billed
    SESSION_HEADERS = False         # True: the address reads its cache by the session headers too
    INSTRUCTIONS = "You are Keep. The developer messages are your instructions."
    # Reasoning effort per `Thinking`. A conversation turn is medium: the models reason on
    # their own at any effort, and high doubles a turn's wait. An image call (a photo to
    # describe, thousands on a first run) is low.
    EFFORT = {Thinking.NORMAL: "medium", Thinking.MORE: "high", Thinking.FULL: "high"}
    IMAGE_EFFORT = "low"
    RETRY_DELAYS = [0.5, 1.5, 3]
    TIMEOUT = httpx.Timeout(900, connect=10)
    # $ per million tokens: input, cached input, output (OpenAI's model pages, 2026-12-14; the
    # rates under 272K input tokens, which every request of Keep's is). A cache write is 1.25x
    # input for the 30-minute lifetime and 2.5x for the 12-hour one. A model not listed logs
    # its tokens without a cost.
    PRICES = {
        'gpt-6.3-astra': (8.0, 0.40, 40.0),
        'gpt-6.1-terra': (1.0, 0.05, 5.0),
        'gpt-6-luna': (0.10, 0.01, 0.50),
    }
    CACHE_WRITE_30M, CACHE_WRITE_12H = 1.25, 2.5
    _outage = Outage()

    def __init__(self, model: str = "gpt-6.3-astra"):
        self.model = model
        self.client = None
        self._connection = CancellableConnection()
        self._streaming = None
        self._cancelled = False
        self._last_stop_reason = None
        self._thinking = ""
        self._usage = LLMUsage(plan=self.PLAN)

    # --- who this is ---

    def name(self) -> str:
        return f"GPT ({self.model})"

    def provider(self) -> str:
        return "OpenAI"

    def display_model(self) -> str:
        """"Astra" from gpt-6.3-astra — the family, spoken."""
        return self.model.rsplit("-", 1)[-1].capitalize()

    @property
    def api_key(self) -> Optional[str]:
        """Read at every use so a key stored at runtime reaches the next request."""
        return config.get_api_key("openai")

    def api_key_name(self) -> Optional[str]:
        return "api_keys.openai"

    def missing_api_key(self) -> Optional[str]:
        return None if self.api_key else self.api_key_name()

    def supports_native_thinking(self) -> bool:
        return True

    def handles_thinking_internally(self) -> bool:
        return True

    def prefers_prepended_user_query(self) -> bool:
        """Never: the query at byte 0 would leave the prefix cache nothing to read."""
        return False

    def prefers_byte_prefix_tail(self) -> bool:
        """The cache is by prefix alone, so a round reads exactly as far as the request before
        it and this one agree: the trailing turn goes out as the history renders it afterwards,
        and the next round reads through it. The model reasons on its own, so the tail's
        per-request extras are not missed."""
        return True

    @property
    def last_usage(self) -> LLMUsage:
        usage = replace(self._usage)
        price = self.PRICES.get(self.model)
        if price is not None:
            input_price, cached_price, output_price = price
            # LLMUsage's two write tiers are the provider's shorter and longer one: 30 minutes and 12 hours here
            usage.cost_usd = (usage.input_tokens * input_price + usage.cache_read * cached_price
                              + usage.cache_write_5m * input_price * self.CACHE_WRITE_30M
                              + usage.cache_write_1h * input_price * self.CACHE_WRITE_12H
                              + usage.output_tokens * output_price) / 1_000_000
        return usage

    # --- the credential ---

    def initialize(self):
        self._connection = CancellableConnection()
        self.client = httpx.Client(timeout=self.TIMEOUT, event_hooks=self._connection.event_hooks())

    def _url(self) -> str:
        return self.URL

    def _headers(self, refresh: bool = False) -> dict:
        key = self.api_key
        if not key:
            raise RuntimeError("api_keys.openai is not set")
        return {"Authorization": f"Bearer {key}"}

    def _cache_key(self) -> str:
        return f"keep-{install_id()[:16]}-{self.model}"[:64]

    # --- the request ---

    @staticmethod
    def _text_part(role: str, text: str) -> dict:
        return {"type": "output_text" if role == "assistant" else "input_text", "text": text}

    @classmethod
    def _item(cls, role: str, content) -> Optional[dict]:
        """One of Keep's messages as an input item, None for a turn with nothing in it."""
        if isinstance(content, str):
            parts = [cls._text_part(role, content)] if content.strip() else []
        else:
            parts = []
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type", "text")
                if kind == "text" and (block.get("text") or "").strip():
                    parts.append(cls._text_part(role, block["text"]))
                elif kind == "image" and isinstance(block.get("source"), dict):
                    source = block["source"]
                    parts.append({"type": "input_image",
                                  "image_url": f"data:{source.get('media_type', 'image/jpeg')};base64,{source.get('data', '')}"})
                elif kind == "image_url":
                    url = block.get("image_url")
                    parts.append({"type": "input_image", "image_url": url.get("url") if isinstance(url, dict) else url})
                elif kind in ("input_text", "output_text", "input_image"):
                    parts.append(block)
        return {"type": "message", "role": role, "content": parts} if parts else None

    def _input(self, messages: list[dict]) -> list[dict]:
        """The request's `input`: the system prompt as developer messages — the stable part,
        then the volatile one —, then the turns."""
        items, system_seen = [], False
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if role == "system":
                parts = [content] if system_seen or not isinstance(content, str) else self._split_system(content)
                system_seen = True
                for part in parts:
                    item = self._item("developer", self.strip_cache_markers(part))
                    if item:
                        items.append(item)
            elif role in ("user", "assistant"):
                item = self._item(role, content)
                if item:
                    items.append(item)
                else:
                    trace(f"OpenAI request: an empty {role} turn is left out")
        return items

    @classmethod
    def _split_system(cls, system: str) -> list[str]:
        """[stable, volatile]: what stands in front of the prompt's last cache marker, and the
        rest. A prompt without a marker is one part."""
        head, marker, tail = system.rpartition(cls.CACHE_BREAKPOINT_MARKER)
        if not marker:
            return [system]
        return [part for part in (cls.strip_cache_markers(head).strip(), tail.strip()) if part]

    def _body(self, messages: list[dict], effort: str) -> dict:
        return {"model": self.model, "instructions": self.INSTRUCTIONS, "input": self._input(messages),
                "store": False, "stream": True, "prompt_cache_key": self._cache_key(),
                "reasoning": {"effort": effort, "summary": "auto"}}

    def _request_headers(self, refresh: bool = False) -> dict:
        headers = {**self._headers(refresh), "Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.SESSION_HEADERS:
            headers["session_id"] = headers["x-client-request-id"] = install_id()
        return headers

    # --- refusals ---

    def unavailable(self) -> Optional[str]:
        return self._outage.active(background=True)

    def out_of_credits(self) -> bool:
        return self._outage.out_of_credits

    def probe(self) -> bool:
        """One smallest request: whether the key takes requests again."""
        try:
            self._ensure_ready()
            for _ in self._events({"model": self.model, "instructions": "Reply with OK.", "store": False,
                                   "stream": True, "reasoning": {"effort": "low"},
                                   "input": [self._item("user", "hi")]}, probing=True):
                pass
            return True
        except Exception as e:
            trace(f"OpenAI probe: still refused ({type(e).__name__}: {e})")
            return False

    def _refused(self, e: OpenAIStatusError) -> Optional[LLMUnavailable]:
        """The LLMUnavailable a refusal for money or rate is, None for any other error."""
        if e.status_code == 402 or e.is_("insufficient_quota"):
            reason = f"{self.model}: the OpenAI account is out of credits — every request fails until it is topped up"
            self._outage.refuse(reason, None)
            return LLMUnavailable(reason)
        if e.status_code == 429:
            return LLMUnavailable(self._outage.slow_down(self.model))
        return None

    def _hold(self, background: bool) -> Optional[str]:
        """A reason of the route's own for a request not to go out; none on an API key."""
        return None

    def _note_answer(self, response: httpx.Response) -> None:
        """An answer's headers, for a route that reads its limits from them."""

    # --- the wire ---

    def _ensure_ready(self):
        if not self.client:
            self.initialize()

    # What an error event of an open stream names when it is a limit, and when it is the
    # server's own trouble; anything else is the request's fault and is not asked again.
    STREAM_LIMITS = ("insufficient_quota", "rate_limit_exceeded", "usage_limit_reached", "usage_not_included")
    STREAM_SERVER_ERRORS = ("server_error", "internal_error", "internal_server_error", "api_error", "overloaded",
                            "overloaded_error", "server_is_overloaded", "service_unavailable", "timeout")
    TERMINAL = ("response.completed", "response.incomplete")
    RESTART = "keep.restart"        # an event of our own: the request is asked again, forget what came so far

    def _events(self, body: dict, background: bool = False, probing: bool = False) -> Iterator[dict]:
        """The events of one request, the refusals turned into what the callers know. A server
        error, a dropped connection or a stream that ends without its final event is asked
        again while no text has gone out — a RESTART event tells the reader to forget the
        attempt before it."""
        reason = None if probing else (self._outage.active(background) or self._hold(background))
        if reason:
            raise LLMUnavailable(reason)
        refreshed, force, attempt, attempts = False, False, 1, len(self.RETRY_DELAYS) + 1
        while True:
            delay = self.RETRY_DELAYS[attempt - 1] if attempt < attempts else None
            output = False
            stream, force = self._post(body, refresh=force), False     # a refused token is refreshed for one attempt
            try:
                for event in stream:
                    output = output or (event.get("type") == "response.output_text.delta" and bool(event.get("delta")))
                    yield event
                self._outage.clear()
                self._answered()
                return
            except OpenAIStatusError as e:
                if e.status_code == 401 and not refreshed and self.PLAN:
                    info("OpenAI: the address refused the token — refreshing it and asking once more")
                    refreshed = force = True
                    continue
                unavailable = self._refused(e)
                if unavailable is not None:
                    raise unavailable from e
                if e.status_code < 500 or output or delay is None:
                    raise
                info(f"OpenAI server error (attempt {attempt}/{attempts}, status={e.status_code}), retrying in {delay}s...")
            except httpx.TransportError as e:
                if self._connection.is_cut:
                    info(f"OpenAI request ended by the kill ({type(e).__name__}) - nothing more is generated or read.")
                    raise RequestKilledException() from e
                if output or delay is None:
                    raise
                info(f"OpenAI request dropped before any text ({type(e).__name__}, attempt {attempt}/{attempts}), "
                     f"retrying in {delay}s...")
            time.sleep(delay)
            if self._cancelled:
                info("OpenAI request was cancelled while it waited to ask again - not re-sending.")
                raise RequestKilledException()
            attempt += 1
            yield {"type": self.RESTART}

    def _answered(self) -> None:
        """A request went through: what a route remembers of this model being refused is over."""

    def _post(self, body: dict, refresh: bool = False) -> Iterator[dict]:
        """One request's events. An error event is raised as the status error it would have
        been as an answer, and a stream that ends without its final event as a dropped
        connection — so neither is taken for a reply."""
        with self.client.stream("POST", self._url(), json=body, headers=self._request_headers(refresh)) as response:
            self._note_answer(response)
            if response.status_code != 200:
                response.read()
                try:
                    payload = response.json()
                except ValueError:
                    payload = response.text
                trace(f"OpenAI answered {response.status_code}")
                raise OpenAIStatusError(response.status_code, payload)
            ended = False
            for line in self._lines(response):
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type", "")
                if kind in ("response.failed", "error"):
                    raise self._stream_error(event)
                ended = ended or kind in self.TERMINAL
                yield event
            if not ended:
                trace("OpenAI stream ended without its final event")
                raise httpx.RemoteProtocolError("the stream ended without its final event")

    @staticmethod
    def _lines(response) -> Iterator[str]:
        """The lines of an event stream, split at line feeds alone. httpx's own `iter_lines`
        also splits at U+2028, U+2029 and U+0085, which JSON may carry raw inside a string:
        a reply with one would lose that event, and the final one."""
        pending = b""
        for chunk in response.iter_bytes():
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                yield line.rstrip(b"\r").decode("utf-8", "replace")
        if pending:
            yield pending.rstrip(b"\r").decode("utf-8", "replace")

    def _stream_error(self, event: dict) -> OpenAIStatusError:
        """An error event of an open stream as a status error: a limit as the 429, the server's
        own trouble as the 500 and anything else as the 400 it would have been as an answer."""
        failure = (event.get("response") or {}).get("error") or event.get("error") or event
        e = OpenAIStatusError(200, {"error": failure if isinstance(failure, dict) else {"message": str(failure)}})
        if e.is_(*self.STREAM_LIMITS):
            e.status_code = 429
        elif e.is_(*self.STREAM_SERVER_ERRORS) or not (e.code or e.kind not in ("", "error")):
            e.status_code = 500
        else:
            e.status_code = 400
        trace(f"OpenAI stream carried an error event ({e.code or e.kind or 'unnamed'}), read as {e.status_code}")
        return e

    def _stream(self, messages: list[dict], body: dict, background: bool = False) -> Generator[str, None, None]:
        """One completion: yield the text as it comes; the thinking, the usage and why it ended
        are kept on the instance when the stream is through."""
        summary: list[str] = []
        refusal: list[str] = []
        produced = False
        self._last_stop_reason = None
        self._thinking = ""
        try:
            for event in self._events(body, background=background):
                kind = event.get("type", "")
                if kind == "response.output_text.delta":
                    delta = event.get("delta") or ""
                    produced = produced or bool(delta.strip())
                    yield delta
                elif kind == "response.reasoning_summary_text.delta":
                    summary.append(event.get("delta") or "")
                elif kind == "response.reasoning_summary_part.added" and summary:
                    summary.append("\n\n")
                elif kind == "response.refusal.delta":
                    refusal.append(event.get("delta") or "")
                elif kind in self.TERMINAL:
                    self._finish(messages, event.get("response") or {}, kind)
                elif kind == self.RESTART:
                    summary.clear()
                    refusal.clear()
        finally:
            self._thinking = "".join(summary).strip()
            if self._thinking:
                trace(f"OpenAI thinking:\n{self._thinking}")
            else:
                trace("OpenAI replied without a thinking summary")
        if refusal and not produced:
            info("OpenAI refused the request (a refusal and no text) - raising LLMRefusalError.")
            self._last_stop_reason = "refusal"
            raise LLMRefusalError(f"{self.model} refused the request: {''.join(refusal).strip()[:200]}")
        if not produced:
            info(f"OpenAI stream ended with no text (stop_reason={self._last_stop_reason})")

    def _finish(self, messages: list[dict], response: dict, kind: str) -> None:
        usage = response.get("usage") or {}
        details = usage.get("input_tokens_details") or {}
        prompt = usage.get("input_tokens") or 0
        cached = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        long_lived = (details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens") or 0
        output = usage.get("output_tokens") or 0
        if all(isinstance(n, int) for n in (prompt, cached, written, long_lived, output)):
            self._usage.input_tokens += max(0, prompt - cached - written)
            self._usage.cache_read += cached
            self._usage.cache_write_5m += max(0, written - long_lived)
            self._usage.cache_write_1h += min(written, long_lived)
            self._usage.output_tokens += output
            self.record_cache_hit(cached, prompt)
            if prompt > 0:
                self.report_cache_usage(messages, cached, prompt, note="OpenAI caches by prefix, for minutes after its last use")
            trace(f"OpenAI output: {output} tokens")
        if kind == "response.incomplete":
            reason = (response.get("incomplete_details") or {}).get("reason") or "incomplete"
            self._last_stop_reason = "max_tokens" if reason == "max_output_tokens" else reason
            info(f"OpenAI ended the reply early ({reason})")
        else:
            self._last_stop_reason = "end_turn"

    # --- the contract ---

    def cancel(self):
        """Ends the call in flight: the connection is hung up, so the generation stops with
        it, and a request that was waiting to be asked again is not sent."""
        self._cancelled = True
        if self._streaming is None:
            trace("OpenAI cancel: no streaming call in flight, nothing to hang up")
            return
        info(f"OpenAI request cancelled: hung up on {self._connection.cut()} connection(s).")

    def _guarded(self, stream: Generator[str, None, None]) -> Generator[str, None, None]:
        """A call's stream with the connection given back when it ends, however it ends."""
        self._connection.reset()
        self._streaming = token = object()
        try:
            yield from stream
        finally:
            if self._streaming is token:
                self._streaming = None
                self._connection.reset()

    def create_streaming_completion(self, messages: list[dict], thinking: Thinking | bool = Thinking.NORMAL,
                                    volatile_tail: int = 0, follow_up: bool = False) -> Generator[str, None, None]:
        self._ensure_initialized()
        self._cancelled = False
        self._usage = LLMUsage(plan=self.PLAN)
        body = self._body(messages, self.EFFORT[Thinking.of(thinking)])
        yield from self._guarded(self._stream(messages, body))

    def create_completion(self, messages: list[dict], thinking: Thinking | bool = Thinking.NORMAL, volatile_tail: int = 0,
                          follow_up: bool = False) -> str:
        self._ensure_initialized()
        self._cancelled = False
        self._usage = LLMUsage(plan=self.PLAN)
        body = self._body(messages, self.EFFORT[Thinking.of(thinking)])
        text = "".join(self._guarded(self._stream(messages, body)))
        note_thinking(self._thinking)
        return text

    def create_completion_with_images(self, messages: list[dict], images: list, background: bool = False) -> str:
        self._ensure_initialized()
        self._cancelled = False
        self._usage = LLMUsage(plan=self.PLAN)
        messages = self._with_images(messages, images)
        body = self._body(messages, self.IMAGE_EFFORT)
        text = "".join(self._guarded(self._stream(messages, body, background=background)))
        note_thinking(self._thinking)
        return text

    @staticmethod
    def _with_images(messages: list[dict], images: list) -> list[dict]:
        """`messages` with the images in front of the text of the last user turn."""
        index = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), None)
        if index is None or not images:
            return messages
        content = messages[index].get("content")
        text = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        pictures = [{"type": "image_url", "image_url": ChatGPTLLM._process_image(image)} for image in images]
        return messages[:index] + [{"role": "user", "content": pictures + text}] + messages[index + 1:]
