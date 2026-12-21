"""Runs each completion as one Claude Code process on the owner's Claude plan login."""
import atexit
import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Generator, Iterator

from assistant.PlanUsage import CLAUDE_PLAN, MILLISECONDS_FROM, PlanUsage, reset_words
from common import ClaudeCli
from common.ConfigManager import config
from common.Paths import CACHE_DIR
from common.RequestKilledException import RequestKilledException
from common.logging import error, info, trace

from . import PAID_ON_PLAN_FAMILIES, extra_usage_allowed
from .AbstractLLM import AbstractLLM, LLMUnavailable, Thinking, note_thinking
from .ClaudeLLM import ClaudeLLM
from .LLMUsage import LLMUsage

NOT_INSTALLED = ("Claude Code is not installed on the server, and cloud_backend: claude_plan runs on it. "
                 "Install it (curl -fsSL https://claude.ai/install.sh | bash) and sign in with your Claude plan "
                 "(run `claude` on the server, then /login).")
NOT_LOGGED_IN = ("Claude Code on the server is not signed in, and cloud_backend: claude_plan runs on its login. "
                 "Run `claude` on the server and sign in with your Claude plan (/login).")
NO_PLAN = ("Claude Code on the server is signed in with an API (Console) account, not with a Claude plan, and "
           "cloud_backend: claude_plan runs on a plan's limits. Run `claude` on the server and sign in with your "
           "Claude plan (/login), or set cloud_backend: anthropic to run on an API key.")
EXTRA_USAGE_KEY = "claude_plan.extra_usage"
LOGIN_TOKEN_KEY = "claude_code_oauth_token"     # under api_keys: what `claude setup-token` prints
LOGIN_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"

# Why the route refuses — a block's kind, which says what ends it besides its time.
SETUP = "setup"        # no CLI, no login or no plan
WINDOW = "window"      # a window the reading shows full: a newer reading that shows room ends it
REFUSED = "refused"    # turned away with no window to name: its time alone
PAID = "paid"          # a call drew on paid extra usage: the owner allowing that ends it
# The values of `rateLimitType` for a limit every model shares; any other is one family's own
# (`seven_day_opus`), and its refusal stops that family alone.
SHARED_LIMITS = ("five_hour", "seven_day", "overage")


class _Transient(Exception):
    """Anthropic's side failed the request for now (overloaded, a 5xx): worth sending again."""


@dataclass(frozen=True)
class _Block:
    reason: str
    until: float
    kind: str
    since: float


@dataclass(eq=False)
class _Call:
    """One request's own state. An instance serves many threads at once (the photo indexer's
    thirty), so a kill or a timeout is said of the call it was for and of no other."""
    bulk: bool = False              # a `background` call
    process: object = None          # the child of the attempt in flight
    cancelled: bool = False
    timed_out: bool = False
    thinking: str = ""


class _Slots:
    """How many processes run at once, with room kept for a chat: bulk work (`background`
    calls — the photo indexer queues thirty) holds at most `bulk` of the `total` and stands
    behind every waiting call that is not bulk."""

    def __init__(self, total: int, bulk: int):
        self.total, self.bulk_total = total, bulk
        self.running = self.bulk_running = self.waiting = 0
        self._changed = threading.Condition()

    def _room(self, bulk: bool) -> bool:
        if self.running >= self.total:
            return False
        return not bulk or (self.bulk_running < self.bulk_total and not self.waiting)

    def acquire(self, bulk: bool, gave_up: Callable[[], bool], poll: float) -> bool:
        """Wait for a slot; False when `gave_up` — asked every `poll` seconds — says so first."""
        with self._changed:
            if not self._room(bulk):
                trace(f"Claude Code: {self.running} of {self.total} processes are running"
                      f"{f', {self.bulk_running} of them bulk work' if bulk else ''} — waiting for one to end")
            self.waiting += not bulk
            try:
                while not self._changed.wait_for(lambda: self._room(bulk), poll):
                    if gave_up():
                        return False
                self.running += 1
                self.bulk_running += bulk
                return True
            finally:
                self.waiting -= not bulk
                self._changed.notify_all()     # bulk work stood behind this call

    def release(self, bulk: bool):
        with self._changed:
            self.running -= 1
            self.bulk_running -= bulk
            self._changed.notify_all()


class ClaudeCodeLLM(ClaudeLLM):
    """Claude on a plan's own limits instead of an API key (`cloud_backend: claude_plan`,
    docs/plans/SUBSCRIPTIONS_PLAN.md): one `claude -p` process per completion, with no tools,
    so the process makes exactly one request and its stream is the reply.

    The request is laid out for the prompt cache as `ClaudeLLM` lays it out. The system prompt
    up to its last CACHE_BREAKPOINT_MARKER goes in as the system prompt file, which Claude Code
    caches as one block; the volatile rest leads the first message, so a change there costs the
    history and never the stable part. The history is replayed as frames, with one cache marker
    of our own where `ClaudeLLM` puts its history breakpoint — Claude Code places three itself
    (two in the system prompt, one on a date line behind the query), ours is the fourth and
    last. It never sits on the turn that asks: Claude Code puts a reminder of its own (the
    account's address) in front of that turn and nowhere else, so the turn reads differently
    once it is history, and a marker on it would be a write nobody reads. The process runs in a
    folder that never changes: Claude Code names its working folder in a note behind the first
    message, and a new folder would change the prefix there.

    Cache tiers (measured 2026-12-14, Claude Code 2.1.346): Claude Code writes at the one-hour
    tier, and Anthropic refuses a 5-minute marker in front of a one-hour one, so ours cannot be
    shorter than its date line's. CLAUDE_CODE_PROMPT_CACHE_TTL=5m turns every marker of the
    process to five minutes, and such a call still reads what a one-hour call wrote. So an
    ordinary request runs at one hour throughout — the hourly check reads the system prompt —
    and a follow-up round, a per-request prefix and a prompt without markers run with the
    switch: they read the hour-long prefix and write their own tail for five minutes.

    What the plan route does not have: the batch API (a batched call answers None and the
    caller makes the ordinary one), fast mode, a refusal fallback, an output cap of our own —
    Claude Code sends its 128k cap and answers a reply cut by a lower one by asking three more
    times. Thinking summaries come through CLAUDE_CODE_EXTRA_BODY, which sets the display
    Claude Code leaves empty.

    The plan's limits arrive with every call (`rate_limit_event`) and go to `PlanUsage`. A
    request the plan refuses raises LLMUnavailable, and the route then refuses without a call
    until the window resets or a newer reading shows room — for a limit one model family has
    to itself, that family's requests alone; a refusal that names no reset is asked again
    after REFUSAL_RETRY_SECONDS. Keep spends no paid extra usage unasked: while
    `claude_plan.extra_usage` is not `allow`, a full window refuses before the call, and a call
    Claude Code reports as drawn on extra usage stops the ones after it until it is.

    An instance is used by many threads at once. What belongs to one request is its `_Call`;
    `cancel()` ends every call of the instance — a chat's instance is its own, so that is the
    request being cancelled, and the photo indexer's shared one is cancelled whole.
    `last_usage` and `last_stop_reason` are the last call's, as on `ClaudeLLM`."""

    WORK_DIR = CACHE_DIR / "claude_code"
    SYSTEM_FILE_PREFIX = "system-"
    SYSTEM_FILE_KEEP_SECONDS = 24 * 3600
    MAX_PROCESSES = 3
    MAX_BULK_PROCESSES = 2      # of them for `background` calls: one is always a chat's
    _slots = _Slots(MAX_PROCESSES, MAX_BULK_PROCESSES)
    SLOT_POLL_SECONDS = 0.25
    # A hung process holds a slot and a request thread: ended after this long. Thinking.FULL is
    # the curator's rewrite of the bank, which the API route gives an hour too.
    REQUEST_TIMEOUT = 15 * 60
    FULL_TIMEOUT = 60 * 60
    EXIT_WAIT_SECONDS = 3
    TTL_SWITCH = "CLAUDE_CODE_PROMPT_CACHE_TTL"
    EXTRA_BODY_ENV = "CLAUDE_CODE_EXTRA_BODY"
    # How long a login found good is trusted: the pool builds an LLM per handler and a dialog
    # round initializes its own, so `claude auth status` (0.2 s) is not asked each time.
    LOGIN_CHECK_SECONDS = 600
    # A refusal that names no reset is asked again after this long.
    REFUSAL_RETRY_SECONDS = 15 * 60
    # No window is longer than a week: a reset further off is a misread value, not a reset.
    LONGEST_BLOCK_SECONDS = 8 * 24 * 3600
    # A missing CLI or login is looked for again after this long, so that an install or a
    # sign-in is picked up without a restart and a backlog's workers do not each ask.
    NOT_READY_RETRY_SECONDS = 60
    # The error codes Claude Code gives a failed request (its `assistant` frame's `error`).
    RATE_LIMIT_ERRORS = ("rate_limit",)
    TRANSIENT_ERRORS = ("overloaded", "server_error")
    TRANSIENT_STATUSES = (500, 502, 503, 529)

    _state_lock = threading.Lock()
    _login_checked_at = 0.0
    # Why requests are refused, by whose: "" every model's, a family's name ("opus") its own.
    _refusals: dict[str, _Block] = {}
    # Every child alive, whichever instance started it: ended when the interpreter exits.
    _children: set = set()
    _children_lock = threading.Lock()

    def __init__(self, model: str = "claude-opus-5-6", prompt_cache: bool = True):
        super().__init__(model, prompt_cache=prompt_cache)
        self._calls: set[_Call] = set()     # the requests of this instance in flight
        self._calls_lock = threading.Lock()

    # --- what the backend is ---

    def name(self) -> str:
        return f"Claude Code ({self.model})"

    @property
    def api_key(self) -> str | None:
        return None

    def api_key_name(self) -> str | None:
        return None

    def missing_api_key(self) -> str | None:
        return None

    def refusal_fallback(self) -> AbstractLLM | None:
        """None: the fallback of the API route is an older Opus, which a plan may not carry."""
        return None

    def prefers_prepended_user_query(self) -> bool:
        """The 5-generation families keep the shared prefix on the plan route, Sonnet included:
        a query prepended at byte 0 writes the whole prompt anew for every picture in a chat,
        and here that is drawn from the limits the owner's own use shares."""
        return not self.model.startswith(self.ALWAYS_THINKING_MODEL_PREFIXES)

    def output_cap(self) -> int | None:
        return None

    def _message_cache_index(self, volatile_tail: int = 0, follow_up: bool = False) -> int:
        """`ClaudeLLM`'s, but never the asking turn (see the class docstring): the message
        before it is the last one the next request repeats byte for byte."""
        return min(super()._message_cache_index(volatile_tail, follow_up), -2)

    def create_batched_completion(self, messages: list[dict], thinking: Thinking | bool = Thinking.NORMAL,
                                  max_wait_seconds: float = 3600) -> str | None:
        trace("Claude Code has no batch API — the caller makes the ordinary call")
        return None

    @property
    def last_usage(self) -> LLMUsage:
        usage = ClaudeLLM.last_usage.fget(self)
        usage.plan = True
        return usage

    # --- the login ---

    def initialize(self):
        """Never fails: the check's LLM is initialized while the server starts, and a server
        whose Claude Code is missing or signed out must still come up. Whether the route can
        run is asked when a request is made (`_ensure_ready`), where the chat gets the sentence."""
        self._login_token_into_env()
        binary = ClaudeCli.path()
        if binary is None:
            info("Claude Code: no CLI on this machine — every request will say so until it is installed")
        self.client = binary or "claude"

    @staticmethod
    def _login_token_into_env():
        """`api_keys.claude_code_oauth_token` — the long-lived token of `claude setup-token`, for
        a server nobody signs in on in a browser — is handed to every child as the variable
        Claude Code reads it from, the usage probe's included."""
        token = config.get_api_key(LOGIN_TOKEN_KEY)
        if token and os.environ.get(LOGIN_TOKEN_ENV) != token:
            os.environ[LOGIN_TOKEN_ENV] = token
            info(f"Claude Code: the login is api_keys.{LOGIN_TOKEN_KEY}")

    def _ensure_ready(self):
        """The CLI is on the machine and signed in with a plan, or LLMUnavailable with the
        sentence that says what to do — the request is not failed, it cannot be made yet, so a
        backlog keeps its items. A good login is trusted for LOGIN_CHECK_SECONDS, a bad state is
        asked about again after NOT_READY_RETRY_SECONDS."""
        cls = type(self)
        binary = ClaudeCli.path()
        if binary is None:
            raise self._not_ready(NOT_INSTALLED)
        self.client = binary
        with cls._state_lock:
            if time.time() - cls._login_checked_at < cls.LOGIN_CHECK_SECONDS:
                return
        status = ClaudeCli.auth_status(env=ClaudeCli.plan_env(), cwd=str(cls._work_dir()), binary=binary)
        if status.problem:
            # Not a verdict on the login: the request itself says so if it is gone.
            info(f"Claude Code: the login could not be checked ({status.problem}) — going on")
            return
        if not status.logged_in:
            raise self._not_ready(NOT_LOGGED_IN)
        if not status.plan:
            if not os.environ.get(LOGIN_TOKEN_ENV):
                raise self._not_ready(NO_PLAN)
            # A token of `claude setup-token` is a plan's by its making; what the status says
            # of such a login is not known.
            trace("Claude Code: the status names no plan, and the login is a setup token — going on")
        trace(f"Claude Code: signed in ({status.plan or 'no plan named'})")
        with cls._state_lock:
            cls._login_checked_at = time.time()

    @classmethod
    def _not_ready(cls, reason: str) -> LLMUnavailable:
        cls._block(reason, time.time() + cls.NOT_READY_RETRY_SECONDS, SETUP)
        return LLMUnavailable(reason)

    # --- the limits ---

    @classmethod
    def _block(cls, reason: str, until: float | None, kind: str, scope: str = ""):
        now = time.time()
        if not until or not now < until <= now + cls.LONGEST_BLOCK_SECONDS:
            until = now + cls.REFUSAL_RETRY_SECONDS      # no reset named, or one no window has
        with cls._state_lock:
            cls._refusals[scope] = _Block(reason, until, kind, now)
        info(f"Claude Code: {reason} — no {scope + ' ' if scope else ''}request is sent until "
             f"{reset_words(until, now) or 'later'} ({kind})")

    def _limit_scope(self, limit) -> str:
        """Whose requests a `rateLimitType` stops: "" for every model's, this model's family for
        a limit the family has to itself."""
        if not isinstance(limit, str) or limit in SHARED_LIMITS:
            return ""
        family = limit.rsplit("_", 1)[-1]
        return family if family in self.model.split("-") else ""

    @staticmethod
    def _full_window(now: float):
        """A window of the reading that is full and has not reset, None when every one has room."""
        reading = PlanUsage.shared().reading()
        return next((w for w in (reading.windows if reading else ())
                     if w.full and (w.resets_at is None or w.resets_at > now)), None)

    def unavailable(self) -> str | None:
        """Why no request is sent now: the plan refused one and its window has not reset, a call
        drew on paid extra usage, or — while extra usage is not allowed — the model is one the
        plan bills to usage credits or a window is full.
        A block ends with its time, and before it with what its kind names: the owner allowing
        paid usage (the config is read live), a newer reading with room in every window."""
        cls = type(self)
        now, allowed = time.time(), extra_usage_allowed()
        reading, full = PlanUsage.shared().reading(), self._full_window(now)
        reason, lifted = None, []
        with cls._state_lock:
            for scope, block in list(cls._refusals.items()):
                why = ("its time has passed" if block.until <= now else
                       f"{EXTRA_USAGE_KEY} allows paid usage" if block.kind == PAID and allowed else
                       "a newer reading shows room" if block.kind == WINDOW and reading is not None
                       and reading.read_at >= block.since and full is None else None)
                if why:
                    del cls._refusals[scope]
                    lifted.append(why)
                elif reason is None and (not scope or scope in self.model.split("-")):
                    reason = block.reason
        for why in lifted:
            info(f"Claude Code: {why} — requests are sent again")
        if reason:
            return reason
        if allowed:
            return None
        if any(family in self.model.lower() for family in PAID_ON_PLAN_FAMILIES):
            # `config_set` refuses such a model; a config written before the plan route may name one.
            return f"{self.model} is billed to usage credits on a Claude plan" + self._paid_hint()
        if full is None:
            return None
        return (PlanUsage.shared().refusal(now) or f"{reading.plan}'s limit is reached") + self._paid_hint()

    @staticmethod
    def _paid_hint() -> str:
        return f". Keep spends no paid extra usage unless {EXTRA_USAGE_KEY} is set to allow"

    def out_of_credits(self) -> bool:
        return False

    def probe(self) -> bool:
        """Whether requests go through again, without a model call: the CLI and its login are
        looked at anew, then Claude Code is asked for the limits — `unavailable()` reads them."""
        cls = type(self)
        with cls._state_lock:
            cls._login_checked_at = 0.0
            for scope in [scope for scope, block in cls._refusals.items() if block.kind == SETUP]:
                del cls._refusals[scope]
        try:
            self._ensure_ready()
        except LLMUnavailable as e:
            trace(f"Claude Code probe: still not ready — {e}")
            return False
        PlanUsage.shared().refresh(CLAUDE_PLAN)
        reason = self.unavailable()
        trace(f"Claude Code probe: {reason or 'requests go through'}")
        return reason is None

    def _gate(self, background: bool = False):
        """Raise LLMUnavailable instead of starting a process that would be refused, would draw
        on paid usage nobody allowed, or is background work while a window is nearly full."""
        reason = self.unavailable()
        if reason:
            trace(f"Claude Code: no request sent — {reason}")
            raise LLMUnavailable(reason)
        if background:
            hold = PlanUsage.shared().background_hold()
            if hold:
                trace(f"Claude Code: background request not sent — {hold}")
                raise LLMUnavailable(hold)

    def _note_rate_limit(self, limits: dict):
        """A call's `rate_limit_info`: kept for the Dashboard, and read for paid usage."""
        if not isinstance(limits, dict):
            return
        try:
            PlanUsage.shared().note_claude_event(limits)
        except Exception as e:   # a reading for a screen never costs a reply
            error(f"Claude Code: the plan reading could not be kept ({type(e).__name__}: {e})")
        if (limits.get("isUsingOverage") or limits.get("rateLimitType") == "overage") and not extra_usage_allowed():
            window = self._full_window(time.time())
            self._block("this request drew on your Claude plan's paid extra usage" + self._paid_hint(),
                        _epoch(limits.get("resetsAt")) or (window.resets_at if window else None), PAID,
                        self._limit_scope(limits.get("rateLimitType")))

    def _refused(self, text: str, limits: dict | None) -> LLMUnavailable:
        """The plan turned the request away: say which limit and stop asking until it resets —
        this model's family alone for a limit of its own. Which window it was for is never
        guessed: a refusal that names none and no reset is asked again after
        REFUSAL_RETRY_SECONDS."""
        limits = limits if isinstance(limits, dict) else {}
        scope = self._limit_scope(limits.get("rateLimitType"))
        now = time.time()
        window = None if scope else self._full_window(now)
        reason = ((PlanUsage.shared().refusal(now) if window else None) or " ".join((text or "").split())
                  or "Your Claude plan's limit is reached")
        self._block(reason, _epoch(limits.get("resetsAt")) or (window.resets_at if window else None),
                    WINDOW if window else REFUSED, scope)
        return LLMUnavailable(reason)

    # --- the request ---

    @classmethod
    def _work_dir(cls):
        cls.WORK_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(cls.WORK_DIR, 0o700)   # the system prompt files hold the memory bank
        except OSError as e:
            trace(f"Claude Code: could not make {cls.WORK_DIR} owner-only ({e})")
        return cls.WORK_DIR

    def _split_system(self, system_message: str | None) -> tuple[str, str]:
        """(the part every request repeats, the volatile rest): everything up to the last cache
        marker and what follows it. A prompt without markers is stable whole."""
        if not system_message:
            return "", ""
        if self.CACHE_BREAKPOINT_MARKER not in system_message:
            return system_message.strip(), ""
        segments = [segment.strip() for segment in system_message.split(self.CACHE_BREAKPOINT_MARKER)]
        return "\n\n".join(s for s in segments[:-1] if s), segments[-1]

    def _system_file(self, stable: str) -> str:
        """The file Claude Code reads the system prompt from: named by its content, so a prompt
        that did not change is the same path, written once. Files nobody used for a day go."""
        folder = self._work_dir()
        text = stable or " "    # without a file Claude Code would send its own coding prompt
        path = folder / f"{self.SYSTEM_FILE_PREFIX}{hashlib.sha256(text.encode('utf-8')).hexdigest()[:20]}.md"
        if path.exists():
            os.utime(path)
            return str(path)
        descriptor, temporary = tempfile.mkstemp(dir=folder, prefix=".writing-")
        with os.fdopen(descriptor, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temporary, path)     # mkstemp made it owner-only
        trace(f"Claude Code: system prompt written to {path.name} ({len(text)} chars)")
        cutoff = time.time() - self.SYSTEM_FILE_KEEP_SECONDS
        for old in folder.glob(f"{self.SYSTEM_FILE_PREFIX}*.md"):
            try:
                if old != path and old.stat().st_mtime < cutoff:
                    old.unlink()
            except OSError:
                pass
        return str(path)

    @staticmethod
    def _blocks(content) -> list[dict]:
        if isinstance(content, list):
            return [dict(block) if isinstance(block, dict) else {"type": "text", "text": str(block)} for block in content]
        return [{"type": "text", "text": content or ""}]

    def _frames(self, messages: list[dict], volatile: str, ttl: str) -> list[dict]:
        """The history and the query as the frames Claude Code takes on stdin: every user turn
        but the last is replayed without a query, the last one asks. `messages` are in
        Anthropic's shape, with at most one cache marker of ours, which gets `ttl`."""
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Claude Code answers a user turn: the request must end in one")
        marked = False
        turns = []
        for message in messages:
            blocks = self._blocks(message["content"])
            for block in blocks:
                if "cache_control" in block:
                    if marked:
                        del block["cache_control"]   # one marker is all Claude Code leaves room for: the first stands
                    else:
                        block["cache_control"] = {"type": "ephemeral", "ttl": ttl}
                        marked = True
            turns.append((message["role"], blocks))
        if volatile:
            lead = {"type": "text", "text": volatile}
            if turns[0][0] == "user":
                turns[0][1].insert(0, lead)
            else:
                turns.insert(0, ("user", [lead]))
        frames = [{"type": role, "message": {"role": role, "content": blocks}} for role, blocks in turns]
        for frame in frames[:-1]:
            if frame["type"] == "user":
                frame["shouldQuery"] = False
        frames[-1]["text_not_typed"] = True
        return frames

    def _split_test_suite_tail(self, anthropic_messages: list[dict], system) -> None:
        """The prompt suite's toolkit turn takes the one marker (see `_frames`): the system
        blocks are Claude Code's to mark, so none of ours counts against the split."""
        super()._split_test_suite_tail(anthropic_messages, None)

    def _prefer_suite_marker(self, messages: list[dict]) -> None:
        """Prompt test suite only (TEST_SUITE_CACHED_TAIL, None in production): the one marker
        goes on the toolkit turn's split block and the history's is dropped. Every test sends
        the same history and toolkit result with its own query behind them, so the split
        block is the last thing the tests share — and that turn is the asking one in every
        test's first round, so the reminder Claude Code puts in front of it repeats too
        (measured 2026-12-14: 47% read with the marker on the history, 99.9% with it here)."""
        tail = self.TEST_SUITE_CACHED_TAIL
        if not tail or not self.prompt_cache:
            return
        def is_split(block) -> bool:
            return isinstance(block, dict) and block.get("text") == tail and "cache_control" in block
        if not any(is_split(b) for m in messages if isinstance(m.get("content"), list) for b in m["content"]):
            return
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list) and any("cache_control" in b and not is_split(b) for b in content if isinstance(b, dict)):
                messages[index] = {**message, "content": [
                    {k: v for k, v in b.items() if k != "cache_control"} if isinstance(b, dict) and not is_split(b) else b
                    for b in content]}
        trace("Claude Code cache: test suite — the one marker is on the toolkit turn")

    def _request(self, system_message: str | None, messages: list[dict], short: bool, full: bool,
                 call: _Call) -> dict:
        """What one process is started with: its command line, its frames, its environment."""
        stable, volatile = self._split_system(system_message)
        command = [self.client, *ClaudeCli.PRINT_FLAGS, "--model", self.model, "--include-partial-messages",
                   "--system-prompt-file", self._system_file(stable), "--max-turns", "1"]
        if self.model.startswith(self.EFFORT_MODEL_PREFIXES):
            command += ["--effort", self.EFFORT]
        extra = {}
        if self.model.startswith(self.EFFORT_MODEL_PREFIXES):
            # Claude Code asks for thinking with a display that leaves the blocks empty; the same
            # on every call, as the parameter is part of the cached prompt.
            extra[self.EXTRA_BODY_ENV] = json.dumps({"thinking": self.THINKING_PARAM})
        if short:
            extra[self.TTL_SWITCH] = "5m"
        return {"command": command, "frames": self._frames(messages, volatile, "5m" if short else "1h"),
                "env": ClaudeCli.plan_env(extra), "max_tokens": "Claude Code's own",
                "timeout": self.FULL_TIMEOUT if full else self.REQUEST_TIMEOUT, "call": call}

    def _build_request(self, messages: list[dict], thinking: Thinking | bool, volatile_tail: int,
                       follow_up: bool, call: _Call) -> dict:
        full = Thinking.of(thinking).full
        params = self._build_api_params(messages, thinking, stream=True, volatile_tail=volatile_tail,
                                        follow_up=follow_up)
        system_message, _ = self._convert_messages(messages)
        self._prefer_suite_marker(params["messages"])
        # A marker of ours may not be shorter than the ones Claude Code places behind it, so
        # the tier is the whole process's (see the class docstring). A prompt without markers
        # is a one-off's (the curator, the condenser): nothing reads it an hour on.
        short = (follow_up or self.per_request_prefix or not self.prompt_cache or self.history_cache_ttl == "5m"
                 or self.CACHE_BREAKPOINT_MARKER not in (system_message or ""))
        if short:
            trace("Claude Code cache: this call writes at the 5-minute tier (it reads the hour-long prefix all the same)")
        return self._request(system_message, params["messages"], short, full, call)

    # --- the process ---

    def _acquire_slot(self, call: _Call):
        if not self._slots.acquire(call.bulk, lambda: call.cancelled, self.SLOT_POLL_SECONDS):
            info("Claude Code request cancelled while waiting for a free process slot.")
            raise RequestKilledException()

    @staticmethod
    def _kill(process, why: str):
        """End the process and whatever it started: it leads a session of its own."""
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        trace(f"Claude Code: process {process.pid} ended ({why})")

    @classmethod
    def end_children(cls):
        """End every child still running — registered for the interpreter's exit, since a child
        leads a session of its own and would otherwise write its answer for nobody, and callable
        from a server's stop. It never raises: an exit is not to be held up by it."""
        try:
            held = cls._children_lock.acquire(timeout=1)
            try:
                children = list(cls._children)
            finally:
                if held:
                    cls._children_lock.release()
            for process in children:
                try:
                    cls._kill(process, "the server is stopping")
                except Exception:
                    pass
        except BaseException:
            pass

    def _on_timeout(self, call: _Call, seconds: float):
        process = call.process
        if process is None:
            return      # it ended as the timer fired
        call.timed_out = True
        error(f"Claude Code: no answer after {seconds:.0f}s — ending the process")
        self._kill(process, "timeout")

    def cancel(self):
        """Ends every call of this instance in flight (see the class docstring): the processes
        are killed, so nothing more is generated or drawn from the plan, a call that has not
        started its process starts none, and nothing is sent again."""
        self._cancelled = True
        with self._calls_lock:
            calls = list(self._calls)
            for call in calls:
                call.cancelled = True
            processes = [call.process for call in calls if call.process is not None]
        if not processes:
            trace(f"Claude Code cancel: no process in flight, nothing to end ({len(calls)} call(s) told to start none)")
            return
        for process in processes:
            self._kill(process, "cancelled")
        info(f"Claude Code request cancelled: {len(processes)} process(es) ended.")

    @staticmethod
    def _events(process) -> Iterator[dict]:
        for line in process.stdout:
            if not line.startswith("{"):
                continue
            try:
                yield json.loads(line)
            except ValueError:
                trace(f"Claude Code: a line of the stream is not JSON ({line[:80]!r})")

    def _stream_once(self, params: dict) -> Generator[str, None, None]:
        """One process: replay the history, ask, yield the reply's text as it arrives."""
        call = params["call"]
        self._acquire_slot(call)
        try:
            # Asked again with the slot held: what queued behind a call that was refused or
            # drew on paid usage starts no child of its own to learn the same.
            self._gate(call.bulk)
            yield from self._run_process(params)
        finally:
            self._slots.release(call.bulk)

    def _run_process(self, params: dict) -> Generator[str, None, None]:
        call = params["call"]
        process = timer = stderr = None
        answered = False
        call.timed_out = False
        try:
            stderr = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
            process = subprocess.Popen(params["command"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=stderr, cwd=str(self._work_dir()), env=params["env"], text=True,
                                       encoding="utf-8", errors="replace", start_new_session=True)
            with self._children_lock:
                self._children.add(process)
            with self._calls_lock:
                call.process = process
            if call.cancelled:
                self._kill(process, "cancelled before the request")
            timer = threading.Timer(params["timeout"], self._on_timeout, [call, params["timeout"]])
            timer.daemon = True
            timer.start()
            events = self._events(process)
            try:
                self._replay(process, events, params["frames"])
                yield from self._read_reply(events, call, stderr)
                answered = True
            except BrokenPipeError:
                self._ended_early(call, stderr)
        finally:
            if timer is not None:
                timer.cancel()
            if process is not None:
                if answered:
                    try:
                        process.wait(timeout=self.EXIT_WAIT_SECONDS)   # it ends by itself once its stdin is closed
                    except subprocess.TimeoutExpired:
                        pass
                self._kill(process, "it outlived its answer" if answered else "the reader stopped")
                for pipe in (process.stdin, process.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    error(f"Claude Code: process {process.pid} did not end after the kill")
                with self._calls_lock:
                    call.process = None
                with self._children_lock:
                    self._children.discard(process)
            if stderr is not None:
                stderr.close()

    def _replay(self, process, events: Iterator[dict], frames: list[dict]):
        """Write the frames. Claude Code answers each replayed user turn with a result of no
        turns before it takes the next."""
        for index, frame in enumerate(frames):
            process.stdin.write(json.dumps(frame) + "\n")
            process.stdin.flush()
            if frame.get("shouldQuery") is not False:
                continue
            ack = next((event for event in events if event.get("type") == "result"), None)
            if ack is None:
                raise BrokenPipeError(f"history frame {index} was not taken")
            if ack.get("num_turns") != 0 or ack.get("is_error"):
                raise RuntimeError(f"Claude Code did not take the history (frame {index}: "
                                   f"{str(ack.get('result') or ack.get('subtype'))[:200]})")
        process.stdin.close()

    def _ended_early(self, call: _Call, stderr):
        """The stream ended with no result: a kill of ours, or the process failed."""
        process = call.process
        if call.cancelled:
            info("Claude Code request ended by the kill - nothing more is generated or read.")
            raise RequestKilledException()
        if call.timed_out:
            raise RuntimeError("Claude Code gave no answer in time")
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        stderr.seek(0)
        tail = " ".join(stderr.read()[-400:].split())
        raise RuntimeError(f"Claude Code ended without an answer (exit {process.returncode})" + (f": {tail}" if tail else ""))

    def _read_reply(self, events: Iterator[dict], call: _Call, stderr) -> Generator[str, None, None]:
        """The stream of the one request: text deltas out, usage, thinking and limits kept."""
        first_token_seen = usage_seen = False
        stop_reason = result = failure = rejected = None
        block_types, thoughts = [], []
        thinking = None     # the summary parts of the thinking block being streamed
        self._last_stop_reason = None
        call.thinking = ""
        try:
            for event in events:
                kind = event.get("type")
                if kind == "stream_event":
                    inner = event.get("event") or {}
                    step, delta = inner.get("type"), inner.get("delta") or {}
                    if step == "message_start":
                        usage = (inner.get("message") or {}).get("usage")
                        if isinstance(usage, dict):
                            usage_seen = True
                            self._log_cache_usage(_usage(usage))
                    elif step == "content_block_start":
                        block_types.append((inner.get("content_block") or {}).get("type", "?"))
                        if block_types[-1] == "thinking":
                            thinking = []
                    elif step == "content_block_delta" and delta.get("type") == "text_delta":
                        first_token_seen = True
                        yield delta.get("text", "")
                    elif step == "content_block_delta" and delta.get("type") == "thinking_delta":
                        if thinking is not None:
                            thinking.append(delta.get("thinking") or "")
                    elif step == "content_block_stop" and thinking is not None:
                        thoughts.append("".join(thinking).strip())
                        self._trace_thinking(thoughts[-1])
                        thinking = None
                    elif step == "message_delta":
                        stop_reason = delta.get("stop_reason") or stop_reason
                        if isinstance(inner.get("usage"), dict):
                            self._log_output_tokens(_usage(inner["usage"]))
                elif kind == "assistant":
                    message = event.get("message") or {}
                    code = event.get("error") or message.get("error")
                    if code:
                        text = "\n".join(b.get("text", "") for b in message.get("content") or []
                                         if isinstance(b, dict) and b.get("type") == "text")
                        failure = (str(code), text.strip())
                elif kind == "rate_limit_event":
                    limits = event.get("rate_limit_info")
                    self._note_rate_limit(limits)
                    if isinstance(limits, dict) and limits.get("status") == "rejected":
                        rejected = limits
                elif kind == "result":
                    result = event
                    break
        finally:
            if thinking is not None:
                thoughts.append("".join(thinking).strip())
                self._trace_thinking(thoughts[-1], cut=True)
            call.thinking = "\n\n".join(t for t in thoughts if t)
        if result is None:
            self._ended_early(call, stderr)
        if not usage_seen and isinstance(result.get("usage"), dict):
            self._log_cache_usage(_usage(result["usage"]))
            self._log_output_tokens(_usage(result["usage"]))
        if failure or result.get("is_error"):
            self._raise_failure(failure, result, rejected)
            return      # a reply cut at the output cap: what was streamed stands
        self._last_stop_reason = stop_reason or result.get("stop_reason")
        if "thinking" not in block_types:
            trace("Claude replied without thinking")
        if not first_token_seen:
            info(f"Claude Code stream ended with no text (stop_reason={self._last_stop_reason}, "
                 f"blocks={block_types or 'none'})")

    def _raise_failure(self, failure: tuple[str, str] | None, result: dict, rejected: dict | None):
        """A request Claude Code reports as failed, as the exception its kind calls for."""
        code, text = failure or ("", "")
        text = text or str(result.get("result") or result.get("subtype") or "the request failed")
        status = result.get("api_error_status")
        info(f"Claude Code: the request failed ({code or 'no code'}, status {status}): {' '.join(text.split())[:300]}")
        if code == "max_output_tokens":
            self._last_stop_reason = "max_tokens"
            return
        # A window's `rejected` beside paid usage is a call that was served, on the extra usage:
        # whatever failed it then, the limit did not.
        turned_away = rejected is not None and not rejected.get("isUsingOverage")
        if code in self.RATE_LIMIT_ERRORS or turned_away or status == 429:
            raise self._refused(text, rejected)
        if code == "authentication_failed" or status == 401:
            with type(self)._state_lock:
                type(self)._login_checked_at = 0.0
            raise self._not_ready(NOT_LOGGED_IN)
        if code in self.TRANSIENT_ERRORS or status in self.TRANSIENT_STATUSES:
            raise _Transient(text)
        raise RuntimeError(f"Claude Code: {' '.join(text.split())[:500]}")

    def _stream_with_status_retry(self, params: dict) -> Generator[str, None, None]:
        """The process, started again while Anthropic's side fails it and nothing was yielded."""
        attempts = len(self.OVERLOADED_RETRY_DELAYS) + 1
        for attempt, delay in enumerate(self.OVERLOADED_RETRY_DELAYS, start=1):
            yielded = 0
            try:
                for chunk in self._stream_once(params):
                    yielded += 1
                    yield chunk
                return
            except _Transient as e:
                if yielded:
                    raise RuntimeError(f"Claude Code: {e}") from e
                info(f"Claude Code: Anthropic failed the request (attempt {attempt}/{attempts}: {str(e)[:120]}), "
                     f"retrying in {delay}s...")
                time.sleep(delay)
        try:
            yield from self._stream_once(params)
        except _Transient as e:
            raise RuntimeError(f"Claude Code: {e}") from e

    # --- the calls ---

    def _begin(self, background: bool = False) -> _Call:
        """The request's `_Call`, known to `cancel()` from here on: a kill that lands while the
        limits and the login are looked at ends the request before a process is started."""
        self._cancelled = False
        call = _Call(bulk=background)
        with self._calls_lock:
            self._calls.add(call)
        try:
            self._ensure_initialized()
            self._gate(background)
            self._ensure_ready()
            if call.cancelled:
                info("Claude Code request cancelled before its process was started.")
                raise RequestKilledException()
        except BaseException:
            self._end(call)
            raise
        self._last_stop_reason = None
        self._usage = LLMUsage()
        return call

    def _end(self, call: _Call):
        with self._calls_lock:
            self._calls.discard(call)

    def create_streaming_completion(self, messages: list[dict], thinking: Thinking | bool = Thinking.NORMAL,
                                    volatile_tail: int = 0, follow_up: bool = False) -> Generator[str, None, None]:
        call = self._begin()
        try:
            yield from self._stream_until_text(self._build_request(messages, thinking, volatile_tail, follow_up, call))
        finally:
            self._end(call)

    def create_completion(self, messages: list[dict], thinking: Thinking | bool = Thinking.NORMAL, volatile_tail: int = 0,
                          follow_up: bool = False) -> str:
        call = self._begin()
        try:
            text = "".join(self._stream_until_text(self._build_request(messages, thinking, volatile_tail, follow_up, call)))
        finally:
            self._end(call)
        note_thinking(call.thinking)
        return text

    def create_completion_with_images(self, messages: list[dict], images: list, background: bool = False) -> str:
        """The images in front of the last user turn's text, as `ClaudeLLM` sends them. No marker
        of ours: the system prompt is the cached part, and one without markers — the photo
        indexer's, the same from photo to photo — is written for five minutes, which a backlog's
        back-to-back requests keep warm."""
        call = self._begin(background)
        try:
            self._cache_messages = messages
            system_message, anthropic_messages = self._convert_messages(messages)
            blocks = [self._image_block(image) for image in images]
            if anthropic_messages and anthropic_messages[-1]["role"] == "user":
                blocks += self._blocks(anthropic_messages[-1]["content"])
                anthropic_messages[-1] = {"role": "user", "content": blocks}
            else:
                anthropic_messages.append({"role": "user", "content": blocks})
            short = (not self.prompt_cache or self.per_request_prefix
                     or self.CACHE_BREAKPOINT_MARKER not in (system_message or ""))
            params = self._request(system_message, anthropic_messages, short, full=False, call=call)
            text = "".join(self._stream_with_status_retry(params))
        finally:
            self._end(call)
        note_thinking(call.thinking)
        if not text.strip():
            info(f"Claude Code (image call) returned no text (stop_reason={self._last_stop_reason})")
        return text

    @staticmethod
    def _image_block(image) -> dict:
        if isinstance(image, (bytes, bytearray)):
            import base64
            data = base64.b64encode(image).decode("utf-8")
            media_type = "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"
        else:
            data, media_type = image, "image/jpeg"
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _usage(usage: dict) -> SimpleNamespace:
    """A usage dict of the stream as the object `ClaudeLLM`'s accounting reads."""
    creation = usage.get("cache_creation")
    return SimpleNamespace(**{**usage, "cache_creation": SimpleNamespace(**creation) if isinstance(creation, dict) else None})


def _epoch(value) -> float | None:
    """A reset as epoch seconds, read as `PlanUsage` reads one: Claude Code writes seconds,
    milliseconds in some frames. None for anything that is no moment."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return value / 1000 if value > MILLISECONDS_FROM else float(value)


atexit.register(ClaudeCodeLLM.end_children)
