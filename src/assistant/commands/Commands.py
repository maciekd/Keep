import base64
import inspect
import io
import os
import queue
import re
import threading
import time
import urllib.parse
from html import escape as html_escape
from collections import deque
from typing import Callable, Optional

from assistant.integration.Accounts import render_accounts_status
from assistant.integration.mail.MailAccess import MailAccess
from assistant.integration.calendar.CalendarAccess import CalendarAccess
from assistant.integration import HomeAutomation as home
from assistant.tools.WebAccess import WebAccess, NETWORK_LOG_HEADER
from assistant.agents.AutonomousActionManager import AutonomousActionManager
from . import CommandSet, Toolkits, ToolkitPreloader
from assistant import Backups, Destinations, FirstRun, MemoryFile, Reactivation, VoiceCandidates, WatchList
from assistant.Memos import Memos
from assistant.Procedures import Procedures
from common.logging import trace, info, note, error, fine
from assistant.agents.BuildPreflight import BuildPreflight
from assistant.llm import plan_model_refusal
from assistant.agents.CodeQualityMaintainer import (CodeQualityMaintainer, IssueDraft, JobPullRequest,
                                                    build_model_refusal, checkout_job)
from common.ConfigManager import ConfigManager
from common import Backup, BrowseFillMask, ConfigSchema, ConfigStore, FullDiskAccess, IntegrationDirs, Platform, Watchdog
from common.ConfigStore import ConfigStoreError
from common.DevelopmentConfig import PREPEND_USER_QUERY_KEY
from assistant.ChannelProfile import AUTONOMOUS
from assistant.FileShelf import FileShelf, ShelfFile, KIND_IMAGE, KIND_PDF, KIND_TEXT, KIND_VIDEO
from assistant.Notifier import SecretRejected, notifier
from assistant.SystemNote import system_note
from assistant.Telemetry import Telemetry
from .ApprovalCard import ApprovalCard
from .CommandEcho import OwnEcho, describe_completion
from assistant.integration import CameraProvider as cameras
from assistant.integration import VehicleProvider as vehicles
from assistant.integration.music import MusicSystem as music
from assistant.integration.music.SpotifyAccount import SpotifyAccount
from common.FloxyDatabase import FloxyDatabase
from common.vault.Vault import Vault, VaultError, DuplicateSecret, KINDS
from common.vault.Redactor import mask_for_display, redact_for_storage


def normalize_llm_escapes(text: str) -> str:
    """Turn the literal escape sequences the LLM emits (backslash + n/r/t) into
    real whitespace. Single source of truth so the approval preview and the
    delivered message agree — see _gate_sensitive_command."""
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


# noinspection PyMethodMayBeStatic
# Returned to the LLM when a photo/report had nowhere to go (NullNotifier installed).
MEDIA_NOT_DELIVERED = ("failed: no chat took it (the upload failed, or no chat interface is running), nothing was "
                       "delivered to the user.")
NO_NOTIFICATION_CHANNEL = "failed: no notification channel configured (no chat interface running), nothing was delivered to the user."
# A drafted issue goes out in <pre> blocks of at most this many characters: under Telegram's 4096 with
# the title line and the tags to spare, so no chat ever has to split a block itself.
DRAFT_BLOCK_LIMIT = 3800

# What server_logs() hands the LLM: a window of the main log (cwd-relative, the server runs from the root) —
# the last SERVER_LOG_TAIL_LINES lines at info() and above, or the first that many from a given time.
SERVER_LOG_PATH = "log/floxy.out"
# Opens every server_logs result; is_reference_result knows the dumps by it.
SERVER_LOG_HEADER = "# Keep AI Server Logs"
SERVER_LOG_TAIL_LINES = 200
# The tail is read backwards in blocks of this size: the log runs to hundreds of MB and reading it
# whole for 400 lines took seconds and a GB of memory (the mics dropped audio while it was freed).
SERVER_LOG_TAIL_BLOCK = 1 << 20
# How close the seek for a from-time gets before the forward read takes over.
SERVER_LOG_SEEK_BLOCK = 1 << 16
# A pattern search with no from-time covers this many hours back; a search with a from-time runs
# to the end of the log. Either stops after SERVER_LOG_TAIL_LINES matches or SERVER_LOG_SCAN_LIMIT
# bytes read (about ten days of prod log) and says where, so the model can go on from there.
SERVER_LOG_SEARCH_HOURS = 24
SERVER_LOG_SCAN_LIMIT = 64 << 20


def is_reference_result(body: str) -> bool:
    """Whether a command result is reference text nobody learns anything from later: a toolkit
    reference, a procedure or a memo, the note a preload puts in front of one, a server log dump or a
    browse network listing. The memory curator leaves them out of its transcript (over
    2026-10-07..09 they were 433KB of the 683KB of command results), and search_history /
    show_history leave them out of their hits: a toolkit loaded a dozen times a day matched
    every broad query and filled the 30 hits with its own text. What stays is what was read
    for the user — pages, mails, device status. A round is judged by its opening: a batch
    (`_publish_bg_results`) puts the reference results after the others, so a round that
    loaded a toolkit beside a real read opens with the read and is kept; the toolkit text
    itself has blank lines in it, so cutting the body into parts would not tell them apart."""
    return (body.startswith((Toolkits.HEADER_PREFIX, Procedures.HEADER_PREFIX, Memos.HEADER_PREFIX, SERVER_LOG_HEADER, NETWORK_LOG_HEADER))
            or ToolkitPreloader.is_preface(body))


# A log line's timestamp.
_LOG_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
_ANSI_CODE = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_CODE_BYTES = re.compile(rb"\x1b\[[0-9;]*m")
# The level letter `logging.log` opens every line with (I, N, E, T, F). TRACE and FINE are the detail below
# info() and stay out of the window; a line without a letter is raw process output (a traceback) and is kept.
_LOG_LEVEL_LETTER = re.compile(r"^([A-Z])│")
_HIDDEN_LOG_LEVELS = {"T", "F"}


def server_log_line(raw: str) -> Optional[str]:
    """The log line as the LLM gets it — colour codes gone — or None for a trace / fine line."""
    line = _ANSI_CODE.sub("", raw)
    match = _LOG_LEVEL_LETTER.match(line)
    return None if match and match.group(1) in _HIDDEN_LOG_LEVELS else line
# What server_logs(from) accepts: a full timestamp (space or T), a date (midnight) or a clock time (today).
_LOG_TIME_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M",
                     "%Y-%m-%d", "%H:%M:%S", "%H:%M")


class Commands:
    """Runs every command the LLM can invoke, from lights to email to photos.

    The core commands are the `cmd_*` methods here; an integration's own commands are a
    CommandSet in its folder (`src/integrations/<folder>/<Name>Commands.py`), one instance of
    which is built per Commands. `_owners` maps a set's command names to it, and `run`,
    `describe` and the flags (sensitive, pure, multi-param, approval note) ask the command's
    owner — this object for a core command. The command name list handed to the parser is
    derived from the `cmd_` method names of all of them; SENSITIVE_COMMANDS always go through
    the notifier's approval gate before running; the root config key `ask_before_browser_actions`
    adds BROWSER_ACTIONS to them.
    """
    SENSITIVE_COMMANDS = frozenset({"send_email", "restart_server", "try_pull_request", "leave_own_branch",
                                    "report_issue", "pr_feedback", "improve_local_integration", "restore_backup"})
    # The browser actions that can submit a form or run a script on a site: the one group whose
    # approval is the install's choice (BROWSER_APPROVAL_KEY). Not asked for by default, because
    # a card per click would make a multi-step browsing task unusable and the autonomous check,
    # which has no approval channel, could not browse at all (PR #148).
    BROWSER_ACTIONS = frozenset({"browse_act", "browse_key", "browse_eval", "browse_click_at"})
    BROWSE_ACT_ARGUMENTS_ERROR = ("ERROR: browse_act takes one spec — '3', '3=value' or '3=a; 4=b; 5'. "
                                  "Nothing was done.")
    BROWSER_APPROVAL_KEY = "ask_before_browser_actions"
    # What the approval prompt shows under the title when the command has no parameters
    # to preview — the user should know what saying yes does before the screen goes blank.
    APPROVAL_NOTES = {
        "restart_server": "Pulls the latest code from git (the release branch, or master when "
                          "developer_release is true; a PR trial ends here) and relaunches the server. "
                          "On a branch of your own it relaunches there and pulls nothing. "
                          "The console goes blank for a moment and reconnects by itself.",
        "try_pull_request": "Fetches the pull request's code, checks it out and relaunches the server on it "
                            "as a trial that lasts until the pull request is released; restart_server goes "
                            "back to the normal code before that. The console goes blank for a moment and "
                            "reconnects by itself.",
        "leave_own_branch": "Takes the server off the branch of your own it runs: checks the normal branch out "
                            "again, pulls it and relaunches the server. Your branch stays in git; uncommitted "
                            "changes can keep the checkout from switching. The console goes blank for a moment "
                            "and reconnects by itself.",
    }
    # Commands whose handler accepts multiple positional arguments. The dispatcher
    # splats the parsed parameter list (`f(*params)`); the handler decides how to
    # interpret arity (e.g. the iMessage set's send_imessage merges trailing tokens into the body
    # so under-quoted LLM output like `send_imessage(John, Hi, friend)` still works).
    # Anything not in this set gets `f(params[0] if params else "")` for compat
    # with the historical single-string signature.
    MULTI_PARAM_COMMANDS = frozenset({
        "send_email", "dim", "search_history", "show_history",
        "browse_act", "browse_inspect", "browse_click_at", "browse_wait", "move_email", "mark_email", "latest_email", "vault_add",
        "vault_request", "config_set", "load_toolkit", "pr_feedback", "server_logs",
        "load_watch", "save_watch", "delete_watch", "open_url", "google_news",
        "load_procedure", "save_procedure", "delete_procedure", "load_memo", "save_memo", "delete_memo",
        "post_message", "name_voice",
        "create_event", "delete_event", "move_event", "load_calendar", "fetch_camera_images", "car_navigate",
        "play_music", "view_file", "send_file",
    })
    # Side-effect-free commands that the prompt test suite still runs: a toolkit the LLM
    # never receives would fail every expectation that depends on its reference.
    PURE_COMMANDS = frozenset({"load_toolkit", "load_procedure", "load_memo", "load_watch", "load_calendar"})
    # Commands that act on the Mac itself: on any other system `run` refuses them and the
    # toolkit texts leave them out.
    MAC_ONLY_COMMANDS = Toolkits.MAC_ONLY_COMMANDS
    # Config sections and keys that only mean something on a Mac: `config_set` says so instead
    # of writing.
    MAC_ONLY_CONFIG = {"local_outposts": "The server's own microphones and speakers",
                       "interfaces.voice.enabled": "The server's own microphones and speakers"}
    # Actions whose effect is the answer: a request ending on them without a word stays
    # silent. Any other command ending a silent request gets one more round to reply
    # (RequestProcessor._reply_owed). restart_server reports through a system note;
    # false_positive is the wake-word misfire, which must never be answered aloud.
    SELF_EVIDENT_COMMANDS = frozenset({"turn_on", "turn_off", "stop", "dim", "restart_server", "false_positive",
                                       "play", "pause", "next", "volume_up", "volume_down", "play_music"})
    AI_MESSAGE_SUFFIX = "[Sent with the help of AI 🤖]"
    # The footer is on unless config.yaml says ai_message_footer: false — read at each send. Only the
    # chat channels (iMessage, WhatsApp, Telegram) add it; send_email never does, by design.
    AI_FOOTER_KEY = "ai_message_footer"

    # Integrations are looked up per call: get_instance() is the cache, so a restarted
    # integration (restart_integration) is what the next command uses.
    @staticmethod
    def _get_web_access() -> WebAccess:
        return WebAccess.get_instance()

    @property
    def web_access(self) -> WebAccess:
        return self._get_web_access()

    @property
    def _email_provider(self) -> MailAccess:
        return self._mail_access()

    false_positive_timestamps = deque(maxlen=10)
    # Installed by the speech interface when it starts
    # (interfaces.voice.microphones.FalsePositiveFlood.report_false_positive_flood);
    # None in a text-only process.
    false_positive_reporter: Callable[[], None] | None = None

    def with_ai_footer(self, body: str) -> str:
        """*body* with the AI disclosure footer, unless the user turned it off."""
        if ConfigManager.get_instance().get(self.AI_FOOTER_KEY, True) is False:
            trace(f"{self.AI_FOOTER_KEY} is off — the message goes out without the AI footer")
            return body
        return f"{body}\n\n{self.AI_MESSAGE_SUFFIX}"

    @staticmethod
    def _home_name(name: str) -> str:
        # The prompt shows every "(Room)" in a device or action name as "[Room]" and the LLM
        # copies that form back; the backend gets the raw name (HomeAutomation.from_display).
        return home.HomeAutomation.from_display(name.strip())

    def __init__(self, cp, command_sets=None):
        """`command_sets` are the CommandSet classes to host; the discovered ones when None."""
        self.command_processor = cp
        self._owners: dict[str, object] = self._host(CommandSet.discover() if command_sets is None else command_sets)
        # Set by CommandProcessor before each run: the policy of the channel that asked
        # and the RequestContext of the request (None for autonomous runs).
        self._current_profile = AUTONOMOUS
        self._current_context = None
        # Epoch of the moment the turn that runs the command began (the request's arrival, the
        # autonomous check's firing); None when unknown. server_logs lists the lines logged
        # since then apart: they are the turn's own lines, not what it is looking for.
        self.turn_started: Optional[float] = None
        # The notifier's handle for the running command's chat echo; background_command
        # takes it along so the background worker can complete the echo when the work ends.
        self._current_echo = None
        # The command the worker is running, for a background task to carry: one that ends
        # without output is named in the round's result like an inline command.
        self._current_command_name: Optional[str] = None
        # Background batch state — see the "background commands" section below.
        # bg_lock serializes submit / finish / publish so commands running on several
        # lane threads can't race the batch bookkeeping.
        self.bg_lock = threading.Lock()
        self._bg_outstanding = 0
        self._bg_seq = 0
        self._bg_results: dict[int, object] = {}
        self._bg_names: dict[int, str] = {}
        self.bg_results_contain_error = False
        self._bg_batch_started = 0.0
        self._bg_batch_count = 0
        self._bg_busy_seconds = 0.0
        self._bg_idle = threading.Event()
        self._bg_idle.set()
        # One queue + at most one drain thread per serial lane (browser, config).
        self._serial_queues: dict[str, queue.Queue] = {}
        self._serial_workers: dict[str, threading.Thread] = {}

    _hosted_logged: Optional[tuple[int, int]] = None

    def _host(self, command_sets) -> dict[str, object]:
        """One instance of each set, by the command names it owns. A name with two owners
        would make the dispatch depend on the walk order, so it is refused here."""
        core = set(CommandSet.command_names(type(self)))
        owners: dict[str, object] = {}
        for cls in command_sets:
            command_set = cls(self)
            for name in CommandSet.command_names(cls):
                if name in core or name in owners:
                    other = type(self) if name in core else type(owners[name])
                    raise ValueError(f"Command '{name}' has two owners: {other.__module__}.{other.__name__} "
                                     f"and {cls.__module__}.{cls.__name__}")
                owners[name] = command_set
        # Every pooled handler builds its own Commands: say it once, and again only if it changes.
        hosted = (len(owners), len(command_sets))
        if Commands._hosted_logged != hosted:
            Commands._hosted_logged = hosted
            trace(f"Commands: hosting {hosted[0]} command(s) from {hosted[1]} integration command set(s)")
        return owners

    def _owner(self, command: str):
        """Who implements `command`: its CommandSet, or this object for a core (or unknown) one."""
        return self._owners.get(command, self)

    @classmethod
    def command_names(cls) -> list[str]:
        """Every command name, core and discovered sets, for a caller without an instance."""
        names = set(CommandSet.command_names(cls))
        for command_set in CommandSet.discover():
            names.update(CommandSet.command_names(command_set))
        return sorted(names)

    @staticmethod
    def _mail_access() -> MailAccess:
        """Every mail account of the enabled and configured integrations (their short-id
        caches live on the monitored singletons, so they survive between a listing and a
        read), gathered per call so a restarted or newly configured account is used."""
        return MailAccess.current()

    def cmd_home_automation_logs(self, parameter_string: str):
        self.background_command(self._fetch_home_automation_logs, None)

    @staticmethod
    def _fetch_home_automation_logs(_params) -> str:
        logs = home.active().error_logs()
        info(f"Home automation logs fetched: {len(logs)} chars")
        return f"# Home Automation Error Logs\n{logs}"

    def cmd_server_logs(self, *args: str):
        from_time, pattern = (list(a.strip().strip("\"'`") for a in args) + ["", ""])[:2]
        turn_started = self.turn_started
        self.background_command(lambda _: self._fetch_server_logs(from_time or None, pattern or None, turn_started), "")

    @staticmethod
    def _fetch_server_logs(from_time: Optional[str], pattern: Optional[str] = None,
                           turn_started: Optional[float] = None) -> str:
        start = Commands._parse_log_time(from_time) if from_time else None
        if from_time and start is None:
            info(f"server_logs: cannot read the time '{from_time}'")
            return (f"server_logs failed: cannot read the time '{from_time}'; "
                    "use YYYY-MM-DD HH:MM[:SS], YYYY-MM-DD or HH:MM[:SS] (today).")
        try:
            if pattern:
                return Commands._search_server_logs(start, pattern, turn_started)
            if start is None:
                chunk = Commands._tail_log_lines(SERVER_LOG_PATH, SERVER_LOG_TAIL_LINES)
                window = f"last {len(chunk)} lines"
            else:
                chunk = Commands._log_lines_from(SERVER_LOG_PATH, start, SERVER_LOG_TAIL_LINES)
                if not chunk:
                    last = Commands._tail_log_lines(SERVER_LOG_PATH, 1)
                    ends = _LOG_TIMESTAMP.search(last[0]) if last else None
                    ends = f" {ends.group()}" if ends else ""
                    info(f"Server logs: nothing logged at or after {start} (the log ends{ends})")
                    return f"{SERVER_LOG_HEADER}\nNothing logged at or after {start}; the last line is stamped{ends}."
                window = f"{len(chunk)} lines from {start}"
        except FileNotFoundError:
            error(f"Server log {SERVER_LOG_PATH} not found")
            return f"{SERVER_LOG_HEADER}\nLog file not found."
        text = "".join(chunk)
        info(f"Server logs fetched: {window}, {len(text)} chars")
        return f"{SERVER_LOG_HEADER} ({window})\n{text}"

    @staticmethod
    def _search_server_logs(start, pattern: str, turn_started: Optional[float] = None) -> str:
        """The lines matching `pattern` (a case-insensitive regex, or the literal text when it
        is not one) from `start` — the last SERVER_LOG_SEARCH_HOURS when none is given — so a
        check that wants to know whether something recurred reads a few dozen lines instead of
        a day of windows (one watch poll read twelve 200-line windows, 167K tokens, 2026-10-21).

        The matches stamped since `turn_started` stand apart under their own label: the turn
        searching the log logs lines that match its own pattern (the due watcher names the
        watch item, the command echo carries the pattern itself), and a check that read four
        such lines as "4 matches" posted a wrong verdict on a PR (2026-10-27, issue #134). With
        nothing before them the answer opens with "Nothing matching", as an empty search does."""
        from datetime import datetime, timedelta
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)
            trace(f"server_logs: '{pattern}' is not a regex, searching for it literally")
        if start is None:
            start = datetime.now().replace(microsecond=0) - timedelta(hours=SERVER_LOG_SEARCH_HOURS)
        lines, stopped_at = Commands._log_lines_matching(SERVER_LOG_PATH, start, regex, SERVER_LOG_TAIL_LINES)
        lines, own = Commands._split_own_turn_lines(lines, turn_started)
        own_note = ""
        if own:
            since = datetime.fromtimestamp(turn_started).strftime("%H:%M:%S")
            stamped = sum(1 for line in own if _LOG_TIMESTAMP.search(line))
            own_note = (f"\n--- {stamped} matching lines logged since this turn began at {since}, "
                        f"most likely the turn's own ---\n" + "".join(own))
        if not lines:
            before = f" before this turn began" if own else ""
            info(f"Server logs: nothing matching '{pattern}' from {start}{before}"
                 + (f" ({stamped} of the turn's own lines)" if own else ""))
            tail = f" (the search stopped at {stopped_at})" if stopped_at else ""
            return f"{SERVER_LOG_HEADER}\nNothing matching \"{pattern}\" from {start}{before}{tail}.{own_note}"
        window = f"{len(lines)} lines matching \"{pattern}\" from {start}"
        if stopped_at:
            window += f"; more may follow {stopped_at}"
        text = "".join(lines)
        info(f"Server logs fetched: {window}, {len(text)} chars"
             + (f", plus {stamped} of the turn's own lines" if own else ""))
        return f"{SERVER_LOG_HEADER} ({window})\n{text}{own_note}"

    @staticmethod
    def _split_own_turn_lines(lines: list[str], turn_started: Optional[float]) -> tuple[list[str], list[str]]:
        """`lines` in two: those stamped before `turn_started` and those stamped at or after it,
        a continuation line going with the stamped line above it. The stamps carry whole
        seconds, so the split falls on the second the turn began in."""
        if turn_started is None or not lines:
            return lines, []
        from datetime import datetime
        key = datetime.fromtimestamp(turn_started).strftime("%Y-%m-%d %H:%M:%S")
        earlier, own, is_own = [], [], False
        for line in lines:
            match = _LOG_TIMESTAMP.search(line)
            if match:
                is_own = match.group() >= key
            (own if is_own else earlier).append(line)
        return earlier, own

    @staticmethod
    def _log_lines_matching(path: str, start, regex, count: int) -> tuple[list[str], Optional[str]]:
        """The lines at info() and above stamped at or after `start` that `regex` matches, each
        with the unstamped continuation lines (a traceback) under it, read forward from the
        seek. Stops after `count` matches or SERVER_LOG_SCAN_LIMIT bytes and then returns the
        stamp of the last line read, so the caller can say where to continue; None when the
        whole rest of the log was searched."""
        key = start.strftime("%Y-%m-%d %H:%M:%S").encode()
        matched, in_range, keep_continuation, stamp = [], False, False, None
        with open(path, "rb") as f:
            offset = Commands._seek_log_time(f, key)
            f.seek(offset)
            if offset:
                f.readline()
            limit = f.tell() + SERVER_LOG_SCAN_LIMIT
            for raw in f:
                line = server_log_line(raw.decode("utf-8", errors="replace"))
                if line is None:
                    continue
                match = _LOG_TIMESTAMP.search(line)
                if match:
                    stamp = match.group()
                    if not in_range:
                        in_range = stamp.encode() >= key
                        if not in_range:
                            continue
                    keep_continuation = bool(regex.search(line))
                    if keep_continuation:
                        matched.append(line)
                elif in_range and keep_continuation:
                    matched.append(line)
                if len(matched) >= count or f.tell() > limit:
                    return matched, stamp
        return matched, None

    @staticmethod
    def _tail_log_lines(path: str, count: int) -> list[str]:
        """The last `count` lines at info() and above, read backwards block by block from the
        end, so the cost is the tail's and never the file's. The log is redirected process
        output; a stray non-UTF-8 byte must not take the assistant's own diagnostics down
        with it."""
        blocks, lines = [], []
        with open(path, "rb") as f:
            position = f.seek(0, os.SEEK_END)
            # The first line of the text read so far may be cut at the block boundary and is
            # not counted: the loop goes on until `count` whole lines stand after it.
            while position > 0 and len(lines) - 1 < count:
                size = min(SERVER_LOG_TAIL_BLOCK, position)
                position -= size
                f.seek(position)
                blocks.append(f.read(size))
                text = b"".join(reversed(blocks)).decode("utf-8", errors="replace")
                lines = [line for line in map(server_log_line, io.StringIO(text).readlines()) if line is not None]
        return lines[-count:]

    @staticmethod
    def _log_lines_from(path: str, start, count: int) -> list[str]:
        """The first `count` lines at info() and above from the first one stamped at or after
        `start`, or nothing when the log ends before it. Continuation lines (tracebacks) carry
        no stamp and are skipped when seeking but kept in the window. The log is one process's
        output, so the stamps grow with the offset and a binary search on them finds the place
        in a few dozen small reads; scanning the file from the top held the GIL for five
        seconds on a 700 MB prod log and starved every microphone callback meanwhile
        (2026-10-15). The forward read then covers at most a block before the window."""
        key = start.strftime("%Y-%m-%d %H:%M:%S").encode()
        window = []
        with open(path, "rb") as f:
            offset = Commands._seek_log_time(f, key)
            f.seek(offset)
            if offset:
                f.readline()
            for raw in f:
                line = server_log_line(raw.decode("utf-8", errors="replace"))
                if line is None:
                    continue
                if not window:
                    match = _LOG_TIMESTAMP.search(line)
                    if not (match and match.group().encode() >= key):
                        continue
                window.append(line)
                if len(window) >= count:
                    break
        return window

    @staticmethod
    def _seek_log_time(f, key: bytes) -> int:
        """An offset at most a block before the first line stamped at or after `key`: a
        binary search over the file, each probe reading the first stamped line after the
        midpoint (an unstamped one is a continuation line, so the probe reads on)."""
        low, high = 0, f.seek(0, os.SEEK_END)
        while high - low > SERVER_LOG_SEEK_BLOCK:
            middle = (low + high) // 2
            f.seek(middle)
            f.readline()
            stamp = None
            while stamp is None:
                raw = f.readline()
                if not raw or f.tell() > high:
                    break
                match = _LOG_TIMESTAMP.search(_ANSI_CODE_BYTES.sub(b"", raw).decode("utf-8", errors="replace"))
                stamp = match and match.group().encode()
            if stamp is None or stamp >= key:
                high = middle
            else:
                low = middle
        return low

    @staticmethod
    def _parse_log_time(text: str):
        from datetime import datetime
        for fmt in _LOG_TIME_FORMATS:
            try:
                parsed = datetime.strptime(text, fmt)
            except ValueError:
                continue
            if "%Y" not in fmt:
                parsed = datetime.combine(datetime.now().date(), parsed.time())
            return parsed
        return None

    def cmd_open_url(self, *args: str):
        url, page = self._url_and_page(args)
        self.background_command(lambda u: self.web_access.fetch_webpage(u, page), url, lane=self.BROWSER_LANE)

    @staticmethod
    def _url_and_page(args: tuple[str, ...]) -> tuple[str, int]:
        """`open_url(url)` or `open_url(url, page)`: only a trailing whole number is the page —
        an unquoted URL with a comma of its own arrives split and is joined back."""
        args = [a.strip() for a in args]
        if len(args) >= 2 and args[-1].isdigit():
            return ",".join(args[:-1]), int(args[-1])
        return ",".join(args), 1

    def cmd_google(self, parameter_string: str):
        self.background_command(self.web_access.search, parameter_string)

    def cmd_google_news(self, *args: str):
        query, period = self._query_and_period(args)
        self.background_command(lambda q: self.web_access.search_news(q, period), query)

    @staticmethod
    def _query_and_period(args: tuple[str, ...]) -> tuple[str, str]:
        """`google_news(query)` or `google_news(query, period)`: only a trailing word that is
        one of the periods is the period — an unquoted query with commas of its own arrives
        split and is joined back."""
        args = [a.strip() for a in args]
        if len(args) >= 2 and args[-1].lower() in WebAccess.NEWS_PERIODS:
            return ", ".join(args[:-1]), args[-1].lower()
        return ", ".join(args), ""

    def cmd_browse_open(self, parameter_string: str):
        self.background_command(self.web_access.browse_open, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_act(self, *args: str):
        # A fill written as two arguments (`"71", "12/29"`) ran as a bare click while only the
        # first one was handed over: the pay button was pressed on an empty card form (prod
        # 2026-12-11). The arguments are read as one spec, or refused — never cut.
        spec = BrowseFillMask.join_arguments(args)
        if spec is None:
            info(f"browse_act: {len(args)} arguments that are no index and value — refused, nothing done")
            return self.BROWSE_ACT_ARGUMENTS_ERROR
        if len(args) > 1:
            info(f"browse_act: {len(args)} arguments read as the one spec {BrowseFillMask.spec_label(spec)}")
        self.background_command(self.web_access.browse_act, spec, lane=self.BROWSER_LANE)

    def cmd_browse_key(self, parameter_string: str):
        self.background_command(self.web_access.browse_key, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_eval(self, parameter_string: str):
        self.background_command(self.web_access.browse_eval, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_inspect(self, *args: str):
        # Accepts either a single quoted spec ("3,href") or two positional args
        # (3, href). Re-join with comma so the underlying parser sees a single
        # spec string in the format it expects.
        spec = ",".join(a.strip() for a in args)
        self.background_command(self.web_access.browse_inspect, spec, lane=self.BROWSER_LANE)

    def cmd_browse_snapshot(self, parameter_string: str):
        self.background_command(self.web_access.browse_snapshot, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_click_at(self, *args: str):
        # "412, 583" arrives as two positional args — re-join so WebAccess parses one spec.
        spec = ",".join(a.strip() for a in args)
        self.background_command(self.web_access.browse_click_at, spec, lane=self.BROWSER_LANE)

    def cmd_browse_wait(self, *args: str):
        # `browse_wait("Continue|callback", 45)` arrives as two positional args — re-join so
        # WebAccess parses one "<pattern>, <seconds>" spec (a comma inside the pattern survives).
        spec = ", ".join(a.strip() for a in args)
        self.background_command(self.web_access.browse_wait, spec, lane=self.BROWSER_LANE)

    def cmd_browse_network(self, parameter_string: str):
        self.background_command(self.web_access.browse_network, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_extract(self, parameter_string: str):
        self.background_command(self.web_access.browse_extract, parameter_string, lane=self.BROWSER_LANE)

    def cmd_browse_screenshot(self, parameter_string: str):
        self.background_command(self.web_access.browse_screenshot, parameter_string, lane=self.BROWSER_LANE)

    def _request_route(self) -> Optional[dict]:
        """The chat a request-driven send answers to, as the notifier's source/conversation
        kwargs; None when no request is being processed (the autonomous check), which the
        notifier takes as a proactive push. Captured on the command worker: by the time a
        background command runs, another request may have replaced _current_context."""
        ctx = self._current_context
        source = getattr(ctx, "source", None)
        if source is None:
            return None
        return {"source": source, "conversation": getattr(ctx, "conversation", None)}

    # --- files: what the shelf holds, shown to the model or sent to the chat ---

    # A picture goes to a chat at this size, as a screenshot always did; the model's copy is smaller.
    SENT_PICTURE_MAX_DIMENSION = 2048
    VIEWED_TEXT_MAX_CHARS = 100_000
    # Telegram's limit for one album, which every other chat takes too.
    ALBUM_SIZE = 10

    def cmd_view_file(self, *args: str):
        self.background_command(self._view_files, (" ".join(a.strip() for a in args if a and a.strip()),))

    @staticmethod
    def _view_files(argument: str) -> object:
        """The files of *argument* for the model: a text, or blocks when a picture is among them."""
        files, problem = FileShelf.shared().resolve(argument)
        if problem:
            info(f"view_file: {problem}")
            return f"view_file failed: {problem}"
        blocks = [block for file in files for block in Commands._viewed(file)]
        info(f"view_file: {len(files)} file(s), {sum(1 for b in blocks if b['type'] == 'image')} as a picture")
        if all(block["type"] == "text" for block in blocks):
            return "\n\n".join(block["text"] for block in blocks)
        return blocks

    @staticmethod
    def _viewed(file: ShelfFile) -> list[dict]:
        """One file as the model can take it: a picture as itself, anything else as text."""
        label = file.label()
        try:
            data = file.data()
        except OSError as e:
            error(f"view_file: {file.ref} could not be read from the shelf: {e}")
            return [{"type": "text", "text": f"{label}: could not be read."}]
        if file.kind == KIND_IMAGE:
            from assistant.tools.ImageAnalyzer import MAX_DIMENSION
            jpeg = Commands._as_jpeg(data, MAX_DIMENSION)
            if jpeg is None:
                info(f"view_file: {file.ref} does not decode as a picture")
                return [{"type": "text", "text": f"{label}: could not be read as a picture; it can still be sent."}]
            return [{"type": "text", "text": label},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(jpeg).decode("ascii")}}]
        if file.kind == KIND_PDF:
            from assistant.tools import PdfExtractor
            return [{"type": "text", "text": f"{label}\n{PdfExtractor.extract_text(data)}"}]
        if file.kind == KIND_TEXT:
            text = data.decode("utf-8", errors="replace")
            limit = Commands.VIEWED_TEXT_MAX_CHARS
            cut = f"\n[cut after {limit} characters]" if len(text) > limit else ""
            return [{"type": "text", "text": f"{label}\n{text[:limit]}{cut}"}]
        if file.kind == KIND_VIDEO:
            from assistant.tools.MediaAnalyzer import media_analyzer
            described = media_analyzer().describe_bytes(data, mime_type=file.mime_type, filename=file.name, fallback="")
            return [{"type": "text", "text": f"{label}\n{described}" if described
                     else f"{label}: no description could be made of the video; it can still be sent."}]
        trace(f"view_file: no reader for {file.ref} ({file.mime_type or 'no type'})")
        return [{"type": "text", "text": f"{label}: no reader for this type; it can still be sent."}]

    @staticmethod
    def _as_jpeg(data: bytes, max_dim: int) -> Optional[bytes]:
        """A shelved picture as a JPEG of at most *max_dim*; None for one that does not decode
        (a truncated one included, which the resize raises for)."""
        from assistant.tools.ImageAnalyzer import resize_to_jpeg
        try:
            return resize_to_jpeg(data, max_dim=max_dim)
        except Exception as e:
            info(f"A shelved picture of {len(data)} bytes could not be converted: {e}")
            return None

    def cmd_send_file(self, *args: str):
        route = self._request_route()
        files, caption = self._files_and_caption(args)
        self.background_command(lambda f, c: self._run_send_file(f, c, route=route), (files, caption))

    @staticmethod
    def _files_and_caption(args: tuple) -> tuple[str, str]:
        """`send_file`'s arguments as the ids and the caption: the first argument and every one
        after it that is nothing but ids are the files, the rest is the caption — under-quoted,
        it arrives split at its commas."""
        args = [a.strip() for a in args if a and a.strip()]
        shelf = FileShelf.shared()
        files = args[:1]
        rest = args[1:]
        while rest and shelf.is_refs(rest[0]):
            files.append(rest.pop(0))
        return " ".join(files), ", ".join(rest)

    def _run_send_file(self, argument: str, caption: str = "", route: Optional[dict] = None) -> str:
        if not self._current_profile.screenshot_allowed:
            return "send_file failed: not available in voice mode (user has no screen to view it on)."
        files, problem = FileShelf.shared().resolve(argument)
        if problem:
            info(f"send_file: {problem}")
            return f"send_file failed: {problem}"

        route = route or {}
        caption = caption.strip()
        pictures = [f for f in files if f.kind == KIND_IMAGE]
        refused = []
        if len(pictures) > 1:
            album = [(self._picture_to_send(f)[0], "") for f in pictures]
            for start in range(0, len(album), self.ALBUM_SIZE):
                group = album[start:start + self.ALBUM_SIZE]
                group[0] = (group[0][0], caption)
                caption = ""
                if notifier().send_photo_album(group, **route):
                    info(f"send_file: sent an album of {len(group)} pictures")
                else:
                    refused += pictures[start:start + self.ALBUM_SIZE]
            files = [f for f in files if f.kind != KIND_IMAGE]
        for file in files:
            data, name, mime_type = self._picture_to_send(file) if file.kind == KIND_IMAGE \
                else (file.data(), file.name, file.mime_type)
            if notifier().send_file(data, name, mime_type, caption=caption, **route):
                info(f"send_file: sent {file.label()} ({len(data)} bytes) with caption {caption!r}")
            else:
                refused.append(file)
            caption = ""
        if not refused:
            return ""
        info(f"send_file: no chat took {', '.join(f.ref for f in refused)}")
        if all(f.kind in (KIND_IMAGE, KIND_VIDEO) for f in refused):
            return f"send_file {MEDIA_NOT_DELIVERED}"
        return (f"send_file failed: no chat took {', '.join(f.described() for f in refused)} — this chat shows "
                f"pictures and videos only, or the upload failed. Not delivered to the user.")

    def _picture_to_send(self, file: ShelfFile) -> tuple[bytes, str, str]:
        """A picture as a chat gets it: a JPEG of at most SENT_PICTURE_MAX_DIMENSION, or the
        file as it is when it does not convert."""
        data = file.data()
        jpeg = self._as_jpeg(data, self.SENT_PICTURE_MAX_DIMENSION)
        if jpeg is None:
            note(f"send_file: {file.ref} could not be resized, sending it as it is")
            return data, file.name, file.mime_type
        return jpeg, f"{os.path.splitext(file.name)[0]}.jpg", "image/jpeg"

    def cmd_browse_close(self, parameter_string: str):
        self.fire_and_forget(self.web_access.browse_close, parameter_string)

    _UNREAD_TOKENS = frozenset({"unread", "true", "1", "yes", "unread_only"})

    def cmd_latest_email(self, folder: str = "", unread_only: str = ""):
        unread = str(unread_only).strip().strip('"').strip("'").lower() in self._UNREAD_TOKENS
        self.background_command(self._email_provider.fetch_latest, [folder, unread])

    def cmd_search_email(self, parameter_string: str):
        self.background_command(self._email_provider.search, parameter_string)

    def cmd_read_email(self, parameter_string: str):
        self.background_command(self._email_provider.read, parameter_string)

    def cmd_move_email(self, email_id: str, dest_folder: str):
        self.background_command(self._email_provider.move, [email_id, dest_folder])

    def cmd_mark_email(self, *args: str):
        self.background_command(self._run_mark_email, list(args))

    MAIL_STATES = {"read": True, "unread": False}

    @classmethod
    def _ids_and_state(cls, args) -> tuple[list[str], list[str]]:
        """The email ids and the states ("read" / "unread") among the arguments, however the
        ids were separated."""
        words = [w.strip("\"'`") for a in args for w in re.split(r"[\s,]+", str(a or ""))]
        words = [w for w in words if w]
        return ([w for w in words if w.lower() not in cls.MAIL_STATES],
                [w.lower() for w in words if w.lower() in cls.MAIL_STATES])

    def _run_mark_email(self, *args: str) -> str:
        """`mark_email(email_ids, state)`."""
        ids, states = self._ids_and_state(args)
        if len(set(states)) != 1 or not ids:
            info(f"mark_email: unusable arguments {args!r}")
            return "Usage: mark_email(email_ids, state) — the ids as listed, state read or unread."
        return self._email_provider.mark(ids, self.MAIL_STATES[states[0]])

    def cmd_list_folders(self, parameter_string: str):
        self.background_command(self._email_provider.list_folders, parameter_string)

    def cmd_create_event(self, *args: str):
        self.background_command(self._run_create_event, list(args))

    _TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")

    @classmethod
    def _run_create_event(cls, *args: str) -> str:
        try:
            if len(args) < 4:
                return "create_event failed: expected 4 parameters (title, date, start_time, end_time)"
            args = [a.strip() for a in args]
            # A fifth argument names the calendar; the end time is the last argument otherwise.
            calendar_name = ""
            if len(args) > 4 and not cls._TIME_RE.match(args[-1]) and cls._TIME_RE.match(args[-2]):
                calendar_name = args.pop().strip("'\"")
            # If the LLM under-quoted and produced extra tokens, the title may have
            # been split at internal commas — re-join leading tokens into the title
            # and pull the last 3 tokens as date/start/end.
            title = ", ".join(args[:-3])
            date_str, start_time, end_time = args[-3:]
            CalendarAccess.current().create(title, date_str, start_time, end_time, calendar_name)
            return ""
        except Exception as e:
            return f"create_event failed: {e}"

    _DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

    @classmethod
    def _split_title(cls, args: list[str], command: str) -> tuple[str, list[str]]:
        """The title and what follows it: the title is everything before the first date
        token, rejoined when the LLM under-quoted a title with a comma in it."""
        first_date = next((i for i, a in enumerate(args) if cls._DATE_RE.match(a)), None)
        if not first_date:
            raise ValueError(f"{command} failed: expected a title followed by its date (YYYY-MM-DD)")
        return ", ".join(args[:first_date]), args[first_date:]

    def cmd_delete_event(self, *args: str):
        self.background_command(self._run_delete_event, list(args))

    @classmethod
    def _run_delete_event(cls, *args: str) -> str:
        """`delete_event(title, date, calendar = "")`."""
        try:
            args = [a.strip() for a in args if a.strip()]
            title, rest = cls._split_title(args, "delete_event")
            if len(rest) > 2:
                return "delete_event failed: expected title, date and at most a calendar name"
            calendar_name = rest[1].strip("'\"") if len(rest) > 1 else ""
            return CalendarAccess.current().delete(title, rest[0], calendar_name)
        except Exception as e:
            return f"delete_event failed: {e}"

    def cmd_move_event(self, *args: str):
        self.background_command(self._run_move_event, list(args))

    @classmethod
    def _run_move_event(cls, *args: str) -> str:
        """`move_event(title, date, new_date, start_time = "", end_time = "", calendar = "")`:
        the two dates follow the title, then both times or neither, then the calendar."""
        try:
            args = [a.strip() for a in args if a.strip()]
            title, rest = cls._split_title(args, "move_event")
            if len(rest) < 2 or not cls._DATE_RE.match(rest[1]):
                return "move_event failed: expected title, date and new date (YYYY-MM-DD), then optionally start and end time"
            date_str, new_date, rest = rest[0], rest[1], rest[2:]
            times = [t for t in rest[:2] if cls._TIME_RE.match(t)]
            if len(times) == 1:
                return "move_event failed: give both the start and the end time, or neither to keep the event's own"
            rest = rest[len(times):]
            if len(rest) > 1:
                return "move_event failed: expected at most a calendar name after the times"
            calendar_name = rest[0].strip("'\"") if rest else ""
            start_time, end_time = times if times else ("", "")
            return CalendarAccess.current().move(title, date_str, new_date, start_time, end_time, calendar_name)
        except Exception as e:
            return f"move_event failed: {e}"

    def cmd_load_calendar(self, *names: str):
        self.background_command(self._run_load_calendar, list(names))

    @staticmethod
    def _run_load_calendar(*names: str) -> str:
        """The named calendars over the window the prompt's calendar section covers."""
        names = [n for n in names if n and n.strip()]
        if not names:
            return "load_calendar failed: expected a calendar's name"
        try:
            return CalendarAccess.current().load(names)
        except Exception as e:
            return f"load_calendar failed: {e}"

    def cmd_schedule_wakeup(self, parameter_string: str):
        # Just AFTER the wanted time, otherwise the AI may see it as not yet due.
        AutonomousActionManager.get_instance().schedule(float(parameter_string) + 0.1)

    def cmd_caffeinate(self, parameter_string: str):
        AutonomousActionManager.get_instance().caffeinate()

    @staticmethod
    def _media_tag(photo: dict) -> str:
        """The kind tag shown next to a search hit: screenshots and videos (with their length)."""
        photo_type = photo.get("photo_type") or ""
        if "screenshot" in photo_type:
            return " (screenshot)"
        if photo_type.startswith("video"):
            duration = photo.get("duration_seconds")
            return f" ({photo_type}, {duration:.0f}s)" if duration else f" ({photo_type})"
        return ""

    def cmd_search_history(self, *args: str):
        self.background_command(self._run_search_history, list(args))

    @staticmethod
    def _run_search_history(*args: str) -> str:
        from datetime import datetime
        query = args[0].replace("str = ", "").replace("str=", "").strip() if args else ""
        sort = "relevance"
        if len(args) > 1:
            sort = args[1].replace("str = ", "").replace("str=", "").strip().lower()
            if sort not in FloxyDatabase.HISTORY_SORT_OPTIONS:
                info(f"Invalid sort '{sort}', falling back to relevance")
                sort = "relevance"
        if not query:
            return "No query provided for history search."

        db = FloxyDatabase.get_instance()

        entries = []
        seen_content = set()

        for r in db.search_history(query, sort=sort, limit=30, skip_command_result=is_reference_result):
            content = r["content"]
            if content in seen_content:
                continue
            seen_content.add(content)
            if len(content) > 600:
                content = content[:600] + "..."
            source_tag = f" ({r['source']})" if r.get("source") else ""
            location_tag = f" [{r['location']}]" if r.get("location") else ""
            date_str = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
            entries.append((
                r["timestamp"],
                r.get("fts_relevance", 0),
                f"[{date_str}]{location_tag} {r['role']}{source_tag}: {content}"
            ))

        photo_count = 0
        for r in db.search_photos(query, limit=5, sort_by="relevance"):
            photo_count += 1
            ts = r.get("creation_date", 0)
            date_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else ""
            location = r.get("location_text") or "Unknown location"
            pretty = r.get("pretty_score", 0)
            family = r.get("family_importance_score", 0)
            persons_tag = f' [{r["persons"]}]' if r.get("persons") else ""
            entries.append((
                ts,
                r.get("fts_relevance", 0),
                f"[{date_str}] photo#{r['id']}: {r['short_description']}{Commands._media_tag(r)} ({location}) [pretty: {pretty}, family: {family}]{persons_tag}"
            ))

        if not entries:
            return f'No history entries or photos found matching "{query}".'

        if sort == "oldest":
            entries.sort(key=lambda e: e[0])
        elif sort == "newest":
            entries.sort(key=lambda e: e[0], reverse=True)
        else:
            entries.sort(key=lambda e: e[1], reverse=True)

        info(f"History search for '{query}' returned {len(entries) - photo_count} history + {photo_count} photo results")
        return "\n".join(e[2] for e in entries)

    def cmd_show_history(self, *args: str):
        self.background_command(self._run_show_history, list(args))

    @staticmethod
    def _run_show_history(*args: str) -> str:
        from datetime import datetime
        if len(args) < 2:
            return "show_history failed: expected two parameters (from, to) in YYYY-MM-DD HH:MM format."
        from_str = args[0].strip()
        to_str = args[1].strip()

        try:
            from_dt = datetime.strptime(from_str, "%Y-%m-%d %H:%M")
            to_dt = datetime.strptime(to_str, "%Y-%m-%d %H:%M")
        except ValueError:
            return "show_history failed: timestamps must be in YYYY-MM-DD HH:MM format."

        from_ts = from_dt.timestamp()
        to_ts = to_dt.timestamp()

        db = FloxyDatabase.get_instance()
        results = db.get_history_range(from_ts, to_ts, skip_command_result=is_reference_result)

        if not results:
            return f'No history entries found between {from_str} and {to_str}.'

        lines = []
        seen_content = set()
        for r in results:
            content = r["content"]
            if content in seen_content:
                continue
            seen_content.add(content)
            if len(content) > 600:
                content = content[:600] + "..."
            source_tag = f" ({r['source']})" if r.get("source") else ""
            location_tag = f" [{r['location']}]" if r.get("location") else ""
            date_str = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
            lines.append(f"[{date_str}]{location_tag} {r['role']}{source_tag}: {content}")

        info(f"show_history({from_str} -> {to_str}) returned {len(lines)} entries")
        return "\n".join(lines)

    def cmd_send_email(self, *args: str) -> str:
        to, subject, body, account_name, files_argument = self._mail_arguments(args)
        if not to or not subject or not body:
            return "send_email failed: expected 'to, subject, body' parameters"
        files = []
        if files_argument:
            files, problem = FileShelf.shared().resolve(files_argument)
            if problem:
                info(f"send_email: {problem}")
                return f"send_email failed: {problem}"
            info(f"send_email: attaching {', '.join(f.label() for f in files)}")
            return self._email_provider.send(to, subject, body, account_name, files=files)
        return self._email_provider.send(to, subject, body, account_name)

    def _mail_arguments(self, args: tuple) -> tuple[str, str, str, str, str]:
        """`send_email`'s arguments as `(to, subject, body, account, files)`. The files and the
        account are taken from the tail by what they are — ids of files, the name of an account —
        in either order, ids split at their commas all of them, an optional argument left empty in
        front of them skipped; whatever is
        left after the subject is the body, an under-quoted one put back together."""
        access = self._email_provider
        shelf = FileShelf.shared()
        args = list(args)
        account_name = files = ""
        while len(args) > 3:
            tail = args[-1].strip()
            if not tail:
                args.pop()
            elif shelf.is_refs(tail):
                # Ids split at their commas arrive as several arguments: each is the files'.
                files = (args.pop().strip().strip("'\"") + " " + files).strip()
                trace(f"send_email: files {files!r} taken from the tail of the arguments")
            elif not account_name and access.named(tail) is not None:
                account_name = args.pop().strip().strip("'\"")
                trace(f"send_email: sending from the named account {account_name!r}")
            else:
                break
        if len(args) < 3:
            return "", "", "", account_name, files
        # LLM emits literal "\n" escape sequences — turn them into real newlines.
        body = normalize_llm_escapes(", ".join(args[2:]).strip())
        return args[0].strip(), args[1].strip(), body, account_name, files

    def refuse_send_email(self, *args: str) -> str:
        """Why the mail cannot go, asked before the owner is shown its card: a file that is not
        kept, or files heavier than the sending account carries. '' when nothing stands in the way."""
        _to, _subject, _body, account_name, files_argument = self._mail_arguments(args)
        if not files_argument:
            return ""
        files, problem = FileShelf.shared().resolve(files_argument)
        if not problem:
            problem = self._email_provider.files_problem(files, account_name)
        if problem:
            info(f"send_email refused before its approval: {problem}")
            return f"send_email failed: {problem}"
        return ""

    def card_send_email(self, *args: str) -> Optional[ApprovalCard]:
        """The mail as it will go: the account's own address, the recipient, the subject, the
        body and the files."""
        to, subject, body, account_name, files_argument = self._mail_arguments(args)
        if not to:
            return None
        account = self._email_provider.sender(account_name)
        sender = (account.address or account.name) if account is not None else ""
        files = FileShelf.shared().resolve(files_argument)[0] if files_argument else []
        info(f"send_email: approval card from {sender or 'no account'} to {to}, {len(files)} file(s)")
        return ApprovalCard(source="mail", label="Mail", heading=subject,
                            fields=(("From", sender),) * bool(sender) + (("To", to),),
                            body=body, files=self.shelf_rows(files), approve="Send", deny="Don't send")

    def cmd_fetch_camera_images(self, *names: str):
        """Stills from every camera of every enabled camera integration, or from the cameras
        the arguments name (substring match)."""
        only = [n.strip() for n in names if n and n.strip()] or None
        # background_command splats a list into positional arguments: the one list goes in a tuple
        self.background_command(self._fetch_all_camera_images, (only,))

    @staticmethod
    def _provider_snapshots(provider, only) -> list:
        try:
            blocks = provider.fetch_snapshots(only)
            info(f"Cameras: {provider.name} returned {sum(1 for b in blocks if b.get('type') == 'image')} image(s)")
            return blocks
        except Exception as e:
            error(f"Cameras: {provider.name} snapshot fetch failed: {e}")
            return []

    CAMERA_LINE = "Camera: "

    @staticmethod
    def _shelve_stills(blocks: list) -> list:
        """Each still on the file shelf, its label added to the `Camera:` line the provider put
        after the image — in front of a warning that line may end in. The providers are
        untouched, and a still the shelf did not take keeps its line as it came."""
        shelved_count = 0
        for image, line in zip(blocks, blocks[1:]):
            text = line.get("text", "") if line.get("type") == "text" else ""
            if image.get("type") != "image" or not text.startswith(Commands.CAMERA_LINE):
                continue
            name, mark, warning = text[len(Commands.CAMERA_LINE):].partition(" ⚠️")
            source = image.get("source") or {}
            media_type = source.get("media_type", "image/jpeg")
            try:
                raw = base64.b64decode(source.get("data", ""))
            except Exception as e:
                trace(f"Cameras: the still of {name} is not base64 ({e}) — not shelved")
                continue
            filename = f"{name.strip().replace('/', '-')}{'.png' if 'png' in media_type else '.jpg'}"
            shelved = FileShelf.shared().put(raw, filename, media_type, origin=f"the {name.strip()} camera")
            if shelved is not None:
                line["text"] = f"{Commands.CAMERA_LINE}{name} — {shelved.label()}{mark}{warning}"
                shelved_count += 1
        trace(f"Cameras: {shelved_count} still(s) on the file shelf")
        return blocks

    @staticmethod
    def _fetch_all_camera_images(only) -> object:
        from concurrent.futures import ThreadPoolExecutor

        providers = cameras.active()
        if not providers:
            return cameras.no_provider_hint()
        with ThreadPoolExecutor(max_workers=len(providers)) as pool:
            futures = [pool.submit(Commands._provider_snapshots, p, only) for p in providers]
            results = [block for f in futures for block in f.result()]

        if not results:
            if only:
                known = [name for p in providers for name in p.camera_names()]
                info(f"Cameras: nothing matched {only}; the cameras are {known}")
                return (f"No camera matches {', '.join(only)}. The cameras: {', '.join(known)}." if known
                        else f"No camera matches {', '.join(only)}, and no camera is reachable right now.")
            return "No camera images available."

        Commands._shelve_stills(results)
        results.insert(0, {"type": "text", "text": "Here are the current camera images from around the house:"})
        return results

    # --- The cars: every VehicleProvider's, resolved per call through the fleet ---

    @staticmethod
    def _car_label(vehicle_id: str) -> str:
        return vehicle_id.strip() or "the car"

    @staticmethod
    def _run_car_action(vehicle_id: str, verb: str, *args) -> str:
        """Resolve the car and run one provider action on it. The text for the LLM: nothing
        when it is done — the provider's line says only what the LLM asked for, so its own
        reply stands and no round follows — or why it failed: no provider ready, an id that
        names no car, a brand that refuses."""
        fleet = vehicles.fleet()
        if not fleet.providers:
            return vehicles.no_provider_hint()
        try:
            provider, spec = fleet.resolve(vehicle_id)
            info(f"Cars: {verb} on {spec.label} through {provider.name}")
            result = getattr(provider, verb)(spec, *args)
            info(f"Cars: {provider.name} — {result}")
            return ""
        except vehicles.VehicleError as e:
            info(f"Cars: {verb} failed — {e}")
            return f"Car command failed: {e}"

    def _car_command(self, vehicle_id: str, verb: str):
        self.background_command(lambda p: self._run_car_action(p, verb), vehicle_id)

    def cmd_car_max_defrost(self, parameter_string: str):
        self._car_command(parameter_string, "max_defrost")

    def cmd_car_climate_on(self, parameter_string: str):
        self._car_command(parameter_string, "climate_on")

    def cmd_car_climate_off(self, parameter_string: str):
        self._car_command(parameter_string, "climate_off")

    def cmd_car_open_trunk(self, parameter_string: str):
        self._car_command(parameter_string, "open_trunk")

    @staticmethod
    def _navigation_args(args: tuple) -> tuple[str, str]:
        """(vehicle_id, destination) from the LLM's arguments: the vehicle leads and the rest
        is the destination, re-joined so an unquoted address keeps its commas; a lone argument
        is a destination for the default car."""
        parts = [a.strip() for a in args if a and a.strip()]
        if len(parts) == 1:
            return "", parts[0]
        return (parts[0] if parts else ""), ", ".join(parts[1:])

    def cmd_car_navigate(self, *args: str):
        vehicle_id, destination = self._navigation_args(args)
        if not destination:
            return "car_navigate failed: expected 'vehicle_id, destination' parameters"
        self.background_command(lambda v, d: self._run_car_action(v, "navigate_to", d), (vehicle_id, destination))

    # --- Music: every MusicSystem's zones, resolved per call through the speakers ---

    VOLUME_STEP = 4

    def _music_action(self, command: str, room: str, action, house: Optional[music.Speakers] = None) -> Optional[str]:
        """Resolve the room to its system and zone and run one action there: None when it is
        done (the action is its own answer), else the command's error for the LLM — no system
        ready, a room that is no zone, the system's own failure."""
        house = house or music.speakers()
        if not house.systems:
            return f"{command} failed: {music.no_system_hint()}"
        try:
            system, zone = house.resolve(room)
        except music.MusicError as e:
            info(f"Music: {command} — {e}")
            return f"{command} failed: {e}"
        info(f"Music: {command} in {zone} through {system.name}")
        problem = action(system, zone)
        if problem:
            info(f"Music: {command} in {zone} failed — {problem}")
            return f"{command} failed: {problem}"
        return None

    def cmd_play(self, parameter_string: str):
        return self._music_action("play", parameter_string, lambda system, zone: system.play(zone))

    def cmd_pause(self, parameter_string: str):
        return self._music_action("pause", parameter_string, lambda system, zone: system.pause(zone))

    def cmd_next(self, parameter_string: str):
        return self._music_action("next", parameter_string, lambda system, zone: system.next_track(zone))

    def cmd_volume_up(self, parameter_string: str):
        return self._music_action("volume_up", parameter_string,
                                  lambda system, zone: system.adjust_volume(zone, self.VOLUME_STEP))

    def cmd_volume_down(self, parameter_string: str):
        return self._music_action("volume_down", parameter_string,
                                  lambda system, zone: system.adjust_volume(zone, -self.VOLUME_STEP))

    def cmd_play_music(self, *args: str):
        if len(args) < 2:
            return "play_music failed: expected 'zone, id' parameters"
        room, music_id = args[0].strip(), args[1].strip()
        house = music.speakers()

        def play(system, zone):
            owner = house.owner_of_id(music_id)
            if owner is not None and owner is not system:
                return f"{music_id} is from the {owner.name} lists, and {zone} is a {system.name} zone"
            return system.play_id(zone, music_id)
        return self._music_action("play_music", room, play, house)

    def cmd_search_music(self, parameter_string: str):
        self.background_command(SpotifyAccount.get_instance().search, parameter_string)

    # --- the ChatGPT plan's sign-in (cloud_backend: chatgpt_plan): a code out, a note when it is typed ---

    def cmd_chatgpt_login(self, parameter_string: str = ""):
        """Starts the device-code sign-in of an install that has none: the code and the address
        to type it at come back as the command's result, which the LLM relays in a chat; the
        wait for the owner runs on a thread of its own and ends in a system note. An install
        that is signed in is told so — replacing a sign-in is the owner's //chatgpt_login."""
        from . import ChatGPTSignIn   # nothing of the sign-in is loaded on an install that never runs it
        self.background_command(ChatGPTSignIn.ask, (self.asked_from_chat(),), lane=self.CONFIG_LANE)

    # --- the household's Spotify sign-in: the URL out, the address the browser lands on back in ---

    SPOTIFY_NOTE_SOURCE = "Spotify"

    def cmd_spotify_login(self, parameter_string: str):
        """Starts the flow: the sign-in URL and what to do with it come back as the command's
        result, which the LLM relays; when no chat asked (voice), a system note puts the link
        in the chats too, since a link cannot be heard."""
        self.background_command(self._run_spotify_login, (self.asked_from_chat(),), lane=self.CONFIG_LANE)

    def cmd_spotify_login_code(self, parameter_string: str):
        """Finishes the flow with the whole address the browser landed on; the outcome is the
        command's result, and a note to the chats only when no chat asked."""
        pasted = parameter_string.strip().strip("\"'`").strip()
        if not pasted:
            return 'spotify_login_code failed: paste the address the browser landed on, e.g. spotify_login_code("http://127.0.0.1:8888/callback?code=...&state=...")'
        self.background_command(self._run_spotify_login_code, (pasted, self.asked_from_chat()), lane=self.CONFIG_LANE)

    @staticmethod
    def _spotify_unavailable(command: str) -> str:
        """Why the Spotify sign-in cannot run now, "" when it can: it serves the speaker systems,
        so one must be on."""
        if music.active():
            return ""
        hint = music.no_system_hint()
        info(f"{command}: no speaker system ready — {hint}")
        return hint

    def _run_spotify_login(self, from_chat: bool = False) -> str:
        if problem := self._spotify_unavailable("spotify_login"):
            return problem
        try:
            sign_in = SpotifyAccount.get_instance().login_begin()
        except Exception as e:   # no client id or secret
            info(f"spotify_login: {e}")
            return f"spotify_login failed: {e}"
        text = (f"Spotify sign-in: {sign_in.instructions} into the chat as "
                f'spotify_login_code("<the pasted address>") (quote it). The link is valid for about ten minutes.')
        if from_chat:
            trace("spotify_login: a chat asked, the reply carries the link — no note pushed")
        else:
            system_note(self.SPOTIFY_NOTE_SOURCE, text)
        return text

    def _run_spotify_login_code(self, pasted: str, from_chat: bool = False) -> str:
        if problem := self._spotify_unavailable("spotify_login_code"):
            return problem
        account = SpotifyAccount.get_instance()
        try:
            failure = account.login_finish(pasted)
        except Exception as e:
            failure = f"{type(e).__name__}: {e}"
        if failure:
            info(f"spotify_login_code: not signed in — {failure}")
            return f"Spotify sign-in did not complete: {failure}"
        user = account.user_name()
        text = "Spotify: signed in" + (f" as {user}" if user else "") + ". "
        problem = account.library_error()
        if problem:
            info(f"spotify_login_code: signed in, but the playlist library did not load — {problem}")
            text += (f"The playlist library could not be loaded yet ({problem}); it is tried again every "
                     f"{music.LIBRARY_REFRESH_SECONDS // 60} minutes, and the S- ids appear in "
                     "MUSIC once it has.")
        else:
            listed, total = len(account.playlists()), account.playlists_total()
            text += (f"{listed} of the account's {total} playlists appear in MUSIC (ids S-0, "
                     "S-1, …) within a minute — read them from the section before naming one — and can be "
                     "started with play_music.")
        if from_chat:
            trace("spotify_login_code: a chat asked, the reply says it — no note pushed")
        else:
            system_note(self.SPOTIFY_NOTE_SOURCE, text)
        return text

    def cmd_self_analysis(self, parameter_string: str):
        return self._deliver_analysis("self_analysis", "Self-analysis",
                                      CodeQualityMaintainer.analyze_code, parameter_string)

    def cmd_cost_analysis(self, window: str = ""):
        """`cost_analysis(window)`: where the LLM spend of the window (24h by default) went,
        the keep-cost-analysis skill run by Claude Code; the summary is delivered like a
        self-analysis report."""
        return self._deliver_analysis("cost_analysis", "Cost analysis",
                                      CodeQualityMaintainer.analyze_cost, window.strip().strip("\"'`"))

    def _deliver_analysis(self, command: str, title: str, job, params: str):
        """Runs a Claude Code analysis in the background and delivers its report: pushed to
        the chats, and handed to the LLM whole as a `command` row."""
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"{command} not started: {reason}")
            return reason

        def _run_and_deliver(params):
            try:
                report = job(params)
                trace(f"Received {title.lower()} report from Code Quality Maintainer")
                fine(f"Report: {report}")
                # The chats get the report in their dialect, the console included; the LLM
                # gets the markdown whole as a `command` row — never cut at render time, unlike
                # an assistant row, which keeps 2000 characters of a report the toolkit tells
                # the LLM to feed into a fix or an issue — and the console's Home tab, which
                # hides command rows, draws the pushed copy instead.
                sent = notifier().send_message(f"{title} report:\n\n{notifier().markdown_to_html(report)}")
                aam = AutonomousActionManager.get_instance()
                prompt_manager = aam.prompt_manager if aam else None
                # "[Self-analysis complete]" is the tag the LLM keys off; keep it first.
                delivery = "" if sent else f" ({NO_NOTIFICATION_CHANNEL})"
                if prompt_manager is not None:
                    prompt_manager.add_command_result(f"[{title} complete]{delivery}\n{report}")
                else:
                    info(f"{title}: no AutonomousActionManager yet, the report is not in the history")
            except Exception as e:
                error(f"{title} failed: {e}")

        self.fire_and_forget(_run_and_deliver, params)

    def cmd_self_improvement(self, parameter_string: str):
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"self_improvement not started: {reason}")
            return reason
        return self._run_pr_job("Self-improvement", lambda: CodeQualityMaintainer.improve_code(parameter_string))

    def cmd_improve_integration(self, parameter_string: str):
        """`improve_integration(name, request)`: a PR confined to one integration — a fix to
        the named one, or a new one when no integration has that name. The parser hands the
        payload over verbatim (a free-text command), so the name is split off here."""
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"improve_integration not started: {reason}")
            return reason
        name, _, request = normalize_llm_escapes(parameter_string or "").partition(",")
        name, request = name.strip().strip("\"'`"), request.strip().strip("\"'`")
        if not name or not request:
            return "improve_integration failed: expected 'integration name, request' parameters"
        folder = self._integration_folder(name)
        if folder is None:
            near = self._integrations_resembling(name)
            if near:
                # A near miss is the integration misnamed ("Microsoft" for "Microsoft 365"),
                # not a new one: on 2026-10-26 two such jobs ran in new-integration mode and
                # had the fix closed as straying. Ask back instead.
                info(f"improve_integration: no integration named '{name}', but it resembles "
                     f"{', '.join(n for n, _ in near)} — asking back instead of building a new one")
                options = ", ".join(f"'{n}' (the {f} folder)" if f else f"'{n}'" for n, f in near)
                return (f"improve_integration failed: no integration is named '{name}', but {options} "
                        f"{'resembles' if len(near) == 1 else 'resemble'} it. Name the integration as "
                        f"list_integrations shows it (or by its folder); a new integration is built only under a "
                        f"name no existing integration resembles.")
            info(f"improve_integration: no integration named '{name}' and none resembling it — a new one")
        elif IntegrationDirs.local_folder(folder) is not None:
            # A local folder is outside the repository, so no PR can carry a change to it.
            info(f"improve_integration: '{name}' is the local {folder} folder — a job for improve_local_integration")
            return (f"improve_integration failed: '{name}' is a local integration of this install "
                    f"({IntegrationDirs.local_folder(folder)}), outside Keep's repository, so no pull request can "
                    f"change it. improve_local_integration works on it in place.")
        else:
            info(f"improve_integration: '{name}' is the {folder} folder")
        return self._run_pr_job("Integration improvement",
                                lambda: CodeQualityMaintainer.improve_integration(name, folder, request))

    LOCAL_WHOLE_NAMES = frozenset({"all", "*", "local", "directory", "directories"})

    def cmd_improve_local_integration(self, parameter_string: str):
        """`improve_local_integration(integration, request)`: Claude Code works on this
        install's own integration folders outside the checkout (`extra_integration_dirs`) —
        on the named local integration, on a new one, or, named `all` or by a directory,
        on the directories themselves (a git repository for them, a push). No PR: the
        folders are the user's, so the job writes and commits there and the report is the
        result; the server runs the old code until restart_server. Sensitive, since it
        edits code the server runs with no review step between: the user approves the
        request text first (#156 — the assistant's own wording of a request is what Claude
        Code gets)."""
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"improve_local_integration not started: {reason}")
            return reason
        name, _, request = normalize_llm_escapes(parameter_string or "").partition(",")
        name, request = name.strip().strip("\"'`"), request.strip().strip("\"'`")
        if not name or not request:
            return "improve_local_integration failed: expected 'integration name (or all), request' parameters"
        roots = IntegrationDirs.extra_roots()
        if not roots:
            info("improve_local_integration not started: no local integration directory is configured")
            return ("improve_local_integration failed: this install has no local integration directory "
                    "(extra_integration_dirs in config.yaml lists none that exists)")
        if name.lower() in self.LOCAL_WHOLE_NAMES or self._local_root_named(name, roots):
            info(f"improve_local_integration: the work is on the local directories themselves ('{name}')")
            job = lambda: CodeQualityMaintainer.improve_local_integration(request, roots)
        else:
            folder = self._integration_folder(name)
            if folder is not None:
                path = IntegrationDirs.local_folder(folder)
                if path is None:
                    info(f"improve_local_integration: '{name}' is the repository's {folder} folder, not a local one")
                    return (f"improve_local_integration failed: '{name}' is part of Keep itself (the {folder} "
                            f"folder), not a local integration of this install; improve_integration makes a "
                            f"pull request for it.")
                info(f"improve_local_integration: '{name}' is the local folder {path}")
                job = lambda: CodeQualityMaintainer.improve_local_integration(request, roots, name, str(path))
            else:
                near = self._integrations_resembling(name)
                if near:
                    info(f"improve_local_integration: no integration named '{name}', but it resembles "
                         f"{', '.join(n for n, _ in near)} — asking back instead of building a new one")
                    options = ", ".join(f"'{n}' (the {f} folder)" if f else f"'{n}'" for n, f in near)
                    return (f"improve_local_integration failed: no integration is named '{name}', but {options} "
                            f"{'resembles' if len(near) == 1 else 'resemble'} it. Name the integration as "
                            f"list_integrations shows it; a new local integration is built only under a name no "
                            f"existing integration resembles.")
                info(f"improve_local_integration: no integration named '{name}' — a new local one in {roots[0]}")
                job = lambda: CodeQualityMaintainer.improve_local_integration(request, roots, name)
        return self._run_local_job(job)

    @staticmethod
    def _local_root_named(name: str, roots) -> bool:
        """Whether *name* is one of the local directories: its path or its last name
        ("KeepLocal", "~/KeepLocal")."""
        wanted = os.path.expanduser(name.strip().rstrip("/"))
        return any(wanted in (str(root), root.name) for root in roots)

    LOCAL_JOB_LABEL = "Local integration work"

    def _run_local_job(self, job: Callable[[], str]):
        """Run a Claude Code job on the local integration folders in the background and
        deliver its report: pushed to the chats, and summed up in the history as a system
        row with its own time (as `_run_pr_job`), which also tells the LLM the server still
        runs the old code — a changed folder is live after restart_server. Nothing starts
        while the machine lacks what the job needs (`_preflight`)."""
        label = self.LOCAL_JOB_LABEL
        preflight, refusal = self._preflight(label, pull_request=False)
        if refusal:
            return refusal

        def _run_and_deliver(_params):
            try:
                report = job()
                trace(f"Received {label.lower()} report from Code Quality Maintainer")
                fine(f"Report: {report}")
                sent = notifier().send_message(f"{label} report:\n\n{notifier().markdown_to_html(report)}")
                system_note(label, self._local_outcome(report, sent), push=False)
            except Exception as e:
                error(f"{label} failed: {e}")

        self.fire_and_forget(_run_and_deliver, None)
        return self._build_started(label, preflight)

    @classmethod
    def _local_outcome(cls, report: str, sent: bool) -> str:
        """The system row a finished local job leaves: the report's first line and the
        restart the LLM should offer, since a local folder's code is imported at boot."""
        delivery = "" if sent else f" ({NO_NOTIFICATION_CHANNEL})"
        text = (f"[{cls.LOCAL_JOB_LABEL} complete]{delivery} {CodeQualityMaintainer.first_line(report)}\n"
                f"The server runs the old code until restart_server; offer it when the report says code changed.")
        if not sent:
            text += f"\n\nReport:\n{report}"
        return text

    def _integration_folder(self, name: str) -> Optional[str]:
        """The integration folder behind *name* (`src/integrations/<folder>/`), enabled or
        not; None when no registered integration has that name (or is that folder)."""
        monitor = self._integration_monitor()
        return monitor.folder_named(name) if monitor else None

    def _integrations_resembling(self, name: str) -> list[tuple[str, Optional[str]]]:
        """(name, folder) of the registered integrations *name* is a near miss of."""
        monitor = self._integration_monitor()
        return monitor.resembling(name) if monitor else []

    def _run_pr_job(self, label: str, job: Callable[[], tuple[str, Optional[JobPullRequest]]]):
        """Run a Claude Code job that ends in a pull request in the background and deliver its
        report: pushed to the chats, and summed up in the history as a system row with its
        own time (`_pr_outcome`) — never as an assistant row, which the window glued onto
        the reply that made the call (#137). The PR is the one the job found it opened,
        never one the report's text mentions. Nothing starts while the machine lacks what a
        build needs (`_preflight`), and a job started while another has the checkout waits
        for it (`checkout_job`). Returns what the command answers with at once: that refusal,
        or `_build_started`."""
        preflight, refusal = self._preflight(label)
        if refusal:
            return refusal

        def _run_and_deliver(_params):
            try:
                with checkout_job(label):
                    report, pr = job()
                trace(f"Received {label.lower()} report from Code Quality Maintainer"
                      f"{f' with PR #{pr.number}' if pr else ', no PR opened'}")
                fine(f"Report: {report}")
                html_report = notifier().markdown_to_html(report + self._trial_invitation(pr))
                sent = notifier().send_message(f"{label} report:\n\n{html_report}")
                system_note(label, self._pr_outcome(label, report, pr, sent), push=False)
            except Exception as e:
                error(f"{label} failed: {e}")

        self.fire_and_forget(_run_and_deliver, None)
        return self._build_started(label, preflight)

    @staticmethod
    def _preflight(label: str, pull_request: bool = True) -> tuple[BuildPreflight, Optional[str]]:
        """What the server machine lacks for the build about to start, and the command's answer
        when any of it is in the way: every such item at once, so no build is started to find
        the next one out (on 2026-11-17 eleven were, one prerequisite each)."""
        preflight = BuildPreflight.check(pull_request=pull_request)
        if not preflight.blocking:
            return preflight, None
        info(f"{label} not started: the machine lacks {', '.join(u.key for u in preflight.blocking)}")
        return preflight, preflight.refusal(label)

    @staticmethod
    def _build_started(label: str, preflight: BuildPreflight) -> Optional[str]:
        """What a command that has just started a build answers with: nothing, or — on a
        machine with too little memory for one — the warning the LLM passes on while the job
        runs. The job is started either way."""
        if not preflight.advisory:
            return None
        info(f"{label}: started on a machine short of memory for a build, the owner is told")
        return ("The job is started and runs in the background. Tell the user this as well: "
                + " ".join(u.text for u in preflight.advisory))

    @staticmethod
    def _trial_invitation(pr: Optional[JobPullRequest]) -> str:
        """The paragraph under a report whose job opened a PR: the message is pushed to the
        chat as is, no LLM speaks after a job, so the user is invited here to run the PR as a
        trial and send their verdict — a tried PR with the tester's feedback is what the
        developers merge first. "" for a job without a PR."""
        if pr is None:
            return ""
        number = pr.number
        return (f"\n\n**Try it:** say \"try PR #{number}\" and the server runs it as a trial. Then tell me whether it "
                f"works — I post your verdict on the PR. A PR that was tried and has your feedback is much more "
                f"likely to be merged.")

    @staticmethod
    def _pr_outcome(label: str, report: str, pr: Optional[JobPullRequest], sent: bool) -> str:
        """The system row a finished PR job leaves — the PR it opened (number, title line,
        URL) or that none was, so the LLM knows the outcome without the report: the "report
        sent" marker it left before told it nothing, and on 2026-10-11 it took a job for
        still running two hours after the PR was open. Without a chat to deliver to, the
        row carries the whole report. "[<label> complete]" is the tag the LLM keys off;
        keep it first."""
        title = CodeQualityMaintainer.first_line(report)
        delivery = "" if sent else f" ({NO_NOTIFICATION_CHANNEL})"
        if pr is not None:
            text = f"[{label} complete]{delivery} PR #{pr.number} open: {title}"
            if pr.url:
                text += f"\n{pr.url}"
            text += (f"\nThe user was invited to run it with try_pull_request({pr.number}) and to post their verdict "
                     f"with pr_feedback({pr.number}, text).")
        else:
            text = f"[{label} complete]{delivery} no PR was created: {title}"
        if not sent:
            text += f"\n\nReport:\n{report}"
        return text

    def cmd_report_issue(self, parameter_string: str):
        """`report_issue(report)`: Claude Code investigates and files a GitHub issue on the
        repository (or comments on an open one about the same thing); the user gets the link.
        Without a gh login on this machine the issue is drafted instead, and the user gets the
        draft and the link to file it with."""
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"report_issue not started: {reason}")
            return reason

        def _run_and_deliver(params):
            try:
                report, draft = CodeQualityMaintainer.report_issue(params)
                trace("Received the issue report from Code Quality Maintainer")
                fine(f"Report: {report}")
                if draft is not None:
                    sent = False
                    for message in self._issue_draft_messages(draft):
                        sent = notifier().send_message(message, disable_web_page_preview=True) or sent
                    system_note("report_issue", self._draft_outcome(report, draft, sent), push=False)
                    return
                number, url = CodeQualityMaintainer.issue_in(report)
                if url:
                    message = (f"Your issue is now live here: {url}\n\nPlease check it: if you find anything "
                               f"sensitive in it, edit it by hand on GitHub (the old revision can be dropped "
                               f"from the edit history).")
                else:
                    message = f"Issue report:\n\n{notifier().markdown_to_html(report)}"
                sent = notifier().send_message(message)
                system_note("report_issue", self._issue_outcome(report, number, url, sent), push=False)
            except Exception as e:
                error(f"report_issue failed: {e}")

        self.fire_and_forget(_run_and_deliver, parameter_string)

    @staticmethod
    def _issue_draft_messages(draft: IssueDraft) -> list[str]:
        """The messages a drafted issue reaches the user in: what to do, with the link, then the
        draft in `<pre>` blocks of at most DRAFT_BLOCK_LIMIT characters, each a message of its
        own. Separate messages, so a long draft never cuts the link — and blocks the chat need
        not split: a chat splits a long message at newlines with no eye for tags, and a `<pre>`
        cut in two is refused by Telegram and shown as plain text with its escaped `<name>`
        placeholders literal."""
        link, prefilled = draft.link()
        anchor = lambda text: f'<a href="{html_escape(link, quote=True)}">{text}</a>'
        why = draft.why[0].upper() + draft.why[1:]
        if draft.comment_on is not None:
            intro = (f"{why}, so I could not post this myself. Issue "
                     f"#{draft.comment_on} is already about the same thing, so it is drafted as a comment there: "
                     f"read it below, then {anchor(f'open issue #{draft.comment_on}')} and paste it as a comment.")
        elif prefilled:
            intro = (f"{why}, so I could not file this myself. Read the draft "
                     f"below, then {anchor('open it on GitHub')} — the title and the description are filled in, "
                     f"you only submit it.")
        else:
            intro = (f"{why}, so I could not file this myself. Read the draft "
                     f"below, then {anchor('open a new issue on GitHub')} — the title is filled in; copy the "
                     f"description from the block below into it.")
        intro += " Anything private you spot in it, take out before it goes up: the issue is public."
        title = "" if draft.comment_on is not None else f"<b>{html_escape(draft.title)}</b>\n"
        blocks = Commands._draft_blocks(html_escape(draft.body))
        if len(blocks) > 1:
            info(f"report_issue: the draft ({len(draft.body)} characters) goes out in {len(blocks)} blocks")
        return [intro, f"{title}<pre>{blocks[0]}</pre>", *(f"<pre>{block}</pre>" for block in blocks[1:])]

    @staticmethod
    def _draft_blocks(text: str, limit: int = DRAFT_BLOCK_LIMIT) -> list[str]:
        """*text* in pieces of at most *limit* characters, cut at a newline (then a space, then
        hard) so a line stays whole where it can."""
        blocks = []
        while len(text) > limit:
            cut = text.rfind("\n", 0, limit)
            if cut < 1:
                cut = text.rfind(" ", 0, limit)
            if cut < 1:
                cut = limit
            blocks.append(text[:cut])
            text = text[cut:].lstrip("\n")
        return blocks + [text]

    @staticmethod
    def _draft_outcome(report: str, draft: IssueDraft, sent: bool) -> str:
        """The system row a report_issue job that drafted its issue leaves: that nothing is on
        GitHub yet — the user files the draft — so the LLM never calls it live. "[Issue
        drafted]" is the tag the LLM keys off; keep it first."""
        what = f"a comment on issue #{draft.comment_on}" if draft.comment_on is not None else f"the issue '{draft.title}'"
        if sent:
            return (f"[Issue drafted] {draft.why}, so nothing was filed: the user was sent {what} as a draft, "
                    f"with the link to post it themselves.")
        link, _ = draft.link()
        return (f"[Issue drafted] ({NO_NOTIFICATION_CHANNEL}) {draft.why}, so nothing was filed: {what} is "
                f"drafted below for the user to post themselves at {link}"
                f"\n\nDraft:\n{draft.title}\n{draft.body}\n\nReport:\n{report}")

    @staticmethod
    def _issue_outcome(report: str, number, url, sent: bool) -> str:
        """The system row a finished report_issue job leaves, timed on its own and never
        part of the assistant turn that made the call (#137: rendered as the assistant's
        words, the model called the real link its own invention): the issue's number and
        link (the user was sent the link), or that none was filed and why — the report's
        title line, and the whole report when no chat could show it. "[Issue reported]" /
        "[Issue report complete]" is the tag the LLM keys off; keep it first."""
        delivery = "" if sent else f" ({NO_NOTIFICATION_CHANNEL})"
        if number is not None:
            text = f"[Issue reported]{delivery} issue #{number} is live: {CodeQualityMaintainer.first_line(report)}"
            if url:
                text += f"\n{url}"
        else:
            text = f"[Issue report complete]{delivery} no issue was filed: {CodeQualityMaintainer.first_line(report)}"
        if not sent:
            text += f"\n\nReport:\n{report}"
        return text

    def cmd_leave_own_branch(self, parameter_string: str):
        """`leave_own_branch()`: the server runs a branch of the install's own and the user is
        done there — check the normal branch out again, pull it and restart. On a normal
        branch it answers that there is nothing to leave and restarts nothing."""
        own = CodeQualityMaintainer.own_branch()
        if not own:
            info("leave_own_branch: the server runs no branch of the install's own, nothing to do")
            return (f"The server already runs {CodeQualityMaintainer.target_branch()}, not a branch of this "
                    f"install's own. Nothing was restarted.")

        def _run(_params):
            try:
                result = CodeQualityMaintainer.pull_and_restart(resumes_conversation=True, leave_own_branch=True)
                info(f"Leave own branch ({own}) result: {result}")
                system_note("server", f"Server restart, leaving the branch {own}: {result}")
            except Exception as e:
                error(f"Leaving the own branch {own} failed: {e}")

        self.fire_and_forget(_run, parameter_string)

    def cmd_restart_server(self, parameter_string: str):
        def _run(_params):
            try:
                result = CodeQualityMaintainer.pull_and_restart(resumes_conversation=True)
                info(f"Restart server result: {result}")
                system_note("server", f"Server restart: {result}")
            except Exception as e:
                error(f"Restart server failed: {e}")

        self.fire_and_forget(_run, parameter_string)

    def cmd_backup(self, parameter_string: str = ""):
        self.background_command(Backups.create, ())

    def cmd_list_backups(self, parameter_string: str = "") -> str:
        return Backups.listing()

    def cmd_restore_backup(self, parameter_string: str) -> str:
        """`restore_backup(file)`: the zip, or the folder of a backup's files, is checked and staged
        in the background, then the server relaunches and the start puts it in place
        (common/Backup.py)."""
        name = self._first_argument(parameter_string)
        path = Backups.resolve(name)
        if path is None:
            info(f"restore_backup: no backup '{name}'")
            return f"restore_backup failed: no backup '{name}'. {Backups.listing()}"

        def _run(_params):
            problem = Backups.restore(path)
            if problem:
                system_note("server", f"The restore of {path.name} did not start: {problem}.")
                return
            try:
                CodeQualityMaintainer.restart(f"restoring the backup {path.name}", resumes_conversation=True)
            except Exception as e:
                # The marker must not outlive the relaunch it was staged for: a later start would apply it.
                error(f"restore_backup: the restart failed, taking the staged restore back: {type(e).__name__}: {e}")
                Backup.unstage()
                system_note("server", f"The restore of {path.name} did not start: the server could not restart ({e}).")

        self.fire_and_forget(_run, parameter_string)
        return f"Restoring {path.name}: the current state is backed up first, then the server restarts."

    def cmd_try_pull_request(self, parameter_string: str):
        """`try_pull_request(number)`: run one of the install's own open PRs as a trial. The
        vetting answers at once (a refusal is the command result); the fetch, the pip sync and
        the restart follow in the background and report through a system note, as a restart does."""
        from assistant.agents.PullRequestTrial import PullRequestTrial, TrialRefused, parse_number
        number = parse_number(parameter_string)
        if number is None:
            return "try_pull_request failed: expected the pull request's number"
        reason = CodeQualityMaintainer.unavailable_reason()
        if reason:
            info(f"try_pull_request not started: {reason}")
            return reason
        try:
            pr = PullRequestTrial.vet(number)
        except TrialRefused as e:
            info(f"try_pull_request: PR #{number} refused — {e}")
            return f"Cannot try PR #{number}: {e}."

        def _run(_params):
            try:
                result = PullRequestTrial.start(number)
                info(f"try_pull_request result: {result}")
                system_note("server", f"PR trial: {result}")
            except Exception as e:
                error(f"try_pull_request failed: {e}")
                system_note("server", f"PR trial of #{number} failed: {e}")

        self.fire_and_forget(_run, parameter_string)
        return f"PR #{number} ({pr.get('title', '')}) checked out for a trial, the server is switching to it and restarting."

    def cmd_pr_feedback(self, *args: str) -> str:
        """`pr_feedback(number, text)`: post the user's verdict on a PR as a comment. Without a
        number the tried PR is meant; the text may carry commas, so the rest of the arguments
        are the text."""
        from assistant.agents.PullRequestTrial import PullRequestTrial, parse_number
        args = [a for a in args if a is not None]
        number = parse_number(args[0]) if args else None
        text = ", ".join(a.strip() for a in (args[1:] if number is not None else args))
        if number is None:
            trial = PullRequestTrial.current()
            if trial is None:
                return "pr_feedback failed: expected 'number, text' — no PR is being tried, so the number is needed"
            number = trial.number
        if not text.strip():
            return "pr_feedback failed: nothing to post"
        self.background_command(PullRequestTrial.feedback, (number, text))

    def cmd_execute(self, parameter_string: str) -> str:
        return home.active().execute(self._home_name(parameter_string))

    def cmd_vault_add(self, *args: str) -> str:
        """Files a value the user has already said out loud into the vault, so every later
        request (and the history that already holds it) is redacted from here on."""
        if len(args) < 3:
            return "vault_add failed: expected 'kind, description, value' parameters"
        kind, description = args[0].strip().lower(), args[1].strip()
        # An unquoted value with commas in it arrives split — the rest of the args are the value.
        value = ", ".join(a.strip() for a in args[2:])
        if kind not in KINDS:
            return f"vault_add failed: unknown kind '{kind}', expected one of {', '.join(KINDS)}"
        if not description or not value:
            return "vault_add failed: description and value must not be empty"
        vault = Vault.get_instance()
        if not vault.enabled:
            error(f"vault_add: vault disabled — {vault.error}")
            return f"vault_add failed: the vault is disabled ({vault.error})"
        try:
            secret = vault.add(kind, description, value)
        except DuplicateSecret as e:
            # The value is in the vault, which is what was asked — not a failure. The id is
            # in the prompt's vault section, so the LLM needs nothing back here.
            info(f"vault_add: value already vaulted as '{e.existing_id}' — nothing new stored")
            return ""
        except VaultError as e:
            return f"vault_add failed: {e}"
        info(f"vault_add: stored '{secret.id}' ({kind}) — redacted from the next request on")
        return ""

    def cmd_vault_request(self, *args: str) -> str:
        """Asks the user for a value through a masked prompt in the chat UIs and files it in
        the vault; the LLM only ever gets the placeholder back. The wait runs as a background
        command so its outcome reaches the LLM as a plain reply, not an error report."""
        if len(args) < 2:
            return "vault_request failed: expected 'kind, description' parameters"
        kind = args[0].strip().lower()
        # An unquoted description with commas in it arrives split — the rest of the args are the description.
        description = ", ".join(a.strip() for a in args[1:])
        if kind not in KINDS:
            return f"vault_request failed: unknown kind '{kind}', expected one of {', '.join(KINDS)}"
        if not description:
            return "vault_request failed: description must not be empty"
        vault = Vault.get_instance()
        if not vault.enabled:
            error(f"vault_request: vault disabled — {vault.error}")
            return f"vault_request failed: the vault is disabled ({vault.error})"
        # Captured now, on the command worker: by the time the bg worker runs, another
        # request may have replaced _current_context. The prompt opens only in this chat.
        ctx = self._current_context
        source = getattr(ctx, "source", None)
        conversation = getattr(ctx, "conversation", None)
        self.background_command(self._run_vault_request, (kind, description, source, conversation))

    def _run_vault_request(self, kind: str, description: str, source=None, conversation=None) -> str:
        """Runs on the bg command worker: blocks in the notifier until the user answered the
        prompt (or cancelled / timed out). The value only ever exists inside `accept`.
        *source*/*conversation* are the asking request's, so the prompt opens in that chat."""
        vault = Vault.get_instance()
        outcome: dict = {}

        def accept(value: str) -> str:
            try:
                secret = vault.add(kind, description, value)
            except DuplicateSecret as e:
                outcome["duplicate"] = e.existing_id
                info(f"vault_request: value already vaulted as '{e.existing_id}'")
                return f"Already in the vault as {e.existing_id}"
            except VaultError as e:
                outcome["reason"] = str(e)
                raise SecretRejected(str(e))
            outcome["secret"] = secret
            info(f"vault_request: stored '{secret.id}' ({kind}) — redacted from the next request on")
            return f"Stored as {secret.id} ({secret.masked})"

        decision = notifier().request_secret(title=f"{description} ({kind})", details="", accept=accept,
                                             source=source, conversation=conversation)
        if decision == "accepted":
            if "duplicate" in outcome:
                return (f"That value is already in the vault as {{{{secret:{outcome['duplicate']}}}}} — "
                        f"nothing new was stored.")
            secret = outcome["secret"]
            return (f"Stored as {{{{secret:{secret.id}}}}} ({kind}: {description}). The placeholder stands for the "
                    f"value wherever you write it, a reply included; the entry's name is {secret.id}.")
        info(f"vault_request: {decision} for '{description}' ({kind}) — nothing stored")
        messages = {
            "cancel": "The user cancelled the prompt — nothing was stored.",
            "timeout": "The user did not answer the prompt in time — nothing was stored.",
            "rejected": f"The value was refused ({outcome.get('reason', 'it could not be stored')}) — "
                        "nothing was stored.",
            "unavailable": "No chat interface can show the prompt right now — ask the user to add the value "
                           "in the Vault tab of the console instead.",
        }
        return messages.get(decision, f"vault_request ended with '{decision}' — nothing was stored.")

    # --- self-setup: settings and integrations (plans/SELF_SETUP_PLAN.md) --------------------
    # The LLM never sees config.yaml: it gets key names, set / not set, and the example's text.
    # All four run in the background so their text reaches the LLM as a plain reply.

    _STATE_LABELS = {"ok": "ok", "warning": "warning", "error": "error", "not_configured": "not configured",
                     "disabled": "disabled", "needs_2fa": "needs 2FA", "rate_limited": "rate limited",
                     "unknown": "not checked yet"}
    @staticmethod
    def _setup_activity():
        """A command that changes the setup ran — every command on the CONFIG_LANE (config_set,
        config_request, config_delete, enable / disable / restart_integration, the sign-ins and pairings of the
        integration folders), see background_command: on a young install setup is in progress
        for FTUE_SETUP_GRACE_HOURS more (FirstRun.in_ftue) — the setup toolkit stays preloaded
        and the INTEGRATIONS section stays in the prompt. A read-only command (config_help,
        list_integrations) is not setup activity: the assistant reading the schema a week in
        kept the ~10 KB setup reference in every request for two more days."""
        FirstRun.note_setup_activity()

    # Integrations that are not Integration classes but follow the same switch, with their keys.
    @staticmethod
    def _integration_monitor():
        from assistant.integration.IntegrationMonitor import IntegrationMonitor
        return IntegrationMonitor.get_instance()

    # What a command set in an integration folder (telegram_login, show_photo, search_photos)
    # uses of the core's helpers; it reaches them through its host.
    def integration_monitor(self):
        return self._integration_monitor()

    def state_label(self, state, default: str) -> str:
        return self._STATE_LABELS.get(state, default)

    def describe_restart(self, status: dict, restartable: bool) -> str:
        return self._describe_restart(status, restartable)

    def first_argument(self, p: str) -> str:
        return self._first_argument(p)

    def request_route(self) -> Optional[dict]:
        return self._request_route()

    def asked_from_chat(self) -> bool:
        """Whether a chat asked for the running command — its reply shows there, so a text
        meant for the user's eyes (a sign-in link) needs no note pushed to the chats. False
        for voice, the HTTP clients and an autonomous run. Captured on the command worker,
        like `request_route`."""
        return (self._request_route() or {}).get("conversation") is not None

    def media_tag(self, photo: dict) -> str:
        return self._media_tag(photo)

    @staticmethod
    def _keys_summary(keys: list[dict]) -> str:
        return ", ".join(f"{k['key']}: {k.get('summary') or ('set' if k['set'] else 'not set')}" for k in keys)

    def cmd_list_integrations(self, parameter_string: str = ""):
        self.background_command(self._run_list_integrations, "")

    def _run_list_integrations(self, _="") -> str:
        statuses = self._integration_monitor().describe_all()
        if not statuses:
            info("list_integrations: nothing registered")
            return "No integrations are registered."
        lines = []
        for status in sorted(statuses, key=lambda s: s["name"].lower()):
            line = f"{status['name']} — {self._STATE_LABELS.get(status['state'], status['state'])}"
            if status.get("needs_mac"):
                lines.append(f"{status['name']} — needs macOS: {status['last_error']}")
                continue
            if status["state"] == "disabled":
                line += f'; enable: enable_integration("{status["name"]}")'
                if status.get("setup_after"):
                    line += f' once {status["setup_after"]} is signed in ({status["setup_after_reason"]})'
            if status["last_error"] and status["state"] in ("warning", "error", "needs_2fa", "rate_limited"):
                line += f": {status['last_error'][:450]}"
            if status["state"] == "needs_2fa" and status.get("login_hint"):
                line += f" — {status['login_hint']}"
            if status["last_check_time"]:
                line += f" (checked {self._age(status['last_check_time'])})"
            if status["keys"]:
                line += f" [{self._keys_summary(status['keys'])}]"
            if status.get("accounts"):
                line += f"; accounts: {render_accounts_status(status['accounts'])}"
            if "feed" in status:
                from assistant.integration.FeedRunner import describe_feed_status
                # A disabled feed has no runner to describe, but it is still a feed.
                line += "; feed" if status["state"] == "disabled" else f"; feed: {describe_feed_status(status['feed'])}"
            line += "; restartable" if status["restartable"] else "; needs a server restart to change"
            lines.append(line)
        info(f"list_integrations: {len(lines)} integrations")
        return "\n".join(lines)

    @staticmethod
    def _age(epoch: float) -> str:
        seconds = max(0, int(time.time() - epoch))
        if seconds < 60:
            return f"{seconds}s ago"
        if seconds < 3600:
            return f"{seconds // 60} min ago"
        return f"{seconds // 3600} h ago"

    def cmd_config_help(self, parameter_string: str = ""):
        self.background_command(self._run_config_help, parameter_string.strip().strip('"\''))

    def cmd_show_full_disk_access_setting(self, parameter_string: str = "") -> str | None:
        """Opens System Settings on the Full Disk Access pane, on the Mac's own screen (the first-run
        brief's step 2). Silent when the pane opened — whether the grant is in force is the last line
        of the prompt's integrations section — and the failure as the command's error otherwise."""
        failure = FullDiskAccess.open_settings()
        if failure:
            return f"{failure}. The pane is {FullDiskAccess.SETTINGS_PATH}."
        return None

    def _run_config_help(self, section: str = "") -> str:
        if not section:
            lines = []
            for name in ConfigSchema.sections():
                counts = ConfigStore.section_summary(name)
                lines.append(f"{name} ({counts})" if counts else name)
            info(f"config_help: listed {len(lines)} sections")
            return ("Sections of config.example.yaml (set = config.yaml holds a real value):\n" + "\n".join(lines)
                    + "\n\nconfig_help(section) shows one section with its comments.")
        text = ConfigSchema.section_text(section)
        if text is None:
            info(f"config_help: no section '{section}'")
            return f"No section '{section}' in config.example.yaml. Sections: {', '.join(ConfigSchema.sections())}"
        name = section.strip().lower()
        if not ConfigSchema.leaves(name):
            info(f"config_help: section '{section}' (documentation only, no keys)")
            return text
        info(f"config_help: section '{section}'")
        return f"{text}\n\nCurrently: {ConfigStore.summary([name])}"

    def cmd_config_request(self, parameter_string: str) -> str:
        """Asks the user for one setting through the masked prompt (the vault_request
        machinery with a config-writing accept) — the LLM gets 'saved', never the value."""
        key = ConfigSchema.normalize_key(parameter_string.strip().strip('"\''))
        if not key:
            return "config_request failed: expected a setting key such as imap.accounts[0].password"
        try:
            ConfigStore.check_key(key)
        except ConfigStoreError as e:
            info(f"config_request: refused — {e}")
            return f"config_request failed: {e}"
        if refusal := self._needs_mac(key):
            info(f"config_request: refused — {refusal}")
            return f"config_request failed: {refusal}"
        ctx = self._current_context
        source = getattr(ctx, "source", None)
        conversation = getattr(ctx, "conversation", None)
        self.background_command(self._run_config_request, (key, source, conversation), lane=self.CONFIG_LANE)

    def _run_config_request(self, key: str, source=None, conversation=None) -> str:
        outcome: dict = {}
        entry = ConfigStore.replaced_entry(key)
        replaces = f"This replaces the current entry: {entry}" if entry else (
            "This replaces the current value." if ConfigStore.is_set(key) else "")

        def accept(value: str) -> str:
            try:
                if refusal := build_model_refusal(key, value) or plan_model_refusal(key, value):
                    raise ConfigStoreError(refusal)
                ConfigStore.set_value(key, value)
            except ConfigStoreError as e:
                outcome["reason"] = str(e)
                raise SecretRejected(str(e))
            outcome["saved"] = True
            return f"Saved {key}"

        # What a key the user alone may type grants stands in the prompt in plain words: the
        # model's own account of what is being asked for is not what the user decides on.
        details = " ".join(part for part in (ConfigStore.grants(key), replaces)
                           if part)
        decision = notifier().request_secret(title=f"Setting {key}", details=details, accept=accept,
                                             source=source, conversation=conversation)
        if decision == "accepted":
            return f"{key} saved. {self._restart_hint(key)}"
        info(f"config_request: {decision} for '{key}' — nothing stored")
        messages = {
            "cancel": "The user cancelled the prompt — nothing was saved.",
            "timeout": "The user did not answer the prompt in time — nothing was saved.",
            "rejected": f"The value was refused ({outcome.get('reason', 'it could not be stored')}) — "
                        "nothing was saved.",
            "unavailable": "No chat interface can show the prompt right now — ask the user to open the console "
                           "or Telegram and try again.",
        }
        return messages.get(decision, f"config_request ended with '{decision}' — nothing was saved.")

    RESTART_HINT = "Restart the integration that uses it (restart_integration) for the change to take effect."
    TELEGRAM_RESTART_HINT = 'Run restart_integration("Telegram Chat") for the bot to pick it up — no server restart.'
    # The chat-id lists are read live by the bot (TelegramTransport._live_chat_ids). The FTUE
    # assistant once restarted the bot from the Telegram chat that had just sent its chat id,
    # which killed that very conversation and left its spinner stuck.
    TELEGRAM_LIVE_HINT = "In force from the next message on — the bot reads it live, no restart needed."
    TELEGRAM_RESTART_KEYS = frozenset({"telegram_bot.bot_token", "telegram_bot.link_previews"})
    # The iMessage chat reads its lists and its daily limit at every message; only where its
    # account lives is fixed when the transport is built.
    IMESSAGE_CHAT_RESTART_KEYS = frozenset({"imessage_chat.host", "imessage_chat.host_token"})
    IMESSAGE_CHAT_RESTART_HINT = ('Run restart_integration("iMessage Chat") for the chat to pick it up — no server '
                                  'restart.')
    IMESSAGE_CHAT_LIVE_HINT = ("In force from the next message on — the iMessage chat reads it live. If the chat "
                               'was listed as not configured, restart_integration("iMessage Chat") starts it.')
    SERVER_RESTART_HINT = ("The server reads interfaces.* only at startup — offer restart_server "
                           "(developer toolkit) for the change to take effect.")
    VOICE_ID_HINT = ("The server reads voice_id.* only at startup — offer restart_server "
                     "(developer toolkit) for the change to take effect.")
    # The FTUE assistant once saved api_keys.gemini, found no integration owning it in the
    # listing and concluded the key is read at startup — then offered a server restart mid-setup.
    # The consumers that matter for setup build their LLM on first use, so say so.
    MODEL_KEY_HINT = ("Model-provider key. Photo indexing, video descriptions and any integration enabled "
                      "from now on use it straight away — setup needs no restart.")
    MODEL_PROVIDER_KEYS = frozenset({"openai", "anthropic", "gemini", "grok", "openrouter"})
    DEVELOPER_RELEASE_HINT = ("Takes effect at the next restart_server or nightly update, which checks out master "
                              "(true) or release (false) before pulling — offer the restart if the user wants to "
                              "switch now.")
    TELEMETRY_HINT = ("Telemetry reads it for every event: false is in force from the next event on, "
                      "no restart needed. Switching telemetry.enabled back to true takes a restart_server.")
    BROWSER_APPROVAL_HINT = "Read at each command: in force from the next one on, no restart needed."
    AI_FOOTER_HINT = "Read at each send: in force from the next message on, no restart needed."

    IS_DEVELOPER_HINT = ("Read at each prompt build: the self_improvement toolkit is offered (true) or "
                         "withdrawn (false) from the next turn on, no restart needed.")
    PREPEND_HINT = "Read at each request: in force from the next request on, no restart needed."
    WATCHDOG_HINT = ("Applied now: the launchd agent that relaunches a dead server is installed (true) "
                     "or removed (false), no restart needed.")

    @classmethod
    def _restart_hint(cls, key: str) -> str:
        if key == "developer_release":
            return cls.DEVELOPER_RELEASE_HINT
        if key == "is_developer":
            return cls.IS_DEVELOPER_HINT
        if key == Watchdog.KEY:
            return cls.WATCHDOG_HINT if Platform.is_mac() else cls.WATCHDOG_ON_LINUX
        if key == PREPEND_USER_QUERY_KEY:
            return cls.PREPEND_HINT
        if key == cls.AI_FOOTER_KEY:
            return cls.AI_FOOTER_HINT
        if key == cls.BROWSER_APPROVAL_KEY:
            return cls.BROWSER_APPROVAL_HINT
        if key.startswith("telemetry."):
            return cls.TELEMETRY_HINT
        if key.startswith("interfaces."):
            return cls.SERVER_RESTART_HINT
        if key.startswith("voice_id."):
            return cls.VOICE_ID_HINT
        if key.startswith("telegram_bot."):
            return cls.TELEGRAM_RESTART_HINT if key.split("[", 1)[0] in cls.TELEGRAM_RESTART_KEYS else cls.TELEGRAM_LIVE_HINT
        if key.startswith("imessage_chat."):
            return cls.IMESSAGE_CHAT_RESTART_HINT if key in cls.IMESSAGE_CHAT_RESTART_KEYS else cls.IMESSAGE_CHAT_LIVE_HINT
        if key.startswith("api_keys.") and key.split(".", 1)[1] in cls.MODEL_PROVIDER_KEYS:
            return cls.MODEL_KEY_HINT
        return cls.RESTART_HINT

    def cmd_config_set(self, *args: str) -> str:
        """Writes a value the assistant states itself — a plain setting the user said in the chat,
        or a credential it already holds (an API key it just created in the browser). A credential
        the user has to supply preferably goes through config_request's masked prompt."""
        if len(args) < 2:
            return "config_set failed: expected (key, value), e.g. config_set(\"owner_name\", \"Anna\")"
        key = ConfigSchema.normalize_key(args[0].strip().strip('"\''))
        # An unquoted value with commas arrives split; re-join it like send_imessage does.
        value = ", ".join(args[1:]).strip().strip('"\'')
        try:
            ConfigStore.check_key(key)
            ConfigStore.check_stated(key)
        except ConfigStoreError as e:
            info(f"config_set: refused — {e}")
            return f"config_set failed: {e}"
        if refusal := self._needs_mac(key) or build_model_refusal(key, value) or plan_model_refusal(key, value):
            info(f"config_set: refused — {refusal}")
            return f"config_set failed: {refusal}"
        self.background_command(self._run_config_set, [key, value], lane=self.CONFIG_LANE)

    WATCHDOG_ON_LINUX = ("the watchdog key is for a Mac, where launchd revives a dead server. This server runs "
                         "under systemd, which already restarts it when it dies — nothing to set.")

    @classmethod
    def _needs_mac(cls, key: str) -> Optional[str]:
        """Why *key* is not written on a server that is not a Mac; None on a Mac and for every
        key that means the same everywhere."""
        if Platform.is_mac():
            return None
        if key == Watchdog.KEY:
            return cls.WATCHDOG_ON_LINUX
        what = cls.MAC_ONLY_CONFIG.get(key) or cls.MAC_ONLY_CONFIG.get(key.split(".", 1)[0].split("[", 1)[0])
        return Platform.mac_only(what) if what else None

    def _run_config_set(self, key: str, value: str) -> str:
        interface = ConfigStore.interface_flag(key)
        before = ConfigStore.interface_enabled(interface) if interface else None
        try:
            ConfigStore.set_value(key, value)
        except ConfigStoreError as e:
            info(f"config_set: refused — {e}")
            return f"config_set failed: {e}"
        if key == Watchdog.KEY:
            failure = Watchdog.sync(bool(ConfigManager().get(Watchdog.KEY, False)))
            if failure:
                return f"{key} saved, but it could not be applied: {failure}"
        if interface and ConfigStore.interface_enabled(interface) == before:
            # Telegram and console are on by default: writing "true" for them changes nothing,
            # and the restart hint would send the LLM off to restart_server for no reason.
            info(f"config_set: {key} was already {'on' if before else 'off'} in effect — no restart needed")
            return (f"{key} saved, but the {interface} interface was already {'on' if before else 'off'} "
                    f"(its default) — nothing changes and no restart is needed.")
        return f"{key} saved. {self._restart_hint(key)}"

    def cmd_config_delete(self, parameter_string: str):
        """Takes a key out of config.yaml (its default applies again) or one item out of a list,
        which closes up — what config_set cannot do, since it only ever writes a value."""
        key = ConfigSchema.normalize_key(parameter_string.strip().strip('"\''))
        if not key:
            return "config_delete failed: expected a setting key such as telegram_bot.allowed_chat_ids[2]"
        try:
            ConfigStore.check_delete(key)
        except ConfigStoreError as e:
            info(f"config_delete: refused — {e}")
            return f"config_delete failed: {e}"
        self.background_command(self._run_config_delete, key, lane=self.CONFIG_LANE)

    def _run_config_delete(self, key: str) -> str:
        interface = ConfigStore.interface_flag(key)
        before = ConfigStore.interface_enabled(interface) if interface else None
        was_set = ConfigStore.is_present(key)
        try:
            reply = ConfigStore.delete_value(key)
        except ConfigStoreError as e:
            info(f"config_delete: refused — {e}")
            return f"config_delete failed: {e}"
        if not was_set:
            return reply
        if key == Watchdog.KEY:
            failure = Watchdog.sync(bool(ConfigManager().get(Watchdog.KEY, False)))
            if failure:
                return f"{reply}, but it could not be applied: {failure}"
        if interface and ConfigStore.interface_enabled(interface) == before:
            info(f"config_delete: {key} was already {'on' if before else 'off'} by default — no restart needed")
            return f"{reply}. The {interface} interface stays {'on' if before else 'off'} — no restart is needed."
        return f"{reply}. {self._restart_hint(key)}"

    TELEGRAM_FEED = "Telegram Feed"

    def cmd_restart_integration(self, parameter_string: str):
        name = parameter_string.strip().strip('"\'')
        if not name:
            return "restart_integration failed: expected an integration name from list_integrations"
        self.background_command(self._run_restart_integration, name, lane=self.CONFIG_LANE)

    def _run_restart_integration(self, name: str) -> str:
        monitor = self._integration_monitor()
        result = monitor.restart(name)
        if result is None:
            known = ", ".join(sorted(s["name"] for s in monitor.get_all_statuses()))
            return f"No integration named '{name}'. Known: {known}"
        return self._describe_restart(result["status"], result["restartable"])

    def cmd_enable_integration(self, parameter_string: str):
        """Adds the integration to enabled_integrations by name and rebuilds it — one call,
        so the LLM never juggles list indices (a second index write used to push the first
        name out)."""
        name = parameter_string.strip().strip('"\'')
        if not name:
            return "enable_integration failed: expected an integration name from list_integrations"
        self.background_command(self._run_enable_integration, name, lane=self.CONFIG_LANE)

    def cmd_disable_integration(self, parameter_string: str):
        name = parameter_string.strip().strip('"\'')
        if not name:
            return "disable_integration failed: expected an integration name from list_integrations"
        self.background_command(self._run_disable_integration, name, lane=self.CONFIG_LANE)

    def _run_enable_integration(self, name: str) -> str:
        return self._switch_integration(name, enable=True)

    def _run_disable_integration(self, name: str) -> str:
        return self._switch_integration(name, enable=False)

    def _switch_integration(self, name: str, enable: bool) -> str:
        """Edit enabled_integrations, then restart the integration so the list takes effect now."""
        verb = "enable" if enable else "disable"
        canonical = self._canonical_integration_name(name)
        if canonical is None:
            known = ", ".join(sorted(self._known_integration_names()))
            info(f"{verb}_integration: no integration named '{name}'")
            return f"No integration named '{name}'. Known: {known}"
        needs_mac = next((s for s in self._known_integration_statuses()
                          if s["name"] == canonical and s.get("needs_mac")), None)
        if enable and needs_mac:
            info(f"enable_integration: {canonical} needs macOS, refused")
            return f"enable_integration failed: {needs_mac['last_error']}"
        was_listed = ConfigManager.get_instance().integration_enabled(canonical)
        try:
            changed = (ConfigStore.enable_integration if enable else ConfigStore.disable_integration)(canonical)
        except ConfigStoreError as e:
            info(f"{verb}_integration: refused — {e}")
            return f"{verb}_integration failed: {e}"
        result = self._integration_monitor().restart(canonical)
        if was_listed != enable:
            Telemetry.get_instance().integration_switch(canonical, enable, result["status"]["state"] if result else None)
        else:
            trace(f"{verb}_integration: {canonical} was already {verb}d, no telemetry event")
        if result is None:
            return changed
        text = f"{changed}; {self._describe_restart(result['status'], result['restartable'])}"
        warning = self._setup_order_warning(result["status"]) if enable else None
        if warning:
            text = f"{text}. {warning}"
        note = self._enable_note(canonical) if enable else None
        return f"{text}. {note}" if note else text

    def _enable_note(self, name: str) -> Optional[str]:
        """What the integration itself has to say on being switched on (`Integration.enable_note`)."""
        integration = self._integration_monitor().find(name)
        note = integration.enable_note() if integration else None
        if note:
            info(f"enable_integration: {name} adds a note for the owner: {note}")
        return note

    def _setup_order_warning(self, status: dict) -> Optional[str]:
        """The integration was meant to follow another (`Integration.setup_after`) that is not
        healthy yet, while setup is in progress: what to set up now, with the reason. Outside
        the FTUE the order is the user's business."""
        prerequisite = status.get("setup_after")
        if not prerequisite:
            return None
        if not FirstRun.in_ftue(verbose=False):
            trace(f"enable_integration: {status['name']} follows {prerequisite}, but setup is not in progress — no warning")
            return None
        state = next((s.get("state") for s in self._known_integration_statuses() if s.get("name") == prerequisite), None)
        if state == "ok":
            trace(f"enable_integration: {status['name']} follows {prerequisite}, which is signed in")
            return None
        label = self._STATE_LABELS.get(state, state) if state else "not registered"
        info(f"enable_integration: {status['name']} enabled before {prerequisite} ({label}) — warning the LLM")
        return (f"Note: {status['name']} was meant to be enabled once {prerequisite} is signed in "
                f"({status['setup_after_reason']}), and {prerequisite} is {label} — set {prerequisite} up now")

    def _known_integration_statuses(self) -> list[dict]:
        return self._integration_monitor().get_all_statuses()

    def _known_integration_names(self) -> list[str]:
        return [s["name"] for s in self._known_integration_statuses()]

    def _canonical_integration_name(self, name: str) -> Optional[str]:
        """The name as list_integrations shows it for any spelling the config accepts."""
        from common.ConfigManager import integration_key
        wanted = integration_key(name)
        for known in self._known_integration_names():
            if integration_key(known) == wanted:
                return known
        found = self._integration_monitor().find(name)
        return found.name if found else None

    def _describe_restart(self, status: dict, restartable: bool) -> str:
        if not restartable:
            return f"{status['name']} cannot be restarted from here — restart the server for a config change to apply."
        state = status["state"]
        line = f"{status['name']} restarted: {self._STATE_LABELS.get(state, state)}"
        if status.get("needs_mac"):
            line = f"{status['name']} was not started: {status['last_error']}"
        elif state == "disabled":
            line += f' — not in enabled_integrations; enable_integration("{status["name"]}") adds it'
        elif state == "not_configured":
            missing = [k["key"] for k in ConfigStore.describe_keys(status["config_keys"]) if not k["set"]]
            if missing:
                line += f" — not set: {', '.join(missing)}"
            elif status["last_error"]:
                line += f" — {status['last_error']}"
        elif state == "needs_2fa":
            line += " — " + (status.get("login_hint")
                             or "the login must be completed in the console's tab for it (the code arrives by SMS or email)")
        elif status["last_error"]:
            line += f" — {status['last_error'][:450]}"
        return line

    def cmd_remember(self, parameter_string: str):
        MemoryFile.append(parameter_string)

    def cmd_post_message(self, destination: str = "", *text_parts: str):
        """Say something somewhere other than the asking chat: the owner's chats, a group the
        bot is in, a room. Synchronous and silent on success — the command echo in the owner's
        chat is the audit trail, and a result would cost the model another round; a failure
        comes back as the error so the model can correct the destination in the same turn.
        The text is vault-redacted first: a group or a speaker is not the owner's eyes, and
        VaultLLM may have restored a real value in the reply. The last arguments that are nothing
        but file ids are the files of the post: the text is then the caption, and may be empty."""
        destination = destination.strip().strip("\"'`")
        parts = [part.strip() for part in text_parts if part.strip()]
        files_argument = ""
        # Ids split at their commas arrive as several arguments: each is the files'.
        while parts and FileShelf.shared().is_refs(parts[-1]):
            files_argument = (parts.pop().strip("\"'") + " " + files_argument).strip()
        if files_argument:
            trace(f"post_message: files {files_argument!r} taken from the tail of the arguments")
        # An under-quoted text with commas arrives in pieces: put it back together.
        text = ", ".join(parts)
        if not destination or not (text or files_argument):
            return "post_message failed: expected 'destination, text' — available destinations: " + Destinations.describe()
        files = []
        if files_argument:
            files, problem = FileShelf.shared().resolve(files_argument)
            if problem:
                info(f"post_message: {problem}")
                return f"post_message failed: {problem}"
        redacted = redact_for_storage(text)
        if redacted != text:
            trace(f"post_message: {len(text) - len(redacted)} chars of vault values redacted before sending")
        # The room's speakers must not wait for the very turn that is posting (a spoken
        # "tell the kitchen…" would wait on itself): the context says which turn that is.
        sender = self._current_context
        if files:
            try:
                to_post = self._files_to_post(files)
            except OSError as e:
                error(f"post_message: a file could not be read from the shelf: {e}")
                return "post_message failed: a file could not be read from the shelf — nothing was sent"
            failure = Destinations.send_files(destination, redacted, to_post, sender=sender)
        else:
            failure = Destinations.send(destination, redacted, sender=sender)
        if failure:
            return failure
        reached = Destinations.find(destination)
        if reached.kind == Destinations.KIND_CHAT:
            Reactivation.assistant_wrote()
        if reached.is_asking(sender):
            info(f"post_message: {reached.name!r} is the asking conversation — the post is the turn's reply")
            sender.answered_by_post = True
        return None

    def _files_to_post(self, files: list) -> list[tuple[bytes, str, str]]:
        """The files of a post as a destination takes them: a picture as `send_file` sends one."""
        return [self._picture_to_send(file) if file.kind == KIND_IMAGE else (file.data(), file.name, file.mime_type)
                for file in files]

    # The watch list, the procedures and the memos: the argument handling lives with the stores
    # (the memory curator's command block runs the same commands through them).
    def cmd_load_watch(self, *names: str):
        self.background_command(self._run_load_watch, list(names))

    def _run_load_watch(self, *names: str) -> str:
        """The named watch items in full, splatted like `_run_load_procedure`, with the watch
        toolkit's reference after them unless the window holds it already: an item is loaded
        to be answered about or updated, and the commands that update it live in the toolkit
        (the prompt documents `load_watch` alone). A `load_toolkit("watch")` after this
        points back at the reference, as after any load."""
        names = [n for n in names if n and n.strip()]
        if not names:
            return "load_watch failed: expected an item's name. Open: " + (", ".join(i.name for i in WatchList.items()) or "none")
        items = "\n".join(WatchList.load(name) for name in names)
        return items + self._watch_toolkit_along()

    def _watch_toolkit_along(self) -> str:
        toolkit = Toolkits.by_name(Toolkits.WATCH_TOOLKIT)
        prompt_manager = self._prompt_manager()
        in_window = prompt_manager.message_history.loaded_toolkits(self._current_profile.window) if prompt_manager else {}
        if toolkit is None or toolkit.name in in_window:
            trace(f"load_watch: the {Toolkits.WATCH_TOOLKIT} toolkit is in the {self._current_profile.name} window already")
            return ""
        info(f"load_watch: the {toolkit.name} toolkit comes along ({self._current_profile.name} window)")
        return "\n\n" + ToolkitPreloader.render_load(toolkit, prompt_manager, record=self._current_profile is not AUTONOMOUS)

    def cmd_save_watch(self, *args: str) -> str:
        return WatchList.run("save_watch", list(args))

    def cmd_checked_watch(self, *args: str) -> str:
        return WatchList.run("checked_watch", list(args))

    def cmd_delete_watch(self, *args: str) -> str:
        return WatchList.run("delete_watch", list(args))

    def cmd_load_procedure(self, *names: str):
        self.background_command(self._run_load_procedure, list(names))

    @staticmethod
    def _run_load_procedure(*names: str) -> str:
        """The named procedures, each under its header. Splatted like every list-parameter
        background command (`function(*params)`)."""
        return Procedures.load_all(list(names))

    def cmd_save_procedure(self, *args: str) -> str:
        return Procedures.run("save_procedure", list(args))

    def cmd_delete_procedure(self, *args: str) -> str:
        return Procedures.run("delete_procedure", list(args))

    def cmd_load_memo(self, *names: str):
        self.background_command(self._run_load_memo, list(names))

    @staticmethod
    def _run_load_memo(*names: str) -> str:
        return Memos.load_all(list(names))

    def cmd_save_memo(self, *args: str) -> str:
        return Memos.run("save_memo", list(args))

    def cmd_delete_memo(self, *args: str) -> str:
        return Memos.run("delete_memo", list(args))

    # The unnamed voices the discovery filed: the folder is the contract, VoiceCandidates owns it.
    def cmd_name_voice(self, *args: str) -> str:
        return VoiceCandidates.run("name_voice", list(args))

    def cmd_false_positive(self, parameter_string: str):
        info("We detected a false positive!")

        current_time = time.time()
        Commands.false_positive_timestamps.append(current_time)

        time_window_in_seconds = 10
        five_seconds_ago = current_time - time_window_in_seconds
        recent_count = sum(1 for ts in Commands.false_positive_timestamps if ts > five_seconds_ago)

        trace(f"False positives in last {time_window_in_seconds} seconds: {recent_count}")

        if recent_count >= 2:
            self.report_fp_flood()

    @staticmethod
    def report_fp_flood():
        if Commands.false_positive_reporter is None:
            info("No speech interface — false-positive flood report ignored.")
            return
        note("False positive flood! We're listening to gibberish - reporting to the speech interface.")
        Commands.false_positive_reporter()

    def cmd_turn_on(self, parameter_string: str) -> str:
        return home.active().turn_on(self._home_name(parameter_string))

    def cmd_turn_off(self, parameter_string: str) -> str:
        return home.active().turn_off(self._home_name(parameter_string))

    def cmd_stop(self, parameter_string: str) -> str:
        return home.active().stop(self._home_name(parameter_string))

    def cmd_dim(self, *args: str) -> str:
        if len(args) < 2:
            return "dim failed: expected 'name, level' parameters"
        try:
            level = int(float(args[1].strip().rstrip("%")))
        except ValueError:
            return f"dim failed: '{args[1].strip()}' is not a level"
        return home.active().dim(self._home_name(args[0]), level)

    def fire_and_forget(self, function, params):
        def wrapper():
            try:
                function(params)
            except Exception as e:
                error(f"Error in fire_and_forget thread: {e}")

        threading.Thread(target=wrapper).start()

    # --- background commands -------------------------------------------------------------
    # A command that has to wait on the outside world (a search, a page fetch, IMAP) is
    # handed to a lane instead of running on the command worker. Lanes:
    #   IO_LANE      — runs concurrently, capped by _IO_SLOTS across all Commands instances.
    #                  For independent HTTP / file work: an LLM reply that emits google(),
    #                  search_x() and search_email() together waits for the slowest one,
    #                  not the sum.
    #   BROWSER_LANE — strictly one at a time, in submission order. Every browser command
    #                  drives the one shared Chrome tab (open_url's tier-1 fetch included),
    #                  and interleaving two of them wedges both.
    #   CONFIG_LANE  — strictly one at a time, in submission order. A reply that emits
    #                  config_set("icloud.devices[0].id"), …[1].id and restart_integration
    #                  together only works in that order: each write reads config.yaml back
    #                  before the next, and the restart must see them all (2026-09-08 log:
    #                  run in parallel, seven of eight writes were refused or lost).
    # All lanes feed one batch: results are published together, in submission order, when
    # the last outstanding command of the batch finishes.
    IO_LANE = "io"
    BROWSER_LANE = "browser"
    CONFIG_LANE = "config"
    SERIAL_LANES = frozenset({BROWSER_LANE, CONFIG_LANE})
    MAX_PARALLEL_IO = 5
    _IO_SLOTS = threading.BoundedSemaphore(MAX_PARALLEL_IO)

    # Runs on: command worker thread. Hands the work to a lane thread.
    def background_command(self, function, params, lane: str = IO_LANE):
        echo, self._current_echo = self._current_echo, None
        if lane == self.CONFIG_LANE:
            self._setup_activity()
        with self.bg_lock:
            seq = self._bg_seq
            self._bg_seq += 1
            # _bg_outstanding is the source of truth for "a batch is in flight": the last
            # command out decrements it to zero under this lock and publishes there, so a
            # submit either joins the running batch or starts a fresh one — never lands
            # between the two.
            if self._bg_outstanding == 0:
                self.command_processor.background_command_start()
                # _bg_results is not reset here: an earlier batch of the same reply may have
                # published already, and the next publish must carry its results too. The
                # processor forgets them when the reply is consumed (forget_batch_results).
                self._bg_batch_started = time.time()
                self._bg_batch_count = 0
                self._bg_busy_seconds = 0.0
                self._bg_idle.clear()
            self._bg_outstanding += 1
            if self._current_command_name:
                self._bg_names[seq] = self._current_command_name
            task = (seq, function, params, echo)
            if lane in self.SERIAL_LANES:
                self._serial_queues.setdefault(lane, queue.Queue()).put(task)
                if lane not in self._serial_workers:
                    worker = threading.Thread(target=self._serial_lane_worker, args=(lane,),
                                              name=f"Bg{lane.capitalize()}Worker", daemon=True)
                    self._serial_workers[lane] = worker
                    worker.start()
            else:
                threading.Thread(target=self._io_lane_run, args=(task,),
                                 name=f"BgCommand-{seq}", daemon=True).start()

    def wait_for_background(self, timeout: Optional[float] = None) -> bool:
        """Blocks until every background command of this instance has finished and the
        batch is published. True when idle, False on timeout."""
        return self._bg_idle.wait(timeout)

    def background_outstanding(self) -> int:
        with self.bg_lock:
            return self._bg_outstanding

    def background_submitted(self) -> int:
        """How many commands have been handed to the background so far: a command whose run
        leaves the count as it was ran inline and hands the model nothing on success."""
        with self.bg_lock:
            return self._bg_seq

    # Runs on: its own daemon thread, one per IO_LANE command.
    def _io_lane_run(self, task):
        with self._IO_SLOTS:
            self._run_one(*task)

    # Runs on: a serial lane's daemon thread. Drains that lane's queue in order and
    # retires when it is empty.
    def _serial_lane_worker(self, lane: str):
        tasks = self._serial_queues[lane]
        while True:
            try:
                task = tasks.get_nowait()
            except queue.Empty:
                # Retire atomically: re-check under the lock so a concurrent
                # background_command() either enqueues before we retire (we keep going)
                # or spawns a fresh worker after we've dropped this one.
                with self.bg_lock:
                    if tasks.empty():
                        del self._serial_workers[lane]
                        return
                continue
            self._run_one(*task)
            tasks.task_done()

    # Runs on: a lane thread. Executes one command, completes its chat echo and files
    # its result; the last result of the batch triggers the publish.
    def _run_one(self, seq: int, function, params, echo):
        started = time.time()
        result = None
        failed = True
        try:
            # When the caller passes a list/tuple, splat as positional args so
            # multi-arg helpers (e.g. _run_send_email(to, subject, body)) work.
            if isinstance(params, (list, tuple)):
                result = function(*params)
            else:
                result = function(params)
            failed = False
        except Exception as e:
            # Never let a failing command take the batch down with it — that would leave
            # command_running_in_background stuck True and hang the request. Surface
            # the error to the LLM instead.
            error(f"Background command {getattr(function, '__name__', function)} failed: {e}")
            result = f"Command failed: {e}"
        finally:
            if echo is not None:
                self._complete_echo(echo, describe_completion(started, None if failed else result, failed=failed),
                                    result)
            self._finish_one(seq, result, failed, time.time() - started)

    def _finish_one(self, seq: int, result, failed: bool, elapsed: float):
        with self.bg_lock:
            self._bg_results[seq] = result
            name = self._bg_names.pop(seq, None)
            if failed:
                self.bg_results_contain_error = True
            elif name and not (result.strip() if isinstance(result, str) else result):
                trace(f"Background command {name} finished without output — named as executed in the round's result.")
                self.command_processor.silent_commands.append(name)
            self._bg_batch_count += 1
            self._bg_busy_seconds += elapsed
            self._bg_outstanding -= 1
            if self._bg_outstanding > 0:
                return
            wall = time.time() - self._bg_batch_started
            if self._bg_batch_count > 1:
                info(f"{self._bg_batch_count} background commands done in {wall:.1f}s "
                     f"(would have taken {self._bg_busy_seconds:.1f}s one after another).")
            self._publish_bg_results()
            self.command_processor.background_command_done()
            self._bg_idle.set()

    @staticmethod
    def _complete_echo(echo, detail: str, result=None):
        try:
            if isinstance(echo, OwnEcho):
                echo.complete(detail, result)
            else:
                notifier().complete_command_notification(echo, detail, result)
        except Exception as e:
            error(f"Failed to complete command notification: {e}")

    @property
    def accumulated_bg_results(self) -> list:
        """The batch's results so far, in submission order — the order the LLM emitted
        the commands, whatever order they finished in."""
        return [self._bg_results[k] for k in sorted(self._bg_results)]

    # Runs on: a lane thread, under bg_lock. Publishes everything accumulated since the
    # reply was last consumed as one batch reply — every result, not only this batch's, so
    # the processor can replace its batch part whole. What the synchronous path appended
    # (errors, denials) is the processor's own and goes in front when it composes the reply.
    def _publish_bg_results(self):
        cp = self.command_processor
        contains_error = self.bg_results_contain_error
        results = self.accumulated_bg_results
        list_results = [r for r in results if isinstance(r, list)]
        # The reference text (a toolkit loaded beside a read) goes last, so the round's opening
        # says whether anything in it was read for the user — see is_reference_result.
        str_results = sorted((r for r in results if isinstance(r, str) and r.strip()), key=is_reference_result)
        if str_results and is_reference_result(str_results[-1]) and not is_reference_result(str_results[0]):
            trace("Background results: the reference text is placed after the other results")
        if list_results:
            combined = []
            for lr in list_results:
                combined.extend(lr)
            parts = [b["text"] for b in combined if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
            if str_results:
                combined.append({"type": "text", "text": "\n\n".join(str_results)})
            cp.set_command_reply(combined, contains_error=contains_error, parts=parts + str_results)
        elif str_results:
            cp.set_command_reply("\n\n".join(str_results), contains_error=contains_error, parts=str_results)
        else:
            trace(f"{len(results)} background result(s), all empty — nothing to publish.")

    # Runs on: the thread that consumed the reply (see CommandProcessor.clear_command_reply).
    def forget_batch_results(self):
        with self.bg_lock:
            if self._bg_outstanding:
                trace(f"Reply consumed with {self._bg_outstanding} background command(s) still "
                      "running — their batch keeps the results published so far.")
                return
            self._bg_results = {}
            self.bg_results_contain_error = False

    def list_commands(self) -> list[str]:
        # Name check first: getattr on every attribute would evaluate the properties too, and
        # `web_access` builds the WebAccess singleton (and its Chrome loop thread) on first use.
        core = [func.replace("cmd_", "", 1) for func in dir(self) if
                func.startswith("cmd_") and callable(getattr(self, func))]
        return sorted(core + list(self._owners))

    def is_sensitive(self, command_name: str) -> bool:
        """Whether the command goes through the approval gate: always for a sensitive one,
        for a browser action while the config key says so."""
        return (command_name in self._owner(command_name).SENSITIVE_COMMANDS
                or command_name in self._gated_browser_actions())

    @classmethod
    def _gated_browser_actions(cls) -> frozenset[str]:
        """Read per call, so a change of the key switches the gate without a restart."""
        return cls.BROWSER_ACTIONS if ConfigManager.get_instance().get(cls.BROWSER_APPROVAL_KEY, False) else frozenset()

    @classmethod
    def approval_commands(cls) -> frozenset[str]:
        """Every command that goes through the approval gate as the config stands, core and
        discovered sets, for a caller without an instance (the toolkit texts say it of theirs)."""
        return cls._gated_browser_actions().union(
            *(owner.SENSITIVE_COMMANDS for owner in (cls, *CommandSet.discover())))

    def approval_note(self, command_name: str) -> str:
        return self._owner(command_name).APPROVAL_NOTES.get(command_name, "")

    def refusal(self, command_name: str, params) -> str:
        """Why a command that needs approval cannot run whatever the owner answers — its owner's
        `refuse_<name>(*params)` — so the card is never shown for it. '' when it can, and for
        a command without the hook."""
        f = getattr(self._owner(command_name), "refuse_" + command_name, None)
        if f is None:
            return ""
        try:
            return f(*(params if isinstance(params, list) else [params])) or ""
        except Exception as e:
            error(f"refuse_{command_name} raised: {e}")
            return ""

    def approval_card(self, command_name: str, params) -> Optional[ApprovalCard]:
        """What the command is about to do as the rows of a card — its owner's
        `card_<name>(*params)` — for a chat that lays an approval out. None for a command
        without the hook and for arguments the hook makes nothing of: the approval then shows
        the arguments as written."""
        f = getattr(self._owner(command_name), "card_" + command_name, None)
        if f is None:
            return None
        try:
            card = f(*(params if isinstance(params, list) else [params]))
        except Exception as e:
            error(f"card_{command_name} raised: {e}")
            return None
        if card is None:
            trace(f"Approval card: card_{command_name} made nothing of the arguments, they are shown as written")
        return card

    def message_card(self, label: str, args: tuple, addressee: Callable[[str], str]) -> Optional[ApprovalCard]:
        """The approval card of a command whose arguments are a recipient and a message: who
        it goes to as *addressee* words the recipient — the number beside the name, never a
        bare name — and the text as it will go, the AI footer included. None for arguments
        that are not the two."""
        recipient = args[0].strip() if args else ""
        body = normalize_llm_escapes(", ".join(args[1:]).strip())
        if not recipient or not body:
            return None
        return ApprovalCard(source="message", label=label, fields=(("To", addressee(recipient)),),
                            body=self.with_ai_footer(body), approve="Send", deny="Don't send")

    @staticmethod
    def shelf_rows(files) -> tuple:
        """Files of the shelf as an approval card's file rows: each as a person reads it, and
        where it came from."""
        return tuple((file.described(), file.origin or "") for file in files)

    @staticmethod
    def approval_details(params, plain=str) -> str:
        """The arguments of a command as its approval card shows them, *plain* applied to the
        written ones. An argument that is nothing but ids of files that are kept is shown as
        the files themselves, each on a line of its own with where it came from — the id says
        nothing to the owner, and a file an outsider sent may be about to leave again. Without
        such an argument the card shows the arguments joined, as it always did."""
        if not isinstance(params, list):
            return plain(str(params))
        shelf = FileShelf.shared()
        written, files = [], []
        for param in params:
            found = shelf.resolve(param)[0] if shelf.is_refs(param) else []
            if found:
                files += found
            else:
                written.append(param)
        if not files:
            return plain(", ".join(params))
        lines = [f"{file.described()}, from {file.origin}" if file.origin else file.described() for file in files]
        trace(f"Approval card: {len(files)} file id(s) shown as the files they name")
        return (plain(", ".join(part for part in written if part.strip()))
                + f"\n\n{'Files' if len(files) > 1 else 'File'}:\n" + "\n".join(lines))

    def is_pure(self, command_name: str) -> bool:
        return command_name in self._owner(command_name).PURE_COMMANDS

    @staticmethod
    def is_stop_and_wait(command_name: str) -> bool:
        """Whether the command's result comes in a follow-up round (the toolkits' Stop-and-wait
        sections and the three loads): what the processor's after-the-fetch guard holds a
        reply at. An undeclared name is not one."""
        return command_name in Toolkits.stop_and_wait_commands()

    def is_self_evident(self, command_name: str) -> bool:
        return command_name in self._owner(command_name).SELF_EVIDENT_COMMANDS

    def is_multi_param(self, command_name: str) -> bool:
        return command_name in self._owner(command_name).MULTI_PARAM_COMMANDS

    # --- toolkits: the command references the LLM loads on demand (plans/TOOLKITS_PLAN.md) ---

    @staticmethod
    def _prompt_manager():
        """The live PromptManager, reached the way the bug-fix commands reach the history;
        None in a process without one (tests)."""
        aam = AutonomousActionManager.current()
        return aam.prompt_manager if aam is not None else None

    def cmd_load_toolkit(self, *names: str):
        self.background_command(self._run_load_toolkit, list(names))

    def _run_load_toolkit(self, *names: str) -> str:
        """The references of the named toolkits, each already in the LLM's history window
        answered with a pointer to it instead of the text again. Splatted like every
        list-parameter background command (`function(*params)`)."""
        names = [n for n in names if n and n.strip()]
        monitor = self._integration_monitor()
        if not names:
            return "load_toolkit failed: expected a toolkit name. Available: " + ", ".join(Toolkits.names(monitor))
        prompt_manager = self._prompt_manager()
        in_window = (prompt_manager.message_history.loaded_toolkits(self._current_profile.window)
                     if prompt_manager else {})
        # The autonomous check's rounds live in its own messages, never in the history: what
        # it is sent must not become the baseline the history's readers are diffed against.
        record = self._current_profile is not AUTONOMOUS
        parts, loaded, pointed, unknown, off = [], [], [], [], []
        for name in names:
            toolkit = Toolkits.by_name(name)
            if toolkit is None:
                unknown.append(name.strip())
                parts.append(f"No toolkit named '{name.strip()}'. Available: {', '.join(Toolkits.names(monitor))}")
            elif not toolkit.offered_by(monitor):
                off.append(toolkit.name)
                parts.append(self._toolkit_off(toolkit, monitor))
            elif toolkit.name in in_window:
                # The reference is static, the carried data is not: a pointer back to the
                # reference, the data again as it is now.
                pointed.append(toolkit.name)
                at = time.strftime("%H:%M", time.localtime(in_window[toolkit.name]))
                parts.append(f"The {toolkit.name} toolkit was loaded at {at}: its reference is above in this "
                             f"conversation, use it from there." + self._carried_data(toolkit, prompt_manager, record))
            else:
                loaded.append(toolkit.name)
                parts.append(ToolkitPreloader.render_load(toolkit, prompt_manager, record=record))
        result = "\n\n".join(parts)
        info(f"load_toolkit: loaded {loaded or 'nothing'}, pointed back to {pointed or 'nothing'}, "
             f"unknown {unknown or 'none'}, integration off {off or 'none'} ({len(result)} chars, channel "
             f"{self._current_profile.name}{'' if record else ', baseline untouched'})")
        return result

    @staticmethod
    def _toolkit_off(toolkit, monitor) -> str:
        """The answer to a toolkit, or a command of one, whose integration is off: which
        integration it is and how the setup toolkit turns it on — or, for a toolkit a config
        key gates, which key."""
        if toolkit.requires is not None and not Toolkits.config.get(toolkit.requires, False):
            return (f"The {toolkit.name} toolkit needs `{toolkit.requires}: true` in config.yaml"
                    + (f" — {toolkit.requires_note}." if toolkit.requires_note else "."))
        behind = toolkit.behind(monitor)
        if len(behind) == 1:
            return (f"The {toolkit.name} toolkit belongs to the {behind[0].name} integration, which is off — "
                    f"enable_integration(\"{behind[0].name}\") in the setup toolkit turns it on.")
        names = ", ".join(i.name for i in behind)
        return (f"The {toolkit.name} toolkit needs one of these integrations, and every one is off: {names}. "
                f"enable_integration(name) in the setup toolkit turns one on.")

    def refused(self, command: str) -> str | None:
        """Why *command* cannot run now: it belongs to a toolkit whose integration is off
        (Toolkit.offered_by). None when it may run."""
        toolkit = Toolkits.owner_of(command)
        if toolkit is None:
            return None
        monitor = self._integration_monitor()
        if toolkit.offered_by(monitor):
            return None
        info(f"Command {command} refused: the {toolkit.name} toolkit's integration or config key is off")
        return f"{command} failed: " + self._toolkit_off(toolkit, monitor)

    @staticmethod
    def _carried_data(toolkit, prompt_manager, record: bool = True) -> str:
        """The toolkit's carried sections (the home data) to send after its reference, current
        as of now (PromptManager.carried_data); empty for a toolkit that carries none, or
        without a PromptManager to take them from."""
        if not toolkit.sections or prompt_manager is None:
            return ""
        data = prompt_manager.carried_data(toolkit, record=record)
        return "\n\n" + data if data else ""

    @staticmethod
    def _short_url(u: str, max_len: int = 50) -> str:
        u = (u or "").strip()
        if len(u) <= max_len:
            return u
        try:
            parsed = urllib.parse.urlparse(u)
            host = parsed.netloc or u
            path = parsed.path or ""
            head = host + path
            if len(head) <= max_len:
                return head
            return head[:max_len]
        except Exception:
            return u[:max_len]

    # Returns a human-readable progress string for the given command, or None
    # if no describe_X method exists or the description is intentionally empty.
    # Accepts either a list[str] (canonical) or a str (legacy callers); the
    # describe_* methods themselves all take a single joined string for simplicity.
    def describe(self, command: str, params) -> Optional[str]:
        command = command.strip()
        f = getattr(self._owner(command), "describe_" + command, None)
        if f is None:
            return None
        joined = ", ".join(params) if isinstance(params, list) else (params or "")
        try:
            # A hook taking a second parameter gets the parsed arguments too — the joined text
            # cannot tell a comma inside one argument ("Alice, Bob", a group) from the separator.
            if len(inspect.signature(f).parameters) >= 2:
                text = f(joined, params if isinstance(params, list) else None)
            else:
                text = f(joined)
            return text if text else None
        except Exception as e:
            error(f"describe_{command} raised: {e}")
            return None

    def echo_text(self, command: str, params) -> Optional[str]:
        """What a chat shows for a command call: its description, the call itself for a
        command without a describe_ method, None for one whose description is empty. A vault
        value is shown masked: the reply the call is read from has the real one restored."""
        text = self.describe(command, params)
        if text is None and not hasattr(self._owner(command.strip()), "describe_" + command.strip()):
            params_display = ", ".join(params) if isinstance(params, list) else str(params)
            text = f"{command}({params_display})"
        return mask_for_display(text) if text else text

    def echo_body(self, command: str, params) -> Optional[str]:
        """What a command call says to somebody — the text of a `post_message` — for a chat
        that shows it under the echo; None for a command without a quote_ method or with
        nothing to quote."""
        command = command.strip()
        f = getattr(self._owner(command), "quote_" + command, None)
        if f is None:
            return None
        try:
            return f(params if isinstance(params, list) else [params or ""]) or None
        except Exception as e:
            error(f"quote_{command} raised: {e}")
            return None

    def quote_post_message(self, params: list) -> str:
        if len(params) == 1:
            params = params[0].split(",", 1)
        return ", ".join(part.strip() for part in params[1:] if part.strip())

    @staticmethod
    def _first_argument(p: str) -> str:
        return p.split(",", 1)[0].strip().strip("\"'`")

    def describe_home_automation_logs(self, p):   return "Reading home automation logs"
    def describe_server_logs(self, p):            return "Reading server logs"
    def describe_open_url(self, p, params=None):
        url, page = self._url_and_page(tuple(params) if params else (p,))
        return f"Reading {self._short_url(url)}" + (f", page {page}" if page > 1 else "")
    def describe_google(self, p):                 return f"Searching for {p.strip()}"
    def describe_google_news(self, p, params=None):
        query, _period = self._query_and_period(tuple(params) if params else (p,))
        return f"Searching the news for {query}"
    def describe_browse_open(self, p):            return f"Browsing {self._short_url(p)}"
    def describe_browse_eval(self, p):            return "Inspecting the page"
    def describe_browse_snapshot(self, p):        return "Re-reading the page"
    def describe_browse_click_at(self, p):        return f"Clicking at {p.strip()}" if p.strip() else "Clicking"
    def describe_browse_extract(self, p):         return "Extracting page text"
    def describe_browse_network(self, p):         return "Reading the page's network traffic"
    def describe_browse_wait(self, p):
        pattern, timeout = WebAccess._parse_wait_spec(p)
        timeout = max(1.0, min(timeout, WebAccess._WAIT_MAX_S))
        return f"Waiting up to {timeout:.0f}s for '{pattern}'" if pattern else "Waiting for the page"
    def describe_browse_screenshot(self, p):      return "Taking a screenshot"
    def describe_view_file(self, p):              return f"Looking at {p.strip()}" if p.strip() else "Looking at a file"
    def describe_send_file(self, p, params=None):
        files, _caption = self._files_and_caption(tuple(params) if params else (p,))
        return f"Sending {files}" if files else "Sending a file"
    def describe_browse_close(self, p):           return "Closing browser"
    def describe_latest_email(self, p):
        parts = [x.strip().strip('"').strip("'") for x in p.split(",")] if p else []
        folder = parts[0] if parts and parts[0] else ""
        unread = len(parts) > 1 and parts[1].lower() in self._UNREAD_TOKENS
        scope = "unread email" if unread else "email"
        return f"Checking {scope}" + (f" in {folder}" if folder else "")
    def describe_search_email(self, p):           return f"Searching email for {p.strip()}"
    def _friendly_email_subject(self, email_id):
        """Cached subject for an email id, trimmed and truncated for a progress
        notification, or None when no usable subject is known (cache miss,
        "(no subject)" placeholder, or lookup error). Never raises and never
        leaks the raw internal id, so callers can safely fall back to a generic
        message."""
        if not email_id:
            return None
        try:
            subject = self._email_provider.subject_for(email_id)
        except Exception as e:
            trace(f"_friendly_email_subject: subject lookup failed for '{email_id}': {e}")
            return None
        if subject and subject.strip() and subject.strip() != "(no subject)":
            s = subject.strip()
            if len(s) > 50:
                s = s[:50].rstrip() + "…"
            return s
        return None
    def describe_read_email(self, p):
        s = self._friendly_email_subject(p)
        return f"Reading email '{s}'" if s else "Reading email…"
    def describe_move_email(self, p):
        if not p:
            return "Moving email to folder"
        head, sep, tail = p.rpartition(",")
        folder = (tail if sep else p).strip()
        email_id = head.strip() if sep else ""
        s = self._friendly_email_subject(email_id)
        if s:
            return f"Moving email '{s}' to {folder}"
        return f"Moving email to {folder}"
    def describe_mark_email(self, p, params=None):
        ids, states = self._ids_and_state(tuple(params) if params else (p,))
        state = f" {states[0]}" if len(set(states)) == 1 else ""
        subject = self._friendly_email_subject(ids[0]) if len(ids) == 1 else None
        if subject:
            return f"Marking email '{subject}'{state}"
        return f"Marking {len(ids)} emails{state}" if len(ids) > 1 else f"Marking email{state}"
    def describe_list_folders(self, p):           return "Listing email folders"
    def describe_load_calendar(self, p):          return f"Looking at the calendar: {self._first_argument(p)}" if p.strip() else "Looking at a calendar"
    def describe_create_event(self, p):
        title = p.split(",", 1)[0].strip()
        return f"Creating calendar event '{title}'" if title else "Creating calendar event"
    def describe_delete_event(self, p):
        title = self._first_argument(p)
        return f"Deleting calendar event '{title}'" if title else "Deleting a calendar event"
    def describe_move_event(self, p):
        title = self._first_argument(p)
        return f"Moving calendar event '{title}'" if title else "Moving a calendar event"
    def describe_schedule_wakeup(self, p):     return f"Scheduling wakeup in {p.strip()} min"
    def describe_caffeinate(self, p):             return "Staying awake"
    def describe_send_email(self, p):
        recipient = p.split(",", 1)[0].strip() if p else ""
        return f"Sending email to {recipient}" if recipient else "Sending email"
    def describe_chatgpt_login(self, p):          return "Signing in to ChatGPT"
    def describe_spotify_login(self, p):          return "Signing the Spotify account in"
    def describe_spotify_login_code(self, p):     return "Finishing the Spotify sign-in"
    def describe_search_music(self, p):           return f"Searching music for {p.strip()}"
    def describe_play(self, p):                   return f"Playing in {p.strip()}" if p.strip() else "Playing"
    def describe_pause(self, p):                  return f"Pausing in {p.strip()}" if p.strip() else "Pausing"
    def describe_next(self, p):                   return f"Skipping to next track in {p.strip()}" if p.strip() else "Skipping to next track"
    def describe_volume_up(self, p):              return f"Turning up the volume in {p.strip()}" if p.strip() else "Turning up the volume"
    def describe_volume_down(self, p):            return f"Turning down the volume in {p.strip()}" if p.strip() else "Turning down the volume"

    def describe_play_music(self, p):
        room = p.split(",", 1)[0].strip()
        return f"Playing music in {room}" if room else "Playing music"

    def describe_fetch_camera_images(self, p):    return "Fetching camera images"
    def describe_car_max_defrost(self, p):        return f"Turning on max defrost in {self._car_label(p)}"
    def describe_car_climate_on(self, p):         return f"Turning on the climate in {self._car_label(p)}"
    def describe_car_climate_off(self, p):        return f"Turning off the climate in {self._car_label(p)}"
    def describe_car_open_trunk(self, p):         return f"Opening the trunk of {self._car_label(p)}"

    def describe_car_navigate(self, p):
        _vehicle, destination = self._navigation_args(tuple(p.split(",")) if p else ())
        return f"Sending the car's navigation to {destination}" if destination else "Sending the car a navigation destination"
    def describe_self_analysis(self, p):          return "Running self-analysis"
    def describe_cost_analysis(self, p):          return "Analysing the LLM costs"
    def describe_self_improvement(self, p):       return "Running self-improvement"
    def describe_improve_integration(self, p):    return f"Working on the {self._first_argument(p)} integration"
    def describe_improve_local_integration(self, p):
        name = self._first_argument(p)
        return "Working on the local integrations" if name.lower() in self.LOCAL_WHOLE_NAMES \
            else f"Working on the local {name} integration"
    def describe_report_issue(self, p):           return "Reporting an issue to the developers"
    def describe_restart_server(self, p):         return "Restarting server"
    def describe_backup(self, p):                 return "Making a backup"
    def describe_list_backups(self, p):           return "Listing the backups"
    # Also the approval card's title, the one line the owner reads before saying yes.
    def describe_restore_backup(self, p):
        return f"Restoring the backup {self._first_argument(p) or '?'}: replaces config, memory and history, then restarts"
    def describe_leave_own_branch(self, p):       return "Leaving your branch and restarting server"
    def describe_try_pull_request(self, p):       return f"Trying PR #{p.strip().lstrip('#').strip() or '?'}"
    def describe_pr_feedback(self, p):            return f"Posting feedback on PR #{self._first_argument(p).lstrip('#') or '?'}"
    def describe_execute(self, p):                return f"Running action {p.strip()}"
    def describe_vault_add(self, p):
        # Never the value: the notification is exactly where a secret must not be echoed.
        parts = [x.strip() for x in p.split(",")]
        if len(parts) >= 2 and parts[1]:
            return f"Adding {parts[1]} to the vault ({parts[0]})"
        return "Adding a secret to the vault"
    def describe_vault_request(self, p):      return None  # the masked prompt itself says what is asked for
    def describe_list_integrations(self, p):  return "Listing integrations"
    def describe_config_help(self, p):        return f"Reading the settings for {p.strip()}" if p.strip() else "Listing the settings sections"
    def describe_show_full_disk_access_setting(self, p): return "Opening the Full Disk Access setting"
    def describe_config_request(self, p):     return f"Asking for setting {p.strip()}" if p.strip() else "Asking for a setting"
    def describe_config_set(self, p):
        key = p.split(",", 1)[0].strip().strip('"\'')
        return f"Setting {key}" if key else "Setting a value"
    def describe_config_delete(self, p):      return f"Deleting setting {p.strip()}" if p.strip() else "Deleting a setting"
    def describe_restart_integration(self, p): return f"Restarting {p.strip()}" if p.strip() else "Restarting an integration"
    def describe_enable_integration(self, p):  return f"Enabling {p.strip()}" if p.strip() else "Enabling an integration"
    def describe_disable_integration(self, p): return f"Disabling {p.strip()}" if p.strip() else "Disabling an integration"
    def describe_remember(self, p):               return f"Saving to memory: {p.strip()}" if p.strip() else "Saving to memory"
    def describe_post_message(self, p):           return f"Posting to {self._first_argument(p)}" if p.strip() else "Posting a message"
    def describe_load_watch(self, p):
        names = self._loaded_names(p)
        return f"Looking at: {', '.join(names)}" if names else "Looking at a watch item"
    def describe_save_watch(self, p):             return f"Watching: {self._first_argument(p)}" if p.strip() else "Saving a watch item"
    def describe_name_voice(self, p):             return f"Naming voice {self._first_argument(p)}" if p.strip() else "Naming a voice"
    def describe_checked_watch(self, p):          return f"Checked: {self._first_argument(p)}" if p.strip() else "Marking a watch item checked"
    def describe_delete_watch(self, p):           return f"No longer watching: {self._first_argument(p)}" if p.strip() else "Deleting a watch item"
    def describe_load_procedure(self, p):         return self._describe_loading(p, "procedure")
    def describe_save_procedure(self, p):         return f"Saving the {self._first_argument(p)} procedure" if p.strip() else "Saving a procedure"
    def describe_delete_procedure(self, p):       return f"Deleting the {self._first_argument(p)} procedure" if p.strip() else "Deleting a procedure"
    def describe_load_memo(self, p):              return self._describe_loading(p, "memo")
    def describe_save_memo(self, p):              return f"Saving the {self._first_argument(p)} memo" if p.strip() else "Saving a memo"
    def describe_delete_memo(self, p):            return f"Deleting the {self._first_argument(p)} memo" if p.strip() else "Deleting a memo"
    def describe_false_positive(self, p):         return None  # noisy / dev-only — suppress
    def describe_load_toolkit(self, p):           return self._describe_loading(p, "toolkit")

    @staticmethod
    def _loaded_names(p: str) -> list[str]:
        return [n.strip().strip("\"'`") for n in p.split(",") if n.strip().strip("\"'`")]

    @staticmethod
    def _describe_loading(p: str, noun: str) -> str:
        """"Loading the a, b and c <noun>s" — every name a load command was given, not only the first."""
        names = Commands._loaded_names(p)
        if not names:
            return f"Loading a {noun}"
        if len(names) == 1:
            return f"Loading the {names[0]} {noun}"
        return f"Loading the {', '.join(names[:-1])} and {names[-1]} {noun}s"

    def describe_turn_on(self, p):                return f"Turning on {p.strip()}"
    def describe_turn_off(self, p):               return f"Turning off {p.strip()}"
    def describe_stop(self, p):                   return f"Stopping {p.strip()}"

    def describe_dim(self, p):
        parts = [x.strip() for x in p.split(",")]
        if len(parts) >= 2:
            return f"Dimming {parts[0]} to {parts[1]}%"
        return f"Dimming {p.strip()}"

    def describe_browse_act(self, p, params=None):
        if params and len(params) > 1:
            p = BrowseFillMask.join_arguments(params)
            if p is None:
                return "Acting on the page"
        spec = (p or '').strip()
        ops = WebAccess._split_act_batch(spec)
        if len(ops) > 1:
            return ' · '.join(self._describe_one_act(op) for op in ops)
        return self._describe_one_act(spec)

    def _describe_one_act(self, spec):
        idx_str, _, value = spec.partition('=') if '=' in spec else (spec, '', None)
        idx_str = idx_str.strip()
        try:
            idx = int(idx_str)
        except ValueError:
            # The field is unknown, so what was typed for it may be a secret: the index alone.
            return f"Acting on {idx_str}"
        label = self.web_access.get_snapshot_label(idx)
        target = label if label else f"element {idx}"
        if value is not None:
            value = value.strip()
            enter = value.endswith('\\n')
            typed = value[:-2].rstrip() if enter else value
            # The vault masks only what it holds: a password typed from the chat, a card's code.
            shown = BrowseFillMask.MASK if self.web_access.fill_is_secret(idx) else f"'{typed}'"
            return f"Filling {target} with {shown}" + (" and pressing Enter" if enter else "")
        return f"Clicking on {target}"

    def describe_browse_key(self, p):
        spec = (p or '').strip()
        if ',' in spec:
            idx_str, _, key = spec.partition(',')
            key = key.strip()
            try:
                idx = int(idx_str.strip())
            except ValueError:
                return f"Pressing {spec}"
            label = self.web_access.get_snapshot_label(idx)
            target = label if label else f"element {idx}"
            return f"Pressing {key} on {target}"
        return f"Pressing {spec}"

    def describe_browse_inspect(self, p):
        spec = (p or '').strip()
        idx_str, _, attr = spec.partition(',') if ',' in spec else (spec, '', '')
        idx_str = idx_str.strip()
        attr = attr.strip()
        try:
            idx = int(idx_str)
        except ValueError:
            return f"Inspecting {spec}"
        label = self.web_access.get_snapshot_label(idx)
        target = label if label else f"element {idx}"
        if attr:
            return f"Reading '{attr}' of {target}"
        return f"Inspecting {target}"

    def describe_search_history(self, p):
        q = p.split(",", 1)[0].strip()
        return f"Searching history for {q}" if q else "Searching history"

    def describe_show_history(self, p):
        parts = [x.strip() for x in p.split(",", 1)]
        if len(parts) == 2:
            return f"Reading history from {parts[0]} to {parts[1]}"
        return "Reading history"

    # Runs on: command worker thread (called from CommandProcessor._command_worker).
    # Returns "" when the command ran and the reason when it did not — the contract of
    # every cmd_ method (see CommandSet): a synchronous command has no result to hand back,
    # one with data to return runs it through background_command.
    def run(self, command: str, params: list[str]) -> str:
        command = command.strip()

        if command == "dim" and len(params) >= 2 and params[1].strip() == "0":
            trace("Changing dim command to turn_off since dim value is zero and we want clean data in stats.")
            command = "turn_off"
            params = [params[0]]

        params_display = ", ".join(params)
        note("Running command: " + command + "(" + params_display + ")")
        f = getattr(self._owner(command), "cmd_" + command, None)
        if f is None:
            error(f"Unknown command: {command}")
            return f"Unknown command: {command}"
        if command in self.MAC_ONLY_COMMANDS and not Platform.is_mac():
            info(f"Command {command} refused: it needs macOS and this server runs on {Platform.current()}")
            return f"{command} failed: {Platform.mac_only(command)}"
        if refusal := self.refused(command):
            return refusal

        try:
            if self.is_multi_param(command):
                result = f(*params)
            else:
                result = f(params[0] if params else "")
            return result if isinstance(result, str) else ""
        except Exception as e:
            error(f"Exception running command {command}({params_display}): {e}")
            # An exception without a message (a bare TimeoutError()) would read as success.
            return str(e) or f"{command} failed: {type(e).__name__}"
