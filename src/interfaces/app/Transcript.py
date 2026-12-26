"""The phone app's chat as the server keeps it: one ordered log of items, where every change
is "the item with this id is now this" under a rising sequence number, so an app that says
the last number it saw is sent exactly what it missed.

No Quart and no hub in here. An item is a dict with `id`, `kind`, `at` (when it first
appeared) and `order` (the sequence number it first appeared under — the list is drawn in
that order, since a change gives an old item a new sequence number). Whatever else it holds
is the transport's business. The working line is not an item: it is sent to whoever listens
and never logged. A listener's stream opens with `{"log": …}`, then what it missed, then
`{"live": true}`.

The log is kept in `<directory>/app_chat.json`, the photos, the videos and the commands'
results beside it. `log` names this file's lifetime: an app whose cursor was counted in
another log, or is older than the log reaches, is told to start over.

The list is cut into chats (`Chats`, `docs/plans/APP_CHATS_PLAN.md`): `chats` says which item
starts one, and a listener is sent them as a `{"chats": […]}` line after the `log` line and at
every change — outside the sequence numbers, as the working line is. A chat that is closed is
archived to a file of its own (`archive_chats`), and only then may the log let go of its items:
it is trimmed a whole archived chat at a time, so the cap (`CAP_ITEMS`, `MAX_AGE_SECONDS`) is
what it aims at and the chat in progress is always whole. The files the items name stay.

A list is searched through `search`: the chats still in the log are read here, by what the
transport says an item's words are (`said`), the archived ones by their index (`Chats.search`).

Each user of the app has a log of their own (`docs/plans/APP_USERS_PLAN.md`): the first
owner's is the file above, another user's `<directory>/app_chat_users/<id>.json`
(`for_user`). The media folder is one for all of them — its file names cannot be guessed,
and a log only ever deletes the files its own items name."""
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from common.logging import error, info, trace
from interfaces.app import Chats as chats_module
from interfaces.app.Chats import Chats
from interfaces.app.ChatSearch import Query

CAP_ITEMS = 500
MAX_AGE_SECONDS = 7 * 24 * 3600
MAX_TOMBSTONES = 200
SAVE_DELAY_SECONDS = 2.0
FILE_NAME = "app_chat.json"
MEDIA_FOLDER = "app_chat_media"
USERS_FOLDER = "app_chat_users"
MEDIA_ROUTE = "/app/media/"
SERVED_AS_THEMSELVES = ("image/", "video/", "audio/", "text/plain", "application/pdf")
_MEDIA_ID = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]{2,5}$")


def new_id() -> str:
    return uuid.uuid4().hex


class Subscription:
    """What one listener has not been sent yet. A newer line about the same item replaces
    the older one, so a listener that reads slower than a reply streams gets the newest
    state and nothing in between."""

    def __init__(self, wake: Callable[[], None]):
        self._wake = wake
        self._pending: dict = {}
        self._lock = threading.Lock()
        self.ended = False      # the server is stopping: the stream of this listener ends

    def end(self) -> None:
        self.ended = True
        self._wake()

    def push(self, key, line: dict) -> None:
        with self._lock:
            self._pending.pop(key, None)
            self._pending[key] = line
        self._wake()

    def drain(self) -> list[dict]:
        with self._lock:
            lines = list(self._pending.values())
            self._pending.clear()
        return lines


class Transcript:
    """The item log of the app chat: upsert, remove, replay from a cursor, listeners, the
    chats it is cut into, a cap and a file."""

    def __init__(self, directory: Path, autosave: bool = True, clock: Callable[[], float] = time.time,
                 file: Optional[Path] = None, said: Callable[[dict], str] = lambda item: ""):
        self._directory = Path(directory)
        self._said = said       # the words of an item, for a search: the items' fields are the transport's
        self._path = Path(file) if file is not None else self._directory / FILE_NAME
        self._media = self._directory / MEDIA_FOLDER
        self._name = "App transcript" if file is None else f"App transcript [{self._path.stem[:8]}]"
        self._autosave = autosave
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[str, dict] = {}     # id → {"seq", "item"}, in the order the items appeared
        self._removed: dict[str, int] = {}      # id → the sequence number it was removed under
        self._seq = 0
        self._floor = 0     # a cursor below this has missed something the log no longer holds
        self._working: Optional[dict] = None
        self._subscriptions: list[Subscription] = []
        self._save_timer: Optional[threading.Timer] = None
        self._closed = False        # the file says nothing follows, and nothing has since
        self._ended = False
        self._wiped = False         # `//wipe` took the files: nothing is written for the rest of this run
        self._dropped = False       # the user this log was of has left: nothing is written any more
        self.chats = Chats(self._directory / chats_module.FOLDER / (chats_module.OWNER_FOLDER if file is None
                                                                    else self._path.stem),
                           clock, self._lock, self._name.replace("transcript", "chats"), said)
        self.chats.changed = self._chats_changed
        # What a new item means for the chats; the transport's, which knows a message from a reply.
        self.on_new: Callable[[dict], None] = lambda item: self.chats.added(item["order"], item["at"])
        self.log = new_id()
        self._load()
        # The orders never start over, whatever became of the log's file: a chat's start is one.
        self._seq = max(self._seq, self.chats.top)
        self.chats.reconcile([entry["item"]["order"] for entry in self._entries.values()])

    def for_user(self, user_id: str) -> "Transcript":
        """The log of another user of the same chat, kept beside this one and sharing its media."""
        return Transcript(self._directory, self._autosave, self._clock,
                          file=self._directory / USERS_FOLDER / f"{user_id}.json", said=self._said)

    # --- items --------------------------------------------------------------------------------

    def upsert(self, item_id: str, kind: str, **fields) -> str:
        """The item is now *fields*. A new id is appended to the list."""
        with self._lock:
            self._seq += 1
            known = self._entries.get(item_id)
            if known is None:
                item = {"id": item_id, "kind": kind, "at": self._clock(), "order": self._seq, **fields}
            else:
                old = known["item"]
                item = {"id": item_id, "kind": kind, "at": old["at"], "order": old["order"], **fields}
            self._entries[item_id] = {"seq": self._seq, "item": item}
            self._removed.pop(item_id, None)
            line = {"seq": self._seq, "item": item}
            if known is None:
                self.on_new(item)
                self._trim()
            self._publish(("item", item_id), line)
            self._said_in(item, known["item"] if known else None)
            self._changed()
        return item_id

    def amend(self, item_id: str, **fields) -> Optional[dict]:
        """The item as it is, with *fields* changed; the item as it was, or None for one the
        log does not hold — then nothing is written."""
        with self._lock:
            before = self.item(item_id)
            if before is None:
                trace(f"{self._name}: nothing to amend under {item_id}")
                return None
            kept = {k: v for k, v in before.items() if k not in ("id", "kind", "at", "order")}
            self.upsert(item_id, before["kind"], **{**kept, **fields})
            return before

    def remove(self, item_id: str) -> None:
        with self._lock:
            gone = self._entries.pop(item_id, None)
            if gone is None:
                trace(f"{self._name}: nothing to remove under {item_id}")
                return
            self._seq += 1
            self._removed[item_id] = self._seq
            while len(self._removed) > MAX_TOMBSTONES:
                oldest = next(iter(self._removed))
                self._floor = max(self._floor, self._removed.pop(oldest))
            self._publish(("item", item_id), {"seq": self._seq, "remove": item_id})
            self._said_in(gone["item"])
            self._changed()

    def item(self, item_id: str) -> Optional[dict]:
        with self._lock:
            entry = self._entries.get(item_id)
            return dict(entry["item"]) if entry else None

    def items(self) -> list[dict]:
        with self._lock:
            return [dict(entry["item"]) for entry in self._entries.values()]

    def between(self, start: int, end: Optional[int] = None) -> list[dict]:
        """The items whose order is at least *start* and under *end* (None: to the last), in order."""
        with self._lock:
            return [dict(entry["item"]) for entry in self._entries.values()
                    if entry["item"]["order"] >= start and (end is None or entry["item"]["order"] < end)]

    def _trim(self) -> None:
        """Drops the oldest chats while the log is over its cap or they are older than it
        keeps — whole, and only archived ones: nothing goes that no archive holds."""
        horizon = self._clock() - MAX_AGE_SECONDS
        dropped = 0
        while self._entries:
            over = len(self._entries) > CAP_ITEMS
            oldest = next(iter(self._entries.values()))["item"]
            if not over and oldest["at"] >= horizon:
                break
            span = self.chats.archived_span(oldest["order"])
            if span is None or (not over and span[1] >= horizon):
                break
            for item_id in [i for i, entry in self._entries.items() if entry["item"]["order"] < span[0]]:
                self._floor = max(self._floor, self._entries.pop(item_id)["seq"])
                dropped += 1
        if dropped:
            info(f"{self._name}: {dropped} item(s) of archived chats dropped, {len(self._entries)} kept")
            self._publish(("chats",), self._chats_line())

    # --- the chats ----------------------------------------------------------------------------

    def archive_chats(self, finished: Callable[[dict], bool]) -> int:
        """Archives every chat that is due (`Chats.due`) and whose items are all *finished*,
        oldest first, and trims the log of what it may now let go. Returns how many."""
        with self._lock:
            archived = 0
            for chat_id, start, end in self.chats.due():
                items = self.between(start, end)
                unfinished = sum(not finished(item) for item in items)
                if unfinished:
                    trace(f"{self._name}: chat {chat_id[:8]} is due and has {unfinished} unfinished item(s), it waits")
                    break
                if not self.chats.archive(chat_id, items):
                    break
                archived += 1
            if archived:
                self._trim()
            return archived

    def chat(self, chat_id: str) -> Optional[dict]:
        """A chat and its items, in order: from the archive when it is archived, from the log
        before. None for an id that is no chat's."""
        with self._lock:
            found = self.chats.find(chat_id)
            if found is None:
                return None
            chat, start, end, archived = found
            items = self.chats.archived_items(chat_id) if archived else None
            return {"chat": chat, "items": items if items is not None else self.between(start, end)}

    def search(self, text: str, before: Optional[int] = None, limit: int = 0) -> tuple[list[dict], bool]:
        """What *text* finds in this list — its chats' items and titles —, newest first, and
        whether there are older hits than these (`Chats.search`). Nothing for a question too
        short to ask."""
        query = Query(text)
        if not query:
            trace(f"{self._name}: a search too short to ask")
            return [], False
        with self._lock:
            start = self.chats.live_from()
            live = []
            for item in (self.between(start) if start is not None else []):
                said = self._said(item)
                if said and query.finds(said):
                    live.append((item, said))
            return self.chats.search(query, live, before, limit or chats_module.SEARCH_PAGE)

    def _spoken(self, start: int, end: Optional[int]) -> tuple[str, str]:
        """Who said the last words of the chat that runs from *start* up to *end*, and how
        they begin (`Chats.spoken`). Caller holds _lock."""
        def newest_first():
            for entry in reversed(self._entries.values()):
                order = entry["item"]["order"]
                if order < start:
                    return
                if end is None or order < end:
                    yield entry["item"]
        return self.chats.spoken(newest_first())

    def _said_in(self, *versions: Optional[dict]) -> None:
        """An item changed or went, *versions* being what it is and was: when either says
        something, its chat's row may read differently now, and the apps are told if it does.
        Caller holds _lock."""
        said = [item for item in versions if item is not None and self._said(item).strip()]
        span = self.chats.span(said[0]["order"]) if said else None
        if span is None:
            return
        chat_id, start, end = span
        if self.chats.say({chat_id: self._spoken(start, end)}):
            if len(said) == 1:      # not for every piece a reply being written grows by
                trace(f"{self._name}: what was said last in chat {chat_id[:8]} changed, the apps are told")
            self._publish(("chats",), self._chats_line(spoken=False))

    def _chats_line(self, spoken: bool = True) -> dict:
        # Caller holds _lock. *spoken*: what was said last in each chat of the log is read anew.
        oldest = next(iter(self._entries.values()))["item"]["order"] if self._entries else None
        if spoken:
            listed = self.chats.listed(oldest)
            ends = [chat["start"] for chat in listed[1:]] + [None]
            self.chats.say({chat["id"]: self._spoken(chat["start"], end) for chat, end in zip(listed, ends)})
        # `quiet` is how long a chat is without an item before an app that comes on screen is
        # given a new one (`Chats.returned`): the app shows that chat's empty pane at once.
        return {"chats": self.chats.listed(oldest), "quiet": chats_module.QUIET_SECONDS}

    def _chats_changed(self) -> None:
        with self._lock:
            self._publish(("chats",), self._chats_line())
            self._changed()

    # --- the working line -------------------------------------------------------------------

    def set_working(self, working: Optional[dict]) -> None:
        with self._lock:
            if working == self._working:
                return
            self._working = working
            self._publish(("working",), {"working": working})

    # --- listeners --------------------------------------------------------------------------

    def subscribe(self, after: int, log: str, wake: Callable[[], None]) -> tuple[list[dict], Subscription]:
        """The lines that bring a listener at cursor *after* of *log* up to date, and the
        subscription the later ones arrive in."""
        with self._lock:
            subscription = Subscription(wake)
            subscription.ended = self._ended
            self._subscriptions.append(subscription)
            lines = [{"log": self.log}, self._chats_line()] + self._replay(after, log)
            if self._working is not None:
                lines.append({"working": self._working})
            lines.append({"live": True})    # what follows happens while the listener watches
            info(f"{self._name}: a listener joined at {after} ({len(lines) - 3} line(s) to catch up, "
                 f"{len(self._subscriptions)} listening)")
            return lines, subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)
            info(f"{self._name}: a listener left ({len(self._subscriptions)} listening)")

    def end_listeners(self) -> None:
        """The server is stopping: every listener's stream ends, and one that joins from now
        on gets what it missed and ends too."""
        with self._lock:
            self._ended = True
            info(f"{self._name}: ending the stream of {len(self._subscriptions)} listener(s)")
            for subscription in self._subscriptions:
                subscription.end()

    def listeners(self) -> int:
        with self._lock:
            return len(self._subscriptions)

    def _replay(self, after: int, log: str) -> list[dict]:
        stale = bool(after) and (log != self.log or after > self._seq or after < self._floor)
        if stale:
            info(f"{self._name}: cursor {after} of log {log[:8] or '-'} cannot be continued, replaying everything")
        if stale or not after:
            lines = [{"seq": e["seq"], "item": e["item"]} for e in self._entries.values()]
            lines.sort(key=lambda line: line["seq"])
            return ([{"reset": True}] if stale else []) + lines
        lines = [{"seq": e["seq"], "item": e["item"]} for e in self._entries.values() if e["seq"] > after]
        lines += [{"seq": seq, "remove": item_id} for item_id, seq in self._removed.items() if seq > after]
        lines.sort(key=lambda line: line["seq"])
        return lines

    def _publish(self, key, line: dict) -> None:
        for subscription in self._subscriptions:
            subscription.push(key, line)

    # --- photos and videos ------------------------------------------------------------------

    def add_media(self, data: bytes, extension: str) -> str:
        """Keep *data* beside the log; returns the address an item names it by."""
        media_id = f"{new_id()}.{extension}"
        self._media.mkdir(parents=True, exist_ok=True)
        (self._media / media_id).write_bytes(data)
        trace(f"{self._name}: kept {len(data)} bytes as {media_id}")
        return MEDIA_ROUTE + media_id

    def media(self, media_id: str) -> Optional[tuple[bytes, str]]:
        """The bytes and the content type behind a media id; None for an id that is not one."""
        if not _MEDIA_ID.match(media_id):
            info(f"{self._name}: refused a media id that is not one ({len(media_id)} chars)")
            return None
        path = self._media / media_id
        if not path.is_file():
            trace(f"{self._name}: no media {media_id}")
            return None
        content_type = mimetypes.guess_type(media_id)[0] or ""
        if not content_type.startswith(SERVED_AS_THEMSELVES) or "svg" in content_type:
            # A sent file can be anything: what a browser would run is handed out as bytes to save.
            content_type = "application/octet-stream"
        return path.read_bytes(), content_type

    def _forget_media(self, item: dict) -> None:
        """The files an item names: its own, a video's still, a notice's file, the pictures of a
        user's message, a command's result and its pictures."""
        addresses = ([item.get("url"), item.get("poster"), item.get("result"), (item.get("file") or {}).get("url")]
                     + [image.get("url") for image in item.get("images") or []])
        for address in addresses:
            address = address or ""
            if address.startswith(MEDIA_ROUTE) and _MEDIA_ID.match(address[len(MEDIA_ROUTE):]):
                (self._media / address[len(MEDIA_ROUTE):]).unlink(missing_ok=True)

    # --- the file -----------------------------------------------------------------------------

    def _changed(self) -> None:
        if self._closed:
            # A change after the closing save (a reply cancelled by the stop settles late): the
            # file must not stay closed behind it, or the next run would continue this log
            # below a number a phone already holds.
            info(f"{self._name}: changed after it was closed, saving it as open again")
            self._closed = False
            self.flush()
            return
        if not self._autosave or self._save_timer is not None:
            return
        self._save_timer = threading.Timer(SAVE_DELAY_SECONDS, self.flush)
        self._save_timer.name = "appchatsave"
        self._save_timer.daemon = True
        self._save_timer.start()

    def flush(self, closed: bool = False) -> None:
        """Write the log to its file now. *closed* says nothing follows: only such a file is
        the whole log, so only it is continued under its name by the next run."""
        with self._lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
                self._save_timer = None
            if self._wiped:
                self._erase()
                return
            if self._dropped:
                trace(f"{self._name}: its user has left, nothing is saved")
                return
            if self._closed and not closed:
                trace(f"{self._name}: a save due after the closing one, nothing has changed since")
                return
            self._closed = closed
            self.chats.flush()
            state = {"log": self.log, "closed": closed, "seq": self._seq, "floor": self._floor,
                     "removed": self._removed, "entries": list(self._entries.values())}
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                scratch = self._path.with_suffix(".tmp")
                scratch.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
                os.replace(scratch, self._path)
                trace(f"{self._name}: saved {len(self._entries)} item(s) at {self._seq}")
            except OSError as e:
                error(f"{self._name}: could not save {self._path}: {e}")

    def wiped(self) -> None:
        """`//wipe`: the log stays in memory for whoever is listening, and no save puts it or
        its media back on disk — the stop's closing save removes what arrived in between."""
        with self._lock:
            self._wiped = True
            self._erase()
        info(f"{self._name}: wiped, nothing of it is kept on disk until the next start")

    def drop(self) -> None:
        """The user this log is of has left: its file, its chats and the files their items
        name are deleted — never the media folder, which every user's log shares — and its
        listeners' streams end. What is still written here (a reply that was on its way) is kept nowhere."""
        with self._lock:
            self._dropped = True
            if self._save_timer is not None:
                self._save_timer.cancel()
                self._save_timer = None
            items = len(self._entries)
            for item in [entry["item"] for entry in self._entries.values()] + self.chats.drop():
                self._forget_media(item)
            self._entries, self._removed = {}, {}
            self._path.unlink(missing_ok=True)
            self._path.with_suffix(".tmp").unlink(missing_ok=True)
            self._ended = True
            for subscription in self._subscriptions:
                subscription.end()
        info(f"{self._name}: dropped with its {items} item(s), its user has left")

    def _erase(self) -> None:
        # Caller holds _lock.
        self._path.unlink(missing_ok=True)
        self._path.with_suffix(".tmp").unlink(missing_ok=True)
        shutil.rmtree(self._media, ignore_errors=True)
        self.chats.wiped()
        trace(f"{self._name}: wiped, nothing saved")

    def _load(self) -> None:
        if not self._path.is_file():
            info(f"{self._name}: no {self._path.name} yet, starting an empty log")
            return
        try:
            state = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = {entry["item"]["id"]: entry for entry in state["entries"]}
            self._removed = {item_id: int(seq) for item_id, seq in state["removed"].items()}
            self._seq, self._floor, log = int(state["seq"]), int(state["floor"]), state["log"]
            closed = state.get("closed") is True
            with self._lock:
                self._trim()    # reads every field a later use counts on, so a file of another shape fails here
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            error(f"{self._name}: {self._path} is unreadable ({e!r}), starting an empty log")
            self._entries, self._removed, self._seq, self._floor = {}, {}, 0, 0
            return
        if closed:
            self.log = log
            self.flush()    # open again: a run that is killed must not leave a file that says closed
        else:
            # The file was saved up to SAVE_DELAY_SECONDS behind a run that never closed it, so
            # numbers above its last may be in a phone already: under a new name every cursor
            # starts over instead of skipping what reuses them.
            info(f"{self._name}: {self._path.name} was not closed by the last run, continuing as a new log")
        info(f"{self._name}: {len(self._entries)} item(s) loaded, at {self._seq}")
