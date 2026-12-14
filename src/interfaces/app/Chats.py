"""One user's chats in the app: the starts that cut their transcript into titled stretches, the
rule that begins a new one, and the files a finished one is kept in for good
(`docs/plans/APP_CHATS_PLAN.md`).

A chat is the items of the transcript from its `start` — an `order` — up to the next chat's.
Nothing in the transcript is moved or rewritten: a cut is a new start, and two chats joined
are one start taken away. A chat may start only at a block start, an item the transport says
one may begin at (`Arrival.block`: the user's message, or what Keep sends while no reply is
being written), so no cut falls between a message and its reply.

A chat begins by the clock — the first block start after its user has been quiet for
`QUIET_SECONDS`, or what Keep sends `UNANSWERED_SECONDS` into a chat its user has not written
in —, by the app's button (`new_chat`), by the app coming on screen over a chat nothing has
happened in for `QUIET_SECONDS` (`returned`) and by the idle pass, which reads the
stretch written since its last run (`stretch`) and hands back where the subjects part
(`recut`). A closed chat is archived (`due`, `archive`): its items are written once to a file
of its own and nothing of it changes again, so the transcript may drop them.

A list is searched here (`search`): the archived chats through the index their file keeps
(`ChatArchive`), the items of the chats still in the log as the transcript hands them over,
and the titles — a chat whose title answers and none of whose items does is a hit itself.

No Quart, no hub and no transcript in here, and the clock is handed in. The lock is the
transcript's own when it is given one, since each calls the other. `<directory>/index.json`
holds the chats and the block starts not yet archived, `<directory>/chats.db` the archived
chats' items (`ChatArchive`; an install from before it kept each in `<chat id>.json`, taken in
at the first start)."""
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from common.logging import error, info, trace
from interfaces.app import ChatArchive as archive_module
from interfaces.app.ChatArchive import ChatArchive
from interfaces.app.ChatSearch import Query

QUIET_SECONDS = 30 * 60         # after the user's last message, the next block start opens a chat;
                                # after a chat's last item, the app coming on screen does
UNANSWERED_SECONDS = 24 * 3600  # into a chat its user has not written in, what Keep sends opens the next
IDLE_SECONDS = 10 * 60          # after the user's last message, the idle pass reads what they wrote
SETTLE_SECONDS = 24 * 3600      # after its last item, a closed chat is archived without the pass
TITLE_CHARS = 60
SAID_CHARS = 120                # of what was said last in a chat, on its row in the app's list
USER_KIND = "user"              # the kind of an item the list's user wrote; the other kinds are the transport's
BY_USER, BY_KEEP = "user", "keep"   # who said it
PAGE = 50                       # the chats of one answer to "which came before"
MAX_PAGE = 200
SEARCH_PAGE = 30                # the hits of one answer to a search
MAX_SEARCH_PAGE = 100
KIND_CHAT = "chat"              # of a hit: the chat's title answered, none of its items did
FOLDER = "app_chats"
OWNER_FOLDER = "owner"
INDEX_NAME = "index.json"
# How a chat began: the first of a list, by the clock, by the app's button, by the idle pass,
# by the app coming on screen.
ORIGINS = (FIRST, CLOCK, BUTTON, PASS, RETURN) = ("first", "clock", "button", "pass", "return")
_CHAT_ID = re.compile(r"^[0-9a-f]{32}$")


class Arrival(NamedTuple):
    """What the transport says of an item that is new."""
    block: bool = False     # a chat may start at it
    wrote: bool = False     # it is the user's own message
    words: str = ""         # what it says, for the title of a chat that has none yet
    routine: bool = False   # the server's word about itself (a restart): a title only until something else is said


class Stretch(NamedTuple):
    """What the idle pass is handed to read: the blocks nobody has read yet."""
    version: int
    blocks: list            # {"order", "at", "user"}, in order
    starts: dict            # block order → how the chat that starts there began
    front: Optional[dict]   # the chat the first block follows or is part of, when it may still change
    context: list           # the last blocks of `front` before the first one
    end: int                # every order under this one has been read once the pass is applied


class Refused(Exception):
    """An answer of the idle pass that cannot be taken: why, in a few words."""


class Stale(Exception):
    """The chats changed while the idle pass was reading them."""


def first_line(words: str) -> str:
    """A chat's title until the pass gives it one: the first line of *words*, cut to a title's length."""
    line = next((" ".join(line.split()) for line in words.splitlines() if line.strip()), "")
    return line if len(line) <= TITLE_CHARS else line[:TITLE_CHARS - 1].rstrip() + "…"


def opening(words: str) -> str:
    """What a chat's row shows of what was said: *words* as one line, cut to `SAID_CHARS`."""
    line = " ".join(words.split())
    return line if len(line) <= SAID_CHARS else line[:SAID_CHARS - 1].rstrip() + "…"


class Chats:
    """The chats of one user's transcript, their index file and their archive."""

    def __init__(self, directory: Optional[Path], clock: Callable[[], float] = time.time, lock=None,
                 name: str = "App chats", said: Callable[[dict], str] = lambda item: ""):
        self._directory = Path(directory) if directory is not None else None    # None: kept nowhere
        self._clock = clock
        self._lock = lock if lock is not None else threading.RLock()
        self._name = name
        self._said = said       # the words of an item, which a search reads: the transport's to say
        self._archive = (ChatArchive(self._directory / archive_module.FILE_NAME, said, name.replace("chats", "chat archive"))
                         if self._directory is not None else None)
        self._chats: list[dict] = []    # oldest first, the archived ones included
        self._blocks: list[dict] = []   # the block starts of the chats not yet archived
        self._top = 0                   # the highest order seen
        self._read = 0                  # the idle pass has read every block under this order
        self._version = 0               # counts the changes of a start: what a pass read is stale after one
        self._dirty = False
        self.fresh = True               # no index was read: the transcript is from before chats, or new
        self.changed: Callable[[], None] = lambda: None     # a chat started, went, or got a title
        self.began: Callable[[str], None] = lambda origin: None
        self._load()
        if self._archive is not None:
            self._take_in_files()
            # The orders never start over, whatever became of the index: an archived item holds one for good.
            self._top = max(self._top, self._archive.top())

    @property
    def top(self) -> int:
        return self._top

    # --- an item arrives ----------------------------------------------------------------------

    def added(self, order: int, at: float, arrival: Arrival = Arrival()) -> None:
        """A new item of the transcript: it opens a chat when it is the list's first, or a
        block start after the user has been quiet for `QUIET_SECONDS`; else it joins the last.
        A chat the user has not written in takes what Keep sends for `UNANSWERED_SECONDS` and
        their answer whenever it comes: a list nobody writes in is still cut into chats that
        close, are archived and leave the log."""
        with self._lock:
            self._top = max(self._top, order)
            self._dirty = True
            current = self._chats[-1] if self._chats else None
            told = opened = False
            if current is None or current["archived"]:
                current, opened = self._open(order, at, FIRST if current is None else CLOCK), True
            elif current["last"] is None:
                # The first item of a chat the button or a return made: its start is this item's
                # from now on, and a block start whatever the item is — the pass must find the cut.
                told = current["start"] != order
                current["start"], current["at"] = order, at
                opened = True
            elif arrival.block and current["wrote"] is not None and at - current["wrote"] >= QUIET_SECONDS:
                info(f"{self._name}: quiet for {(at - current['wrote']) / 3600:.1f} h, a chat starts at {order}")
                current, opened = self._open(order, at, CLOCK), True
            elif (arrival.block and not arrival.wrote and current["wrote"] is None
                  and at - current["at"] >= UNANSWERED_SECONDS):
                info(f"{self._name}: nothing written for {(at - current['at']) / 3600:.1f} h in the chat in "
                     f"progress, a chat starts at {order}")
                current, opened = self._open(order, at, CLOCK), True
            if arrival.block or opened:
                self._blocks.append({"order": order, "at": at, "user": arrival.wrote})
            if arrival.wrote:
                current["wrote"] = at
            current["last"] = at
            stands_in = bool(current.get("routine")) and not arrival.routine
            if arrival.block and arrival.words and not current["titled"] and (not current["title"] or stands_in):
                if stands_in:
                    trace(f"{self._name}: the chat in progress was titled by a routine notice, the item at {order} titles it")
                current["title"], current["routine"] = first_line(arrival.words), arrival.routine
                told = True
            if told or opened:
                self.changed()

    def wrote(self) -> None:
        """The user put a thumb on a message: the chat in progress is not quiet."""
        with self._lock:
            if self._chats and not self._chats[-1]["archived"] and self._chats[-1]["last"] is not None:
                self._chats[-1]["wrote"] = self._clock()
                self._dirty = True

    def new_chat(self) -> dict:
        """The app's button: a chat that starts after everything there is. One that is still
        empty is handed back as it is."""
        with self._lock:
            current = self._chats[-1] if self._chats else None
            if current is not None and not current["archived"] and current["last"] is None:
                trace(f"{self._name}: the chat in progress is empty, it is the new chat")
                return self._wire(current)
            chat = self._open(self._top + 1, self._clock(), BUTTON)
            self.changed()
            return self._wire(chat)

    def returned(self) -> Optional[dict]:
        """The app came on screen: a chat in progress nothing has happened in for
        `QUIET_SECONDS` — no item, no thumb — is left behind, and an empty one starts after
        everything there is. The clock would cut there at the user's next message anyway; unlike
        the button's, this cut is the idle pass's to take back. Hands back the chat in
        progress, new or not; None for a list with none."""
        with self._lock:
            current = self._chats[-1] if self._chats else None
            if current is None or current["archived"]:
                trace(f"{self._name}: back to a list with no chat in progress")
                return None
            if current["last"] is None:
                trace(f"{self._name}: back to a chat with nothing in it yet")
                return self._wire(current)
            now = self._clock()
            still = now - max(current["last"], current["wrote"] or 0)
            if still < QUIET_SECONDS:
                trace(f"{self._name}: back {still / 3600:.1f} h after the last of the chat in progress, it goes on")
                return self._wire(current)
            info(f"{self._name}: back {still / 3600:.1f} h after the last of the chat in progress, a chat starts")
            chat = self._open(self._top + 1, now, RETURN)
            self.changed()
            return self._wire(chat)

    def replay(self, arrivals: list) -> None:
        """A transcript from before chats: cut by the clock rule over its items —
        (order, at, `Arrival`) — as if each had just arrived, and told to nobody."""
        with self._lock:
            changed, began = self.changed, self.began
            self.changed = self.began = lambda *_: None
            try:
                for order, at, arrival in arrivals:
                    self.added(order, at, arrival)
            finally:
                self.changed, self.began = changed, began
            info(f"{self._name}: a transcript from before chats, {len(arrivals)} item(s) cut into {len(self._chats)} chat(s)")

    def _open(self, start: int, at: float, origin: str) -> dict:
        # Caller holds _lock.
        chat = {"id": uuid.uuid4().hex, "start": start, "at": at, "last": None, "title": "", "origin": origin,
                "titled": False, "wrote": None, "archived": False}
        self._chats.append(chat)
        self._version += 1
        self._dirty = True
        info(f"{self._name}: chat {chat['id'][:8]} starts at {start} ({origin}), {len(self._chats)} in all")
        self.began(origin)
        return chat

    # --- what the apps are told -----------------------------------------------------------------

    @staticmethod
    def _wire(chat: dict) -> dict:
        # The fields are a contract with the apps (docs/plans/APP_CHATS_PLAN.md).
        return {"id": chat["id"], "title": chat["title"], "start": chat["start"], "at": chat["at"],
                "last": chat["last"] if chat["last"] is not None else chat["at"],
                "said": chat.get("said", ""), "by": chat.get("by", "")}

    # --- what was said last ---------------------------------------------------------------------

    def spoken(self, newest_first) -> tuple[str, str]:
        """Who said the last words among the items handed over *newest_first*, and how they
        begin; two empty strings when none of them says anything."""
        for item in newest_first:
            words = self._said(item)
            if words.strip():
                return (BY_USER if item["kind"] == USER_KIND else BY_KEEP), opening(words)
        return "", ""

    def say(self, last: dict[str, tuple[str, str]]) -> bool:
        """What was said last in the chats *last* names by id, each as `spoken` words it: the
        transcript's to tell, which holds their items. A chat keeps it once its items are gone
        from there. True when a chat's row reads differently for it."""
        with self._lock:
            changed, left = False, len(last)
            for chat in reversed(self._chats):
                if not left:
                    break
                if chat["id"] not in last:
                    continue
                left -= 1
                by, said = last[chat["id"]]
                if chat.get("said") != said or chat.get("by") != by:
                    chat["said"], chat["by"] = said, by
                    changed = True
            if changed:
                self._dirty = True
            return changed

    def span(self, order: int) -> Optional[tuple[str, int, Optional[int]]]:
        """The chat the item at *order* is in: its id and the orders it runs from and up to
        (None: it is the last). None for a list with no chat."""
        with self._lock:
            if not self._chats:
                return None
            index = self._holder(order)
            return self._chats[index]["id"], self._chats[index]["start"], self._end(index)

    def _recall(self, chat: dict) -> None:
        """An archived chat from before the rows said what was said last: read once from the
        archive. Caller holds _lock."""
        if "said" in chat or not chat["archived"]:
            return
        items = self.archived_items(chat["id"])
        if items is None:
            return
        chat["by"], chat["said"] = self.spoken(reversed(items))
        self._dirty = True
        trace(f"{self._name}: chat {chat['id'][:8]} read from the archive for what was said last in it")

    def current(self) -> Optional[dict]:
        """The chat in progress; None for a list with none."""
        with self._lock:
            return self._wire(self._chats[-1]) if self._chats and not self._chats[-1]["archived"] else None

    def listed(self, oldest: Optional[int]) -> list[dict]:
        """The chats of a log whose oldest item has the order *oldest* (None: it holds
        nothing), oldest first: the one that item is in and every later one."""
        with self._lock:
            first = self._tail() if oldest is None else self._holder(oldest)
            return [self._wire(chat) for chat in self._chats[first:]]

    def before(self, start: Optional[int] = None, limit: int = PAGE) -> tuple[list[dict], bool]:
        """The chats that start before *start* (None: all of them), newest first, *limit* at
        most, and whether there are older ones still."""
        with self._lock:
            limit = max(1, min(MAX_PAGE, limit))
            end = len(self._chats) if start is None else self._upto(start - 1)
            page = self._chats[max(0, end - limit):end]
            for chat in page:
                self._recall(chat)
            return [self._wire(chat) for chat in reversed(page)], end > limit

    def find(self, chat_id: str) -> Optional[tuple[dict, int, Optional[int], bool]]:
        """A chat as the apps are sent it, the orders it runs from and up to (None: it is the
        last) and whether it is archived; None for an id that is no chat's."""
        with self._lock:
            for index in range(len(self._chats) - 1, -1, -1):
                if self._chats[index]["id"] == chat_id:
                    chat = self._chats[index]
                    self._recall(chat)
                    return self._wire(chat), chat["start"], self._end(index), chat["archived"]
        trace(f"{self._name}: no chat {chat_id[:8]}")
        return None

    def _end(self, index: int) -> Optional[int]:
        return self._chats[index + 1]["start"] if index + 1 < len(self._chats) else None

    def _tail(self) -> int:
        """The index of the first chat after the last archived one; the count when all are."""
        index = len(self._chats)
        while index > 0 and not self._chats[index - 1]["archived"]:
            index -= 1
        return index

    def _upto(self, order: int) -> int:
        """How many chats start at or under *order*."""
        low, high = 0, len(self._chats)
        while low < high:
            middle = (low + high) // 2
            if self._chats[middle]["start"] <= order:
                low = middle + 1
            else:
                high = middle
        return low

    def _holder(self, order: int) -> int:
        """The index of the chat *order* is in: the last that starts at or under it, else the first."""
        return max(0, self._upto(order) - 1)

    # --- the archive ----------------------------------------------------------------------------

    def due(self) -> list[tuple[str, int, int]]:
        """The chats to archive now, oldest first, each with the orders it runs from and up
        to: closed, and either the pass has been over the chat after it — its one chance to
        join the two — or `SETTLE_SECONDS` have passed since its last item. It ends at the
        first chat that is not due, so what is archived is always the transcript's beginning."""
        with self._lock:
            found = []
            if self._directory is None:
                return found
            now = self._clock()
            for index in range(self._tail(), len(self._chats) - 1):
                chat, end = self._chats[index], self._chats[index + 1]["start"]
                settled = chat["last"] is None or now - chat["last"] >= SETTLE_SECONDS
                if not settled and self._read <= end:
                    break
                found.append((chat["id"], chat["start"], end))
            return found

    def archive(self, chat_id: str, items: list[dict]) -> bool:
        """Writes a chat's items to the archive and closes it for good. False when they
        could not be written: the chat then stays as it is."""
        with self._lock:
            index = next((i for i, chat in enumerate(self._chats) if chat["id"] == chat_id), None)
            if index is None or self._archive is None or self._end(index) is None:
                trace(f"{self._name}: chat {chat_id[:8]} is not one to archive")
                return False
            chat = self._chats[index]
            if not self._archive.add(chat_id, items):
                return False
            chat["archived"] = True
            end = self._end(index)
            self._blocks = [block for block in self._blocks if block["order"] >= end]
            self._version += 1
            self._dirty = True
            self.flush()    # before the transcript drops the items: the index never says less than the archive
            info(f"{self._name}: chat {chat_id[:8]} ({chat['title'] or 'untitled'}) archived with {len(items)} item(s)")
            return True

    def archived(self) -> int:
        """How many chats are archived."""
        with self._lock:
            return self._tail()

    def written(self) -> bool:
        """Whether the user wrote in any chat, the archived ones included. An archived chat
        alone says nothing: one that held only what Keep sent closes and is archived too."""
        with self._lock:
            return any(chat["wrote"] is not None for chat in self._chats)

    def archived_items(self, chat_id: str) -> Optional[list[dict]]:
        """The items of an archived chat, from the archive; None when it holds no such chat
        or cannot be read."""
        if self._archive is None:
            return None
        items = self._archive.items(chat_id)
        if items is None:
            trace(f"{self._name}: the archive holds no chat {chat_id[:8]}")
        return items

    def archived_span(self, order: int) -> Optional[tuple[int, float]]:
        """For the transcript's trim: where the chat *order* is in ends and when its last
        item appeared, if that chat is archived — else None, and its items stay."""
        with self._lock:
            if not self._chats:
                return None
            index = self._holder(order)
            chat = self._chats[index]
            if not chat["archived"] or self._end(index) is None:
                return None
            return self._end(index), chat["last"] if chat["last"] is not None else chat["at"]

    def _take_in_files(self) -> None:
        """An install from before the archive kept each archived chat in `<chat id>.json`:
        each is written to the archive, read back, and only then deleted."""
        files = [path for path in sorted(self._directory.glob("*.json")) if _CHAT_ID.match(path.stem)]
        if not files:
            return
        archived = {chat["id"] for chat in self._chats if chat["archived"]}
        taken = 0
        for path in files:
            chat_id = path.stem
            if chat_id not in archived:
                info(f"{self._name}: {path.name} is the file of no archived chat, left as it is")
                continue
            try:
                items = json.loads(path.read_text(encoding="utf-8"))["items"]
            except (OSError, ValueError, KeyError, TypeError) as e:
                error(f"{self._name}: the file of chat {chat_id[:8]} is unreadable ({e!r}), left as it is")
                continue
            if not self._archive.add(chat_id, items) or self._archive.items(chat_id) != items:
                error(f"{self._name}: chat {chat_id[:8]} did not reach the archive whole, its file stays")
                continue
            path.unlink(missing_ok=True)
            taken += 1
        info(f"{self._name}: {taken} of {len(files)} chat file(s) from before the archive taken into it")

    # --- the search -------------------------------------------------------------------------------

    def live_from(self) -> Optional[int]:
        """The order the chats not yet archived start at: from there on a search reads the
        transcript's items, before it the archive. None when every chat is archived."""
        with self._lock:
            tail = self._tail()
            return self._chats[tail]["start"] if tail < len(self._chats) else None

    def search(self, query: Query, live: list[tuple[dict, str]], before: Optional[int] = None,
               limit: int = SEARCH_PAGE) -> tuple[list[dict], bool]:
        """What *query* finds in this list, newest first, *limit* hits at most with an order
        under *before* (None: from the newest), and whether there are older ones. *live* are
        the items of the chats not yet archived that answer it, each with its words; the
        archived ones are found here. A hit names its chat, its item (None when it is the
        chat's title that answered), the item's `order`, `at` and `kind`, and a `snippet`."""
        with self._lock:
            if not query or not self._chats:
                trace(f"{self._name}: nothing asked or a list with no chat, nothing found")
                return [], False
            limit = max(1, min(MAX_SEARCH_PAGE, limit))
            fresh = {item["order"]: (item, said) for item, said in live}
            orders = set(self._archive.find(query) if self._archive is not None else []) | set(fresh)
            holding = {self._chats[self._holder(order)]["id"] for order in orders}
            titled = {chat["start"]: chat for chat in self._chats
                      if chat["id"] not in holding and query.finds(chat["title"])}
            found = sorted((order for order in orders | set(titled) if before is None or order < before), reverse=True)
            page = found[:limit]
            kept = (self._archive.at([order for order in page if order not in fresh and order not in titled])
                    if self._archive is not None else {})
            hits = []
            for order in page:
                if order in titled:
                    chat = titled[order]
                    hits.append({"chat": self._wire(chat), "item": None, "order": order, "at": chat["at"],
                                 "kind": KIND_CHAT, "snippet": query.snippet(chat["title"])})
                    continue
                item, said = fresh.get(order) or (kept.get(order), None)
                if item is None:
                    trace(f"{self._name}: the index names an item at {order} the archive does not hold")
                    continue
                hits.append({"chat": self._wire(self._chats[self._holder(order)]), "item": item["id"], "order": order,
                             "at": item.get("at"), "kind": item["kind"],
                             "snippet": query.snippet(said if said is not None else self._said(item))})
            trace(f"{self._name}: {len(orders)} item(s) and {len(titled)} title(s) answer {query.words}, "
                  f"{len(hits)} handed over" + (", older ones left" if len(found) > limit else ""))
            return hits, len(found) > limit

    # --- the idle pass ----------------------------------------------------------------------------

    def waiting(self) -> Optional[float]:
        """When the user last wrote in the stretch no pass has read; None when there is
        nothing of theirs in it, and so nothing for a pass to do."""
        with self._lock:
            return max((block["at"] for block in self._blocks if block["order"] >= self._read and block["user"]),
                       default=None)

    def stretch(self, most: int) -> Optional[Stretch]:
        """What the idle pass reads now: the last *most* blocks nobody has read, with the
        chats that start in them and the chat in front. None when the user wrote none of them."""
        with self._lock:
            blocks = [block for block in self._blocks if block["order"] >= self._read]
            if not any(block["user"] for block in blocks):
                return None
            if len(blocks) > most:
                info(f"{self._name}: {len(blocks)} blocks unread, the pass reads the last {most}")
                blocks = blocks[-most:]
            first = blocks[0]["order"]
            starts = {chat["start"]: chat["origin"] for chat in self._chats[self._tail():]
                      if chat["start"] >= first and chat["last"] is not None}
            index = self._holder(first)
            front = self._chats[index] if self._chats[index]["start"] < first else (
                self._chats[index - 1] if index > 0 else None)
            if front is not None and front["archived"]:
                front = None
            context = [block for block in self._blocks if front is not None and front["start"] <= block["order"] < first]
            return Stretch(self._version, blocks, starts, dict(front) if front else None, context, self._top + 1)

    def recut(self, stretch: Stretch, chats: list[tuple[int, str]], continues: bool, stamps: list[tuple[int, float]]) -> int:
        """The idle pass's answer for *stretch*: the chats it holds, each the order of its
        first block and its title, and whether the first carries on the chat in front.
        *stamps* are the order and the time of every item from that chat's start on. A cut the
        button made stays — an answer without it is `Refused` whole — and `Stale` says the
        chats are no longer the ones the pass read. Returns how many chats the pass began."""
        with self._lock:
            if stretch.version != self._version:
                raise Stale()
            orders = [block["order"] for block in stretch.blocks]
            wanted = dict(chats)
            if (not chats or chats[0][0] != orders[0] or [start for start, _ in chats] != sorted(wanted)
                    or not set(wanted) <= set(orders)):
                raise Refused("its chats do not start at the blocks it was given, in order")
            missed = [start for start, origin in stretch.starts.items() if origin == BUTTON and start not in wanted]
            if missed:
                raise Refused(f"{len(missed)} chat(s) the user started are not in it")
            first, last = orders[0], orders[-1]
            front = next((chat for chat in self._chats if stretch.front and chat["id"] == stretch.front["id"]), None)
            carried = continues and front is not None and stretch.starts.get(first) != BUTTON
            if carried:
                if not front["titled"]:
                    front["title"] = wanted[first]
                del wanted[first]
            before = [chat for chat in self._chats if chat["start"] < first]
            known = {chat["start"]: chat for chat in self._chats if first <= chat["start"] <= last}
            after = [chat for chat in self._chats if chat["start"] > last]
            times = {block["order"]: block["at"] for block in stretch.blocks}
            made, began = [], 0
            for start, title in wanted.items():
                chat = known.get(start)
                if chat is None:
                    chat = {"id": uuid.uuid4().hex, "start": start, "at": times[start], "last": None, "title": "",
                            "origin": PASS, "titled": False, "wrote": None, "archived": False}
                    began += 1
                    self.began(PASS)
                chat["title"] = title
                made.append(chat)
            joined = len(known) - (len(made) - began)
            thumb, latest = self._chats[-1]["wrote"], self._chats[-1]["last"]
            self._chats = before + made + after
            for chat in made + ([front] if carried else []):
                chat["titled"] = True
            for chat in made + ([front] if front is not None else []):
                self._measure(chat, stamps, thumb, latest)
            self._read = max(self._read, stretch.end)
            self._version += 1
            self._dirty = True
            info(f"{self._name}: the pass read {len(orders)} block(s): {began} chat(s) begun, {joined} joined to the "
                 f"one before, {len(made)} titled" + (", the first carries on the chat in front" if carried else ""))
            self.changed()
            return began

    def _measure(self, chat: dict, stamps: list[tuple[int, float]], thumb: Optional[float],
                 latest: Optional[float]) -> None:
        """A chat's last item and its user's last word, after its ends moved. *stamps* are as
        old as what the pass read: the list's last chat may hold newer items, whose time is
        *latest*, and a thumb given at *thumb*. Caller holds _lock."""
        end = self._end(next(index for index, known in enumerate(self._chats) if known is chat))
        inside = [at for order, at in stamps if order >= chat["start"] and (end is None or order < end)]
        if not inside:
            return      # empty, or nothing was told of it: it stays as it was
        chat["last"] = max(inside[-1], latest or 0) if end is None else inside[-1]
        wrote = [block["at"] for block in self._blocks
                 if block["user"] and block["order"] >= chat["start"] and (end is None or block["order"] < end)]
        if end is None and thumb is not None and thumb > chat["at"]:
            wrote.append(thumb)
        chat["wrote"] = max(wrote, default=None)

    # --- the files --------------------------------------------------------------------------------

    def reconcile(self, orders: list[int]) -> None:
        """At start, against the items the transcript holds (their orders, rising): a chat
        that is not archived and has none of them is gone — the log was lost, or was saved
        behind the index — and the last one is then empty, waiting for its first item."""
        with self._lock:
            self._top = max([self._top] + orders[-1:])
            if not self._chats:
                return
            held = set(orders)
            kept = []
            for index in range(self._tail(), len(self._chats)):
                chat, end = self._chats[index], self._end(index)
                if any(order in held for order in range(chat["start"], (end if end is not None else self._top + 1))):
                    kept.append(chat)
                elif end is None:
                    if chat["last"] is not None:
                        info(f"{self._name}: the chat in progress has none of its items left, it is empty again")
                        chat.update(last=None, wrote=None, title="", titled=False, start=self._top + 1, said="", by="")
                    kept.append(chat)
                else:
                    info(f"{self._name}: chat {chat['id'][:8]} has none of its items left and was not archived — gone")
            if len(kept) != len(self._chats) - self._tail():
                self._chats[self._tail():] = kept
                self._version += 1
                self._dirty = True
            self._blocks = [block for block in self._blocks if block["order"] in held]

    def flush(self) -> None:
        """Writes the index when something changed since it was last written."""
        with self._lock:
            if not self._dirty or self._directory is None:
                return
            state = {"top": self._top, "read": self._read, "chats": self._chats, "blocks": self._blocks}
            if self._write(self._directory / INDEX_NAME, state):
                self._dirty = False
                trace(f"{self._name}: index saved, {len(self._chats)} chat(s), at {self._top}")

    def wiped(self) -> None:
        """`//wipe`: the chats stay in memory for whoever is listening and nothing of them is
        kept on disk any more."""
        with self._lock:
            if self._directory is not None:
                shutil.rmtree(self._directory, ignore_errors=True)
                self._directory = self._archive = None
                info(f"{self._name}: wiped, nothing of them is kept on disk until the next start")

    def drop(self) -> list[dict]:
        """The user has left: the folder goes. Hands back the items of every archived chat,
        for the files they name."""
        with self._lock:
            items = self._archive.all_items() if self._archive is not None else []
            if self._directory is not None:
                shutil.rmtree(self._directory, ignore_errors=True)
                self._directory = self._archive = None
            info(f"{self._name}: dropped with {len(self._chats)} chat(s), their user has left")
            self._chats, self._blocks = [], []
            return items

    def _write(self, path: Path, state: dict) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            scratch = path.with_suffix(".tmp")
            scratch.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            os.replace(scratch, path)
            return True
        except OSError as e:
            error(f"{self._name}: could not save {path}: {e}")
            return False

    def _load(self) -> None:
        if self._directory is None or not (self._directory / INDEX_NAME).is_file():
            trace(f"{self._name}: no index yet")
            return
        path = self._directory / INDEX_NAME
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            chats = [{key: chat[key] for key in ("id", "start", "at", "last", "title", "origin", "titled", "wrote",
                                                "archived")}
                     | {key: chat[key] for key in ("said", "by", "routine") if key in chat} for chat in state["chats"]]
            blocks = [{"order": int(block["order"]), "at": block["at"], "user": bool(block["user"])}
                      for block in state["blocks"]]
            self._top, self._read = int(state["top"]), int(state["read"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            error(f"{self._name}: {path} is unreadable ({e!r}), the transcript is cut anew")
            return
        self._chats, self._blocks, self.fresh = chats, blocks, False
        info(f"{self._name}: {len(self._chats)} chat(s) loaded, {len(self._chats) - self._tail()} not archived, at {self._top}")
