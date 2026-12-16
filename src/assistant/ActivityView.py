"""What a screen shows of what went on without the user, worked out once for every screen that shows it.

Two things happen beside the chats: the feeds and the server itself write system rows into the
dialog history (a message somebody received, who came home, a restart), and the autonomous
checks run (`agents/CheckRecord`). A third is no chat of anybody's list: what was said to Keep
aloud — to a room's microphone or in the app's voice mode — which the dialog history holds as
the turns of the voice channel. The app's Recent activity (`GET /app/activity`) lists the three
as one timeline, newest first, and opens one as the items of a chat.

**A row is a run.** What follows one another without anything between is one row with a count:
the messages of one sender to one chat, the events of one source, the checks that found
nothing to do. A check that ran a command stands alone. A message the owner sent is one of the
timeline as anybody's is, and what the owner and somebody wrote each other is one run — titled
with an arrow both ways once it went both ways. In a group each sender's run is a row. What was
said aloud in one place, turn after turn with no long quiet between two, is one row too, whoever of the household spoke: titled
with what it began with, and opened as the talk — what was said, the commands Keep ran and what it answered, read
back from the stored replies (`commands/StoredReplyReader`). A wake word's misfire is no row.

`snapshot` is the few rows under the app's cube — without the rows a server writes as it
comes and goes, and with the last check that did something among them however many messages
came after it. `page` is the whole timeline, a kind of it when one is asked for. `detail` is a
row opened: a check as its rounds — the thinking, the commands, what it wrote to somebody —
a talk as its turns, and a run of rows as the rows. The fields of all three are a contract with the apps; an item
of `detail` is the app chat's item (`docs/plans/APP_CHAT_PLAN.md`).

**Masking is here**: every text leaves through `mask_for_display`.
"""
import re
from dataclasses import dataclass
from html import escape
from typing import Callable, Optional

from assistant.agents import CheckRecord as Checks
from assistant.ChannelProfile import SOURCE_VOICE
from assistant.commands.CommandEcho import describe_duration
from common.FloxyDatabase import FloxyDatabase
from common.logging import info, trace
from common.vault.Redactor import mask_for_display

SECTION_ROWS = 5
PAGE_ROWS = 40
# What one reading of the timeline takes of each of its two sources, and how many readings a
# page may cost before it is handed over short.
READ_ROWS = 300
READ_CHECKS = 60
READ_TURNS = 60
MAX_READS = 8
RUN_ROWS = 500      # the most rows of a run a detail shows

# What a row is, for the screen's symbol and for the filter of `page`.
CHECK, MESSAGE, HOME, EVENT, SYSTEM, VOICE = "check", "message", "home", "event", "system", "voice"
FILTERS = {CHECK: (CHECK,), MESSAGE: (MESSAGE,), HOME: (HOME,), SYSTEM: (EVENT, SYSTEM), VOICE: (VOICE,)}
# An integration's category (`Integration.category`) as the kind of the rows its feed writes.
CATEGORY_KINDS = {"Messages": MESSAGE, "Home": HOME}
# The rows a server writes as it comes and goes: in the timeline, never under the cube.
ROUTINE_SOURCES = frozenset({"startup", "shutdown", "voice"})
SOURCE_LABELS = {"startup": "Server", "shutdown": "Server", "server": "Server", "voice": "Voice",
                 "memory_curation": "Memory", "iCloud Photos": "Photos"}

STATE_RUNNING = "running"
HEADLINE_CHARS = 160
# A feed's message row: "iMessage received:\nFrom Alice to Marcus: …" — "sent" for the owner's own.
MESSAGE_ROW = re.compile(r"\A[^\n]* (?P<way>received|sent):\n(?:From )?(?P<head>[^\n]*?): (?P<body>.*)\Z", re.DOTALL)
# What a feed writes where a message carried a file: a described one, a bare mark for one it
# did not look at, and under either the words sent with it.
DESCRIBED = re.compile(r"\A(?P<what>Image|Video) description: \[(?P<short>[^\]]*)\]")
UNDESCRIBED = re.compile(r"\A\[(?P<what>Photo|Video)\]")
SENT_WITH = re.compile(r"\nText message: (?P<text>.*)\Z", re.DOTALL)
PLACEHOLDERS = "\ufffc\ufffd"   # what a message body holds where a file stands and nothing was said
SENTENCE_END = re.compile(r"(?<=[.!?])\s")

CAUSE_WORDS = {Checks.PERIODIC: "Periodic check", Checks.WATCH: "Watch items due",
               Checks.WAKEUP: "Scheduled wake-up", Checks.QUIET: "Check after a long quiet"}
OUTCOME_WORDS = {Checks.NOTHING: "nothing to do", Checks.MESSAGED: "sent a message", Checks.REFUSED: "the model refused",
                 Checks.GAVE_WAY: "gave way to you", Checks.FAILED: "failed", Checks.STOPPED: "the server stopped"}
KEEP_WROTE = "Keep wrote"

SPOKEN = "spoken"               # what opens the key of a spoken turn's event
SPOKEN_LABEL = "Voice"
NOBODY = "user"                 # the role of a turn whose voice was nobody's the server knows
MISFIRE = "false_positive"      # the command a reply to a wake word's misfire is
DONE = "done"
TALK_QUIET = 600.0              # two turns further apart than this are two talks
# What a spoken reply carries for the voice alone: "[laughs]".
VOICE_TAG = re.compile(r"\s*\[[^\]\n]*\]\s*")


def counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def one_line(text: str) -> str:
    return " ".join((text or "").split())


def message_words(body: str) -> str:
    """One line for what a message said: its text, with a file it carried named in a word."""
    words = one_line(body.strip(PLACEHOLDERS + " \n\t"))
    if not words:
        return "Attachment"
    described, bare = DESCRIBED.match(body), UNDESCRIBED.match(body)
    if not described and not bare:
        return words
    what = "Video" if (described or bare)["what"] == "Video" else "Photo"
    sent = SENT_WITH.search(body)
    if sent and sent["text"].strip():
        return f"{what} · {one_line(sent['text'])}"
    return f"{what}: {described['short']}" if described else what


def headline(thinking: str) -> str:
    """The opening of a thought, for a list: its first sentence, cut at a word where that is long."""
    first = SENTENCE_END.split(one_line(thinking), maxsplit=1)[0]
    if len(first) <= HEADLINE_CHARS:
        return first
    return first[:HEADLINE_CHARS].rsplit(" ", 1)[0] + "…"


def source_label(source: str) -> str:
    if source in SOURCE_LABELS:
        return SOURCE_LABELS[source]
    return source if source != source.lower() else source.replace("_", " ").capitalize()


def feed_kinds() -> dict[str, str]:
    """The kind of the rows each feed writes, by the history source it writes them under."""
    from assistant.integration.Feed import Feed
    from assistant.integration.IntegrationMonitor import IntegrationMonitor
    kinds = {}
    for integration in IntegrationMonitor.get_instance().contract_integrations(Feed):
        name = getattr(integration, "feed_name", None)
        if isinstance(name, str):
            kinds[name] = CATEGORY_KINDS.get(getattr(integration, "category", ""), EVENT)
    return kinds


@dataclass
class Event:
    """One thing of the timeline: a system row of the history, or a check."""
    at: float
    kind: str
    key: tuple              # what the events of one run share
    source: str             # the label a screen shows: "iMessage", "Server"; "" for a check
    title: str
    text: str
    ref: str                # the history row's id, the check's id
    state: str = ""
    check: Optional[dict] = None
    body: str = ""          # the whole of what a row said, for the detail
    between: str = ""       # a message's title in a run that went both ways, the owner first

    @property
    def did_something(self) -> bool:
        return self.check is not None and self.check["outcome"] in (Checks.WORKED, Checks.MESSAGED)


def row_event(row: dict, kinds: dict[str, str]) -> Event:
    """A system row of the history as an event."""
    source = row["source"] or ""
    content = (row["content"] or "").strip()
    label = source_label(source)
    message = MESSAGE_ROW.match(content)
    if message:
        sender, _, chat = message["head"].partition(" to ")
        body = message["body"].strip()
        # Unordered: what two people wrote each other is one run whoever wrote. In a group the
        # chat is neither of them, so there a run is still one sender's.
        mine, theirs = (sender, chat) if message["way"] == "sent" else (chat, sender)
        return Event(row["timestamp"], MESSAGE, (source, frozenset((sender, chat))), label,
                     f"{sender} → {chat}" if chat else sender, message_words(body), str(row["id"]), body=body,
                     between=f"{mine} ←→ {theirs}")
    first, _, rest = content.partition("\n")
    return Event(row["timestamp"], kinds.get(source, SYSTEM), (source,), label, one_line(first), one_line(rest),
                 str(row["id"]), body=content)


def misfire(turn: dict) -> bool:
    """Whether Keep took what it heard for nothing said to it."""
    return any(MISFIRE in reply["content"] for reply in turn["replies"])


def turn_event(turn: dict) -> Event:
    """A spoken turn of the history as an event: what was said, and who said it where the voice
    was known. The talk of one place is one run, whoever spoke."""
    speaker = "" if turn["role"] == NOBODY else turn["role"]
    return Event(turn["timestamp"], VOICE, (SPOKEN, turn["location"] or ""), SPOKEN_LABEL, one_line(turn["content"]),
                 speaker.capitalize(), str(turn["id"]), body=turn["content"])


def talk_line(talk: list[Event]) -> str:
    """Under a talk, newest first: who spoke in it, in the order they first did, and where."""
    speakers = list(dict.fromkeys(event.text for event in reversed(talk) if event.text))
    return " · ".join(part for part in (", ".join(speakers), talk[0].key[1]) if part)


def as_written(said: str) -> str:
    """A spoken reply as text: without what only the voice reads."""
    return VOICE_TAG.sub(" ", said).strip()


def check_facts(check: dict) -> list[str]:
    """What a line says of a check beside its thought: why it ran, how much it did, how it ended."""
    items = check["items"]
    if check["cause"] == Checks.WATCH and items:
        cause = f"{items[0]} due" if len(items) == 1 else f"{counted(len(items), 'watch item')} due"
    else:
        cause = CAUSE_WORDS.get(check["cause"], CAUSE_WORDS[Checks.PERIODIC])
    facts = [cause]
    commands = sum(len(round_["commands"]) for round_ in check["rounds"])
    if commands:
        facts.append(counted(commands, "command"))
    if check["ended"]:
        facts.append(describe_duration(check["ended"] - check["started"]))
    if check["outcome"] in OUTCOME_WORDS:
        facts.append(OUTCOME_WORDS[check["outcome"]])
    return facts


def check_title(check: dict) -> str:
    """A check in one line: where its thinking ended up — the last round's opening — or, from
    a model that hands no thinking over, what it ran."""
    for round_ in reversed(check["rounds"]):
        if round_["thinking"]:
            return headline(round_["thinking"])
    commands = [command["text"] for round_ in check["rounds"] for command in round_["commands"]]
    if commands:
        return commands[0] + (f" and {len(commands) - 1} more" if len(commands) > 1 else "")
    return "Checking…" if check["outcome"] == Checks.RUNNING else "Nothing to do"


def check_event(check: dict) -> Event:
    quiet = check["outcome"] == Checks.NOTHING
    return Event(check["started"], CHECK, (CHECK,) if quiet else (CHECK, check["id"]), "", check_title(check),
                 " · ".join(check_facts(check)), check["id"],
                 state=STATE_RUNNING if check["outcome"] == Checks.RUNNING else "", check=check)


def run_title(run: list[Event]) -> str:
    """What a run of system rows is called: its newest row's title, and for messages that
    went both ways the two who wrote them. A talk is called by what it began with."""
    newest = run[0]
    if newest.kind == VOICE:
        return run[-1].title
    both_ways = newest.kind == MESSAGE and any(event.title != newest.title for event in run)
    return newest.between if both_ways else newest.title


def row_of(run: list[Event]) -> dict:
    """A run of the timeline, newest first, as the one row a screen lists. Its id names the
    newest of it and how far back it reaches, which is all `detail` needs to find it again."""
    newest, oldest = run[0], run[-1]
    if newest.kind != CHECK:
        talk = newest.kind == VOICE
        row_id = f"{'v' if talk else 's'}.{newest.ref}.{int(oldest.at * 1000)}"
        title, text = run_title(run), talk_line(run) if talk else newest.text
    elif newest.key == (CHECK,):
        row_id = f"q.{newest.ref}.{int(oldest.at * 1000)}"
        title, text = (newest.title, newest.text) if len(run) == 1 else (f"{counted(len(run), 'check')}, nothing to do", "")
    else:
        row_id = f"c.{newest.ref}"
        title, text = newest.title, newest.text
    return {"id": row_id, "kind": newest.kind, "source": newest.source, "title": mask_for_display(title),
            "text": mask_for_display(text), "at": newest.at, "from": oldest.at, "count": len(run), "state": newest.state}


def fold(events: list[Event]) -> list[list[Event]]:
    """The events, newest first, as their runs. A talk also ends where nothing was said for a while."""
    runs = []
    for event in events:
        last = runs[-1][-1] if runs else None
        if last is None or last.key != event.key or (event.kind == VOICE and last.at - event.at > TALK_QUIET):
            runs.append([event])
        else:
            runs[-1].append(event)
    return runs


class ActivityView:
    """The timeline as a screen asks for it. `kinds` says what kind of rows each feed writes;
    `reader` is what reads a stored reply back as its commands and its words."""

    _shared: Optional["ActivityView"] = None

    def __init__(self, kinds: Callable[[], dict[str, str]] = feed_kinds, reader=None):
        self._kinds = kinds
        self._reader = reader

    @classmethod
    def shared(cls) -> "ActivityView":
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    def _read(self, before: Optional[float], rows: int, checks: int, turns: int) -> tuple[list[Event], Optional[float]]:
        """The timeline before `before`, newest first, as far back as every source was read
        whole — and where that is, None when nothing older is left. A source asked for nothing
        of is left out."""
        database = FloxyDatabase.get_instance()
        system = database.system_history(before=before, limit=rows) if rows else []
        recorded = Checks.recorded(before=before, limit=checks) if checks else []
        spoken = database.spoken_turns(SOURCE_VOICE, before=before, limit=turns) if turns else []
        # A source read to its limit has older ones left: the timeline is whole only down to there.
        horizons = []
        if rows and len(system) == rows:
            horizons.append(system[-1]["timestamp"])
        if checks and len(recorded) == checks:
            horizons.append(recorded[-1]["started"])
        if turns and len(spoken) == turns:
            horizons.append(spoken[-1]["timestamp"])
        horizon = max(horizons, default=None)
        kinds = self._kinds()
        events = [row_event(row, kinds) for row in system]
        events += [check_event(check) for check in recorded]
        events += [turn_event(turn) for turn in spoken if not misfire(turn)]
        if horizon is not None:
            events = [event for event in events if event.at >= horizon]
        events.sort(key=lambda event: event.at, reverse=True)
        return events, horizon

    def snapshot(self) -> dict:
        """The rows under the app's cube."""
        events, _ = self._read(None, READ_ROWS, READ_CHECKS, READ_TURNS)
        runs = fold([event for event in events if event.key[0] not in ROUTINE_SOURCES])
        shown = runs[:SECTION_ROWS]
        worked = next((run for run in runs if run[0].did_something), None)
        if worked is not None and all(run is not worked for run in shown):
            trace("Activity: the last check that did something takes the last row under the cube")
            shown = shown[:-1] + [worked]
        return {"rows": [row_of(run) for run in shown], "more": len(runs) > len(shown)}

    def page(self, before: Optional[float] = None, limit: int = PAGE_ROWS, kind: str = "") -> dict:
        """The timeline before `before`, `limit` rows of it — of one kind when `kind` names a
        filter. `next` is the `before` of the page after it, None at the timeline's end."""
        wanted = FILTERS.get(kind)
        if kind and wanted is None:
            info(f"Activity: '{kind}' is no kind of row, the page holds every kind")
        limit = limit if limit > 0 else PAGE_ROWS
        rows = READ_ROWS if wanted is None or set(wanted) - {CHECK, VOICE} else 0
        checks = READ_CHECKS if wanted is None or CHECK in wanted else 0
        turns = READ_TURNS if wanted is None or VOICE in wanted else 0
        events, cursor = [], before
        for _ in range(MAX_READS):
            read, cursor = self._read(cursor, rows, checks, turns)
            events += [event for event in read if wanted is None or event.kind in wanted]
            if cursor is None or len(fold(events)) > limit:
                break
        runs = fold(events)
        shown = runs[:limit]
        following = shown[-1][-1].at if len(runs) > limit else cursor
        return {"rows": [row_of(run) for run in shown], "next": following if shown else None}

    def detail(self, row_id: str, route: Callable[[str], str] = lambda ref: ref) -> Optional[dict]:
        """A row opened, as a title and the items of a chat; None for a row that is gone.
        `route` makes the address of a check's file (`<check id>/<name>`) out of its name."""
        kind, _, rest = row_id.partition(".")
        ref, _, reach = rest.partition(".")
        try:
            oldest = int(reach) / 1000 if reach else None
        except ValueError:
            oldest = None
        if kind == "c":
            check = Checks.find(ref)
            if check is None:
                return None
            return self._opened(row_id, CAUSE_WORDS.get(check["cause"], CAUSE_WORDS[Checks.PERIODIC]),
                                self._check_items(check, route),
                                STATE_RUNNING if check["outcome"] == Checks.RUNNING else "")
        if kind == "q" and oldest is not None:
            newest = Checks.find(ref)
            if newest is None:
                return None
            run = [check for check in Checks.recorded(before=newest["started"] + 0.001, since=oldest, limit=RUN_ROWS)
                   if check["outcome"] == Checks.NOTHING]
            items = [item for check in reversed(run) for item in self._check_items(check, route)]
            return self._opened(row_id, counted(len(run), "check"), items)
        if kind == "s" and oldest is not None and ref.isdigit():
            return self._rows_opened(row_id, int(ref), oldest)
        if kind == "v" and oldest is not None and ref.isdigit():
            return self._talk_opened(row_id, int(ref), oldest)
        trace(f"Activity: '{row_id}' names no row")
        return None

    def _rows_opened(self, row_id: str, newest_id: int, oldest: float) -> Optional[dict]:
        database = FloxyDatabase.get_instance()
        kinds = self._kinds()
        anchor = next((row_event(row, kinds) for row in database.system_history(row_id=newest_id, limit=1)), None)
        if anchor is None:
            return None
        rows = database.system_history(before=anchor.at + 0.001, since=oldest, source=anchor.key[0], limit=RUN_ROWS)
        run = [event for row in reversed(rows) if (event := row_event(row, kinds)).key == anchor.key]
        if not run:
            trace(f"Activity: '{row_id}' has a reach that starts after its own row — nothing to open")
            return None
        message = anchor.kind == MESSAGE
        items = [{"kind": "notice", "at": event.at, "title": f"{event.source} · {event.title}" if message else event.source,
                  "html": escape(mask_for_display(event.body.strip(PLACEHOLDERS + " \n\t") or event.text))}
                 for event in run]
        return self._opened(row_id, run_title(run[::-1]) if message else anchor.source, items)

    def _talk_opened(self, row_id: str, newest_id: int, oldest: float) -> Optional[dict]:
        database = FloxyDatabase.get_instance()
        newest = next(iter(database.spoken_turns(SOURCE_VOICE, row_id=newest_id, limit=1)), None)
        if newest is None:
            return None
        anchor = turn_event(newest)
        turns = database.spoken_turns(SOURCE_VOICE, before=anchor.at + 0.001, since=oldest, limit=RUN_ROWS)
        talk = [turn for turn in reversed(turns) if turn_event(turn).key == anchor.key and not misfire(turn)]
        if not talk:
            trace(f"Activity: '{row_id}' holds no spoken turn — nothing to open")
            return None
        return self._opened(row_id, talk_line([turn_event(turn) for turn in reversed(talk)]) or SPOKEN_LABEL,
                            [item for turn in talk for item in self._turn_items(turn)])

    def _turn_items(self, turn: dict) -> list[dict]:
        """A spoken turn as the items of a chat: what was said, then each round of the reply as
        its stream showed it — the commands it ran and what Keep said."""
        if self._reader is None:
            from assistant.commands.StoredReplyReader import StoredReplyReader
            self._reader = StoredReplyReader()
        items = [{"kind": "user", "at": turn["timestamp"], "text": mask_for_display(turn["content"].strip()), "images": []}]
        for reply in turn["replies"]:
            read = self._reader.read(reply["content"])

            def ran(echoes) -> list[dict]:
                return [{"kind": "command", "at": reply["timestamp"], "text": mask_for_display(echo.text),
                         "state": DONE, "detail": "", "result": "", "images": []} for echo in echoes]
            items += ran(read.before)
            words = as_written(read.prose)
            if words:
                items.append({"kind": "assistant", "at": reply["timestamp"], "html": escape(mask_for_display(words)),
                              "final": True})
            items += ran(read.after)
        return items

    @staticmethod
    def _check_items(check: dict, route: Callable[[str], str]) -> list[dict]:
        """A check as the items of a chat: a line that says why it ran and how it ended, then
        each round's thinking (`open`: shown unfolded), its commands, and what it wrote."""
        title = CAUSE_WORDS.get(check["cause"], CAUSE_WORDS[Checks.PERIODIC])
        facts = check_facts(check)
        # Under a title that says why it ran: the watch items by name, and the rest of the facts.
        lead = ", ".join(check["items"]) if len(check["items"]) > 1 else "" if facts[0] == title else facts[0]
        items = [{"kind": "notice", "at": check["started"], "title": title,
                  "html": escape(mask_for_display(" · ".join(part for part in [lead, *facts[1:]] if part)))}]
        for round_ in check["rounds"]:
            if round_["thinking"]:
                items.append({"kind": "thinking", "at": round_["at"], "text": mask_for_display(round_["thinking"]),
                              "done": True, "open": True, "seconds": round_["seconds"]})
            for command in round_["commands"]:
                items.append({"kind": "command", "at": command["at"], "text": mask_for_display(command["text"]),
                              "state": command["state"], "detail": command["detail"],
                              "result": route(f"{check['id']}/{command['result']}") if command["result"] else "",
                              "images": [{"url": route(f"{check['id']}/{image['file']}"), "width": image["width"],
                                          "height": image["height"]} for image in command["images"]]})
            items += [{"kind": "notice", "at": command["at"], "title": KEEP_WROTE, "html": mask_for_display(command["said"])}
                      for command in round_["commands"] if command["said"]]
        return items

    @staticmethod
    def _opened(row_id: str, title: str, items: list[dict], state: str = "") -> dict:
        """The items in their order, each under an id of the row's own. `state` is `running`
        for a check that is not over: asked again, it has more."""
        return {"id": row_id, "title": mask_for_display(title), "state": state,
                "items": [{"id": f"{row_id}-{number}", "order": number, **item} for number, item in enumerate(items, 1)]}
