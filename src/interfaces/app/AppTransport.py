"""The phone app as a chat transport: what the chat layer renders (drafts, command lines,
notices, photos, approval and secret prompts) becomes items of the `Transcript` the apps draw,
and what is typed in an app — with the pictures staged beside it, the message it answers when it is
a reply to one, and the entry of the memory it is about when it was begun from one (`Subjects`) — goes to the hub as an `IncomingMessage`. So does a thumb put on a message of
Keep's: the reaction stands on the item, and is a turn as a reaction in Telegram is.

A conversation per user of the app (`Users`, `docs/plans/APP_USERS_PLAN.md`), each with a
transcript of its own: "app" is the owner's, as the console has "tui", and `app:<id>`
another user's. A device shows the list of the user its event stream named, and everything
else it does follows that link; a device that named nobody is the owner's. The owner's
conversation is where the questions only the owner answers and the messages Keep sends on
its own go; everybody else is a household member whose turns run every command. Each user is
a `post_message` destination by name. A secret typed into an app's masked field goes straight
to `hub.claim_secret`: it is never an item and never logged.

What a command handed back for the model is kept beside the log when the command ends and
never sent with the chat: the item names the file, and an app asks for it when its row is
tapped (`docs/plans/APP_COMMAND_RESULT_PLAN.md`).

Some items are also a notification on the phones registered in `Devices`, sent by `Push`
(`docs/plans/APP_PUSH_PLAN.md`), always the phones of the user whose list the item is in: a
message Keep sends on its own and a question only the owner answers, while the app is the chat
that alerts (`ChatHub.alert_channel`); the end of a reply, on the phone that asked; a
`post_message` to a user by name. Whether somebody is looking is not tracked: a phone with
the app on screen shows no notification.

Each list is cut into chats (`Chats`, `docs/plans/APP_CHATS_PLAN.md`), which the assistant
knows nothing of. The transport says of every new item whether a chat may start at it — the
user's message, or what Keep puts in the list while no reply is being written there — starts
one for the app's button (`new_chat`) and for an app that comes on screen over a chat long
quiet (`returned`), archives the chats that are closed, and
`IDLE_SECONDS` after a user's last message lets the idle pass (`ChatSplitter`) read what
they wrote. A search of a list (`search`) reads of each item what `said` says its words are,
which the transcript is built with.

The item kinds and their fields are a contract with the apps (`docs/plans/APP_CHAT_PLAN.md`).
"""
import re
import threading
import time
from datetime import datetime
from html import escape
from typing import Any, Callable, Optional

from assistant.ChannelProfile import SOURCE_APP
from assistant.commands import CommandResult
from assistant.commands.DebugCommands import DebugCommands
from assistant import Destinations
from assistant.Destinations import plain_text
from assistant.FileShelf import size_words
from assistant.Telemetry import Telemetry
from common.ConfigManager import config
from common.logging import error, info, trace
from interfaces.app import Subjects
from interfaces.app.Chats import IDLE_SECONDS, USER_KIND, Arrival
from interfaces.app.Devices import Devices
from interfaces.app.Push import Sender
from interfaces.app.Transcript import Transcript, new_id
from interfaces.app.Users import FIRST_OWNER, Users, is_device
from interfaces.chat.ChatTransport import ChatTransport
from interfaces.chat.ChatTypes import (KIND_PHOTO, KIND_REACTION, PHASE_THINKING, PHASE_WAITING, Attachment,
                                       IncomingMessage, Progress)
from interfaces.chat.MediaIntake import picture_as_jpeg

CONVERSATION = "app"    # the owner's; another user's is "app:<id>"
MAX_PICTURES = 10       # in one message, as many as the console's composer stages
# What a message of Keep's can be answered with by a tap; "" takes the reaction back.
REACTIONS = ("👍", "👎")
# The most of the message it answers a bubble carries; the turn is given the whole.
QUOTE_CHARS = 300


def written_under(chat: dict, now: float, ended: bool = True) -> str:
    """What a turn is told of a message typed on the page of an earlier chat — *chat* as the
    apps are sent one —, since the assistant knows nothing of chats: its title, the day of its
    last item (with the year when that is not *now*'s) and, with *ended*, how the last thing
    said in it begins."""
    day = datetime.fromtimestamp(chat["last"])
    date = f"{day.day} {day:%b}" + ("" if day.year == datetime.fromtimestamp(now).year else f" {day.year}")
    name = f'the chat "{chat["title"]}"' if chat["title"] else "an earlier chat"
    ending = f', which ended: "{chat["said"]}"' if ended and chat.get("said") else ""
    return f"[Under {name} of {date}{ending}]"


def conversation_of(user_id: str) -> str:
    return f"{CONVERSATION}:{user_id}" if user_id else CONVERSATION


def user_of(conversation) -> str:
    """The id of the user a conversation is of; `FIRST_OWNER` for "app"."""
    conversation = str(conversation or "")
    return conversation[len(CONVERSATION) + 1:] if conversation.startswith(CONVERSATION + ":") else FIRST_OWNER

KIND_USER = USER_KIND
KIND_ASSISTANT = "assistant"
KIND_THINKING = "thinking"
KIND_COMMAND = "command"
KIND_NOTICE = "notice"
# What a sent file is kept under: its own extension when it is a plain one, so the route can tell its type.
FILE_EXTENSION = re.compile(r"^[a-z0-9]{2,5}$")
KIND_MEDIA = "media"
KIND_APPROVAL = "approval"
KIND_SECRET = "secret"

STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"

# The most of a command's result an app is shown; what is cut says how long the whole was.

# What stands over a question's notification; its text is the question's title, never more.
APPROVAL_NEEDED = "Approval needed"
SECRET_NEEDED = "Keep needs something from you"
# Said once in the app's chat when a phone's registration moves the alerts away from another chat.
ALERTS_MOVED = ("Messages Keep sends on its own now arrive as notifications of this app, and no longer in {chat}. "
                "To keep them in {chat}, ask Keep to set <code>notify_channel</code> to <code>{channel}</code>.")

# What a turn's own list says while its question stands in the owner's chats.
ASKED_ELSEWHERE = {"approval": "This needs {owner}'s approval — asked in {where}.",
                   "secret": "This needs something only {owner} can enter — asked in {where}."}
DEBUG_IS_THE_OWNERS = "Debug commands are the owner's alone."
# The first line of a list made for a new name: a name that was meant to be the owner's (typed
# differently in the app than `owner_name` has it) must not end in an empty chat without a word.
NEW_LIST = "This is a new chat, for <b>{name}</b>."
# What the prompt's list calls a user's destination, and what a name somebody else answers to becomes.
DESTINATION_LABEL = "Keep app"
DESTINATION_SUFFIX = "-app"

# What a restart leaves of an item nobody will finish any more.
INTERRUPTED = "interrupted"
NO_LONGER_PENDING = "No longer pending"


# The working line while a reply is being written or between two rounds: nothing to word,
# but a turn is still on — the apps show their stop button for as long as there is a line.
PHASE_REPLYING = "replying"
REPLYING = {"phase": PHASE_REPLYING, "elapsed": 0.0, "output_tokens": 0, "rate": 0.0, "prefill": 0.0, "commands": 0}


def working_facts(progress: Progress) -> dict:
    """The working line as the apps are sent it: the facts, worded by the app."""
    return {"phase": progress.phase, "elapsed": round(progress.elapsed, 1),
            "output_tokens": progress.output_tokens, "rate": round(progress.rate, 1),
            "prefill": round(progress.prefill, 1), "commands": progress.commands}


def unfinished(item: dict) -> Optional[dict]:
    """What closes an item nobody is working on any more — a reply still streaming, a command
    still running, a question still open —, None for one that is finished."""
    kind = item["kind"]
    if kind == KIND_ASSISTANT and not item.get("final"):
        return {"final": True}
    if kind == KIND_THINKING and not item.get("done"):
        return {"done": True}
    if kind == KIND_COMMAND and item.get("state") == STATE_RUNNING:
        return {"state": STATE_FAILED, "detail": INTERRUPTED}
    if kind in (KIND_APPROVAL, KIND_SECRET) and not item.get("outcome"):
        return {"outcome": NO_LONGER_PENDING}
    return None


def said(item: dict) -> str:
    """The words of an item somebody wrote: the user's message, Keep's reply or notice, a
    picture's caption. "" for everything else."""
    kind = item["kind"]
    if kind == KIND_USER:
        return item.get("text") or ""
    if kind in (KIND_ASSISTANT, KIND_NOTICE):
        return plain_text(item.get("html") or "")
    if kind == KIND_MEDIA:
        return plain_text(item.get("caption") or "")
    return ""


def arrival(item: dict, replying: bool, routine: bool = False) -> Arrival:
    """What a new item means for the chats: one may start at the user's message, and at
    what Keep puts in the list while no reply is being written there. *routine* is a notice
    the server sent quietly, about itself."""
    user = item["kind"] == KIND_USER
    block = user or not replying
    return Arrival(block=block, wrote=user, words=said(item) if block else "", routine=routine)


def arrivals(items: list[dict]) -> list[tuple[int, float, Arrival]]:
    """The same for a list from before chats, where nobody noted when a reply was being
    written: an item counts as part of one when it is a reply's own kind, or follows the
    message, the thinking or the command a reply goes on after."""
    found, before = [], None
    for item in items:
        replying = item["kind"] in (KIND_ASSISTANT, KIND_THINKING, KIND_COMMAND) or before in (
            KIND_USER, KIND_THINKING, KIND_COMMAND)
        found.append((item["order"], item["at"], arrival(item, replying)))
        before = item["kind"]
    return found


class PicturesRefused(Exception):
    """The pictures sent with a message cannot be taken: why, in a few words the app shows."""


class ReactionRefused(Exception):
    """A reaction that cannot be taken: why, in a few words."""


class ChatRefused(Exception):
    """A new chat that cannot be started now: why, in a few words."""


class AppDraft:
    """One reply bubble as an `assistant` item, its thinking as an item of its own before it."""

    def __init__(self, transcript: Transcript, on_final: Optional[Callable[[str], None]] = None):
        self._transcript = transcript
        self._on_final = on_final
        self._id: Optional[str] = None
        self._thinking_id: Optional[str] = None
        self._thinking_shown: Optional[tuple] = None
        self._thinking_text = ""
        self._thinking_started = 0.0
        self._closed = False

    def show_progress(self, progress: Progress) -> None:
        if self._closed:
            return
        self._transcript.set_working(working_facts(progress))
        if progress.thinking_text:
            self._thinking_text = progress.thinking_text
            self._show_thinking(done=progress.phase != PHASE_THINKING)

    def update(self, html: str) -> bool:
        if self._closed or not html.strip():
            return False
        self._show(html, final=False)
        return True

    def finalize(self, html: str) -> bool:
        self._closed = True
        self._show(html, final=True)
        if self._on_final is not None:
            self._on_final(html)
        return True

    def discard(self) -> None:
        self._closed = True
        self._transcript.set_working(REPLYING)
        self._show_thinking(done=True)
        if self._id is None:
            trace("App draft discarded before anything was shown")
            return
        self._transcript.remove(self._id)
        self._id = None

    def _show(self, html: str, final: bool) -> None:
        self._transcript.set_working(REPLYING)
        self._show_thinking(done=True)
        if self._id is None:
            self._id = new_id()
        self._transcript.upsert(self._id, KIND_ASSISTANT, html=html, final=final)

    def _show_thinking(self, done: bool) -> None:
        if not self._thinking_text:
            return
        if self._thinking_id is None:
            self._thinking_id = new_id()
            self._thinking_started = time.monotonic()
        if self._thinking_shown is not None and self._thinking_shown[1]:
            return      # folded already: the seconds it took stand
        shown = (self._thinking_text, done)
        if shown == self._thinking_shown:
            return
        self._thinking_shown = shown
        self._transcript.upsert(self._thinking_id, KIND_THINKING, text=self._thinking_text, done=done,
                                seconds=round(time.monotonic() - self._thinking_started, 1))


class _Turns:
    """Whose reply is being written in one conversation, for the notification at its end."""

    def __init__(self):
        self.replying = 0                       # replies in flight: a superseded one winds down beside its successor
        self.asked_by: Optional[str] = None     # the phone of the message no reply has started for yet
        self.answers: Optional[str] = None      # the phone the newest reply answers; None: the server started the turn
        self.turn = 0                           # counts the replies started: a bubble belongs to the one it was begun in
        self.final: Optional[str] = None        # the last bubble the newest reply finished


class AppTransport(ChatTransport):
    name = "App"
    source = SOURCE_APP
    max_message_length = 0
    keeps_partial_reply = True
    lang = "en"
    channel = "app"

    def __init__(self, transcript: Transcript, devices: Optional[Devices] = None, sender: Optional[Sender] = None,
                 users: Optional[Users] = None, splitter=None, memory=None):
        self.transcript = transcript            # the owner's; the media of every list is served from it
        self._memory = memory                   # where a message's subject is read; None: the process's own view
        self.devices = devices if devices is not None else Devices()
        self.users = users if users is not None else Users()
        self.users.created = self._user_created
        self.users.dropped = self._user_dropped
        self._sender = sender if sender is not None else Sender(self.devices)
        if splitter is None:
            from interfaces.app.ChatSplitter import ChatSplitter    # it reads the items by this module's kinds
            splitter = ChatSplitter()
        self._splitter = splitter
        self._hub = None
        # The other users' transcripts by user id, opened when first needed, and the
        # destinations registered for the users; guarded by _lists.
        self._lists = threading.RLock()
        self._transcripts: dict[str, Transcript] = {}
        self._registered: list[Destinations.Destination] = []
        self._wanted: Optional[list] = None
        self._serving = False
        self._wiped = False     # `//wipe` ran: a list opened from now on is kept nowhere either
        self._passes: dict[str, threading.Timer] = {}   # per conversation, the idle pass that waits for its hour
        # Per conversation, whose reply is being written; guarded by _turns.
        self._turns = threading.Lock()
        self._routine: set[str] = set()     # the ids of the notices sent quietly, until the chats are told of them
        self._state: dict[str, _Turns] = {}
        self._adopt(CONVERSATION, transcript)

    def start(self, hub) -> None:
        self._hub = hub
        for user in self.users.all():
            transcript = self.transcript_of(conversation_of(user.id))
            # What they wrote long ago is in their archived chats, no longer in the log.
            wrote = any(item["kind"] == KIND_USER for item in transcript.items()) or transcript.chats.written()
            if not wrote and not self.users.linked(user.id):
                # A name typed once and corrected leaves nothing behind.
                self.users.drop(user.id, "they never wrote and no device is theirs")
        with self._lists:
            self._serving = True
        for conversation, transcript in self._all_transcripts():
            self._settle(conversation, transcript)
            transcript.archive_chats(lambda item: unfinished(item) is None)
            waiting = transcript.chats.waiting()
            if waiting is not None:
                # What a user wrote before the stop is read when its ten minutes are over, a minute from now at the least.
                self._await_pass(conversation, max(60.0, waiting + IDLE_SECONDS - time.time()))
        self._sync_destinations()
        info(f"App chat transport started (/app, a conversation per user: the owner and {len(self.users.all())} more).")

    def stop(self) -> None:
        self._hub = None
        self._sender.stop()
        with self._lists:
            self._serving = False
            for destination in self._registered:
                Destinations.release(destination)
            self._registered, self._wanted = [], None
            for timer in self._passes.values():
                timer.cancel()
            self._passes = {}
        for _, transcript in self._all_transcripts():
            transcript.set_working(None)
            transcript.flush(closed=True)

    def wiped(self) -> None:
        """`//wipe` deleted the chat's files: the phones, the users and the logs are kept
        nowhere from now on, or the stop would write the old household's back for the next one."""
        self.devices.wiped()
        with self._lists:
            self._wiped = True
        for _, transcript in self._all_transcripts():
            transcript.wiped()
        self.users.wiped()

    # --- users and their lists ----------------------------------------------------------------

    def transcript_of(self, conversation) -> Transcript:
        """The list a conversation is kept in. A conversation of nobody (its user has left, a
        reply was still on its way) gets a list that is kept nowhere."""
        user = user_of(conversation)
        if not user:
            return self.transcript
        with self._lists:
            transcript = self._transcripts.get(user)
            if transcript is None:
                transcript = self._transcripts[user] = self.transcript.for_user(user)
                self._adopt(conversation_of(user), transcript)
                if self._wiped:
                    transcript.wiped()
                elif self.users.get(user) is None:
                    info(f"App chat: [{conversation}] is no user's conversation, what is written there is not kept")
                    transcript.drop()
            return transcript

    # --- the chats a list is cut into ---------------------------------------------------------

    def _adopt(self, conversation: str, transcript: Transcript) -> None:
        """A list's chats are told of every new item from now on; a list from before chats is
        cut by the clock first."""
        chats = transcript.chats
        if chats.fresh:
            items = transcript.items()
            if items:
                chats.replay(arrivals(items))
            else:
                trace(f"App chat [{conversation}]: an empty list, its first item starts its first chat")
        chats.began = lambda origin: Telemetry.get_instance().app_chat(origin)
        transcript.on_new = lambda item: self._item_added(conversation, transcript, item)

    def _item_added(self, conversation: str, transcript: Transcript, item: dict) -> None:
        # Called by the transcript for an item that is new, under its lock.
        with self._turns:
            replying = self._turns_of(conversation).replying > 0
        routine = item["id"] in self._routine
        self._routine.discard(item["id"])
        transcript.chats.added(item["order"], item["at"], arrival(item, replying, routine))
        transcript.archive_chats(lambda item: unfinished(item) is None)

    def new_chat(self, device: str = "") -> dict:
        """The app's new-chat button on *device*: a chat starts at the end of its user's list,
        as the apps are sent one. `ChatRefused` while a reply is being written there — the
        rest of it would land in the new chat."""
        conversation = conversation_of(self.users.of(device))
        with self._turns:
            replying = self._turns_of(conversation).replying > 0
        if replying:
            info(f"App chat [{conversation}]: a new chat asked for while a reply is being written — refused")
            raise ChatRefused("a reply is being written")
        chat = self.transcript_of(conversation).chats.new_chat()
        info(f"App chat [{conversation}]: the new-chat button, chat {chat['id'][:8]} is the one in progress")
        return chat

    def returned(self, device: str = "") -> Optional[dict]:
        """The app on *device* came on screen: the chat in progress of its user's list as the
        apps are sent one — a new, empty one when the last had been quiet for `QUIET_SECONDS`
        (`Chats.returned`). None for a list with no chat. Never while a reply is being written:
        the chat it is written in goes on."""
        return self._returned(conversation_of(self.users.of(device)))

    def _returned(self, conversation: str) -> Optional[dict]:
        chats = self.transcript_of(conversation).chats
        with self._turns:
            replying = self._turns_of(conversation).replying > 0
        if replying:
            info(f"App chat [{conversation}]: the app is back while a reply is being written, the chat goes on")
            return chats.current()
        return chats.returned()

    def chats_before(self, device: str = "", before: Optional[int] = None, limit: int = 0) -> tuple[list[dict], bool]:
        """The chats of *device*'s user that start before *before* (None: all), newest first,
        and whether there are older ones."""
        chats = self.transcript_of(conversation_of(self.users.of(device))).chats
        return chats.before(before, limit) if limit else chats.before(before)

    def chat(self, device: str, chat_id: str) -> Optional[dict]:
        """A chat of *device*'s user with its items; None for an id that is none of theirs."""
        return self.transcript_of(conversation_of(self.users.of(device))).chat(chat_id)

    def search(self, device: str, text: str, before: Optional[int] = None, limit: int = 0) -> tuple[list[dict], bool]:
        """What *text* finds in the chats of *device*'s user, newest first, and whether there
        are older hits (`Transcript.search`)."""
        return self.transcript_of(conversation_of(self.users.of(device))).search(text, before, limit)

    def _await_pass(self, conversation: str, delay: float = IDLE_SECONDS) -> None:
        """The idle pass over a list is due *delay* from now, and no sooner whatever was set before."""
        with self._lists:
            if not self._serving:
                return
            waiting = self._passes.pop(conversation, None)
            if waiting is not None:
                waiting.cancel()
            timer = self._passes[conversation] = threading.Timer(delay, self.run_pass, args=(conversation,))
            timer.name = "appchatspass"
            timer.daemon = True
            timer.start()

    def run_pass(self, conversation: str) -> None:
        """The idle pass's hour for one list — the timer's body: the user has written nothing
        for `IDLE_SECONDS`. A reply still being written puts it off."""
        with self._lists:
            self._passes.pop(conversation, None)
        with self._turns:
            replying = self._turns_of(conversation).replying > 0
        if replying:
            info(f"App chat [{conversation}]: the idle pass is due while a reply is being written, put off")
            self._await_pass(conversation)
            return
        transcript = self.transcript_of(conversation)
        try:
            self._splitter.run(transcript, self.users.name_of(user_of(conversation)))
        except Exception as e:
            error(f"App chat [{conversation}]: the idle pass failed: {e!r}")
        transcript.archive_chats(lambda item: unfinished(item) is None)

    def _all_transcripts(self) -> list[tuple[str, Transcript]]:
        with self._lists:
            return [(CONVERSATION, self.transcript)] + [(conversation_of(user), transcript)
                                                        for user, transcript in self._transcripts.items()]

    def listen(self, device: str, name: str) -> tuple[Transcript, str]:
        """A device opens its event stream as *name*: the list it is shown, and the server's
        spelling of whose it is. This — and nothing else — makes the device that user's; a
        stream that names no device is the owner's whatever name it carries, and its name
        makes nobody."""
        user = FIRST_OWNER
        if is_device(device):
            user = self.users.resolve(name)
            self.users.link(device, user)
            self._sync_destinations()
        elif name.strip():
            info("App chat: a stream with a name and no device (an app from before users) — it is shown the owner's list")
        return self.transcript_of(conversation_of(user)), self.users.name_of(user)

    def end_listeners(self) -> None:
        """The server is stopping: every stream of every list ends."""
        for _, transcript in self._all_transcripts():
            transcript.end_listeners()

    def _user_created(self, user) -> None:
        self.send_text(conversation_of(user.id), NEW_LIST.format(name=escape(user.name)))

    def _user_dropped(self, user) -> None:
        with self._lists:
            transcript = self._transcripts.get(user.id)
        if transcript is None:
            # Never opened in this run: opened now, so its file and its media go.
            transcript = self.transcript.for_user(user.id)
            with self._lists:
                self._transcripts[user.id] = transcript
        transcript.drop()
        self._sync_destinations()

    def _sync_destinations(self) -> None:
        """A `post_message` destination per user under their name, the owner included once
        there is somebody beside them — a household of one keeps `owner` alone. A name
        is claimed, never taken: one that somebody else answers to (a Telegram group of that
        title) becomes `<name>-app`. A person of the iMessage chat is `<name>-imessage`, so
        the bare name is free for the app."""
        with self._lists:
            if not self._serving:
                return
            users = self.users.all()
            wanted = [(user.id, user.name) for user in users]
            if users:
                wanted.insert(0, (FIRST_OWNER, self.users.name_of(FIRST_OWNER)))
            if wanted == self._wanted and all(Destinations.holds(d) for d in self._registered):
                return
            for destination in self._registered:
                Destinations.release(destination)
            self._registered = []
            for user, name in wanted:
                conversation = conversation_of(user)
                claimed = None
                for candidate in (name, name + DESTINATION_SUFFIX):
                    claimed = Destinations.claim(Destinations.Destination(
                        candidate, Destinations.KIND_CHAT, lambda text, c=conversation: self._post(c, text),
                        label=DESTINATION_LABEL, serves=lambda sender, c=conversation: self._asked_from(sender, c),
                        send_file=lambda data, file_name, mime_type, caption, c=conversation:
                            self._post_file(c, data, file_name, mime_type, caption)))
                    if claimed is not None:
                        break
                if claimed is None:
                    info(f"App chat: no free destination name for {name!r} — the assistant cannot post to their list by name")
                    continue
                if claimed.name != name:
                    info(f"App chat: the destination name {name!r} is not free — registered as {claimed.name!r}")
                self._registered.append(claimed)
            self._wanted = wanted
            info(f"App chat: {len(self._registered)} user(s) are post_message destinations")

    def _asked_from(self, sender, conversation: str) -> bool:
        return sender.source == self.source and sender.conversation == conversation

    def _post(self, conversation: str, text: str) -> bool:
        """A `post_message` to a user by name: in their list, and on their phones whatever
        `notify_channel` says — that key is about what Keep sends unasked."""
        if not self.send_text(conversation, text):
            return False
        if self._hub is not None:
            self._hub.record(self, conversation, "assistant", plain_text(text))
        self._push(conversation, KIND_NOTICE, plain_text(text))
        return True

    def _post_file(self, conversation: str, data: bytes, name: str, mime_type: str, caption: str) -> bool:
        """A file of a `post_message` to a user by name: in their list and a line on their phones."""
        if not self.send_file(conversation, data, name, mime_type, caption):
            info(f"App chat [{conversation}]: the posted file {name!r} ({mime_type or 'no type'}) was not shown")
            return False
        said = plain_text(caption) or name
        if self._hub is not None:
            self._hub.record(self, conversation, "assistant", said)
        self._push(conversation, KIND_NOTICE, said)
        info(f"App chat [{conversation}]: posted the file {name!r} ({len(data)} bytes)")
        return True

    def _settle(self, conversation: str, transcript: Transcript) -> None:
        """What the last run of the server left unfinished is closed, so no app shows a reply
        still streaming, a command still running or a question still open after a restart."""
        settled = 0
        for item in transcript.items():
            closed = unfinished(item)
            if closed is None:
                continue
            transcript.amend(item["id"], **closed)
            settled += 1
        if settled:
            info(f"App chat [{conversation}]: {settled} item(s) the last run left unfinished were closed")
        else:
            trace(f"App chat [{conversation}]: nothing left unfinished by the last run")

    def owner_conversations(self) -> list:
        """The owner's list alone: a household member's question is asked there, not in theirs."""
        return [CONVERSATION]

    def attended(self) -> bool:
        """A device of the owner's holds an event stream, so their list is on somebody's screen."""
        attended = self.transcript.listeners() > 0
        if not attended:
            trace("App chat: no device of the owner's is connected — the app is not attended")
        return attended

    # --- notifications ------------------------------------------------------------------------

    def alerts(self) -> bool:
        """A phone of the owner's takes notifications: "the owner has the app"."""
        return any(self.users.of(device.id) == FIRST_OWNER for device in self.devices.all())

    def alert(self, conversation, text: str) -> None:
        self._push(conversation, KIND_NOTICE, plain_text(text))

    def register_device(self, device_id: str, token: Optional[str], environment: str, key: str, name: str) -> None:
        """A phone says where its notifications go — *token* None: nowhere any more — and
        that it has just been looked at. `DeviceRefused` for fields the wire does not know."""
        if token is None:
            self.devices.forget(device_id)
            return
        before = self._alert_channel()
        self.devices.register(device_id, token, environment, key, name)
        if before is not None and before is not self and self._alert_channel() is self:
            # The other chat going quiet must not be a riddle.
            info(f"App chat: with this phone the app is the chat that alerts, no longer {before.name} — said in the chat")
            self.send_text(conversation_of(self.users.of(device_id)),
                           ALERTS_MOVED.format(chat=escape(before.name), channel=escape(before.channel)))

    def _alert_channel(self):
        return self._hub.alert_channel() if self._hub is not None else None

    def _push(self, conversation, kind: str, body: str, title: str = "", only: Optional[str] = None) -> None:
        """A notification to every registered phone of the user *conversation* is of, or to
        the one of them *only* names."""
        user = user_of(conversation)
        devices = [device for device in self.devices.all() if self.users.of(device.id) == user]
        if only is not None:
            devices = [device for device in devices if device.id == only]
        if not devices or not body.strip():
            trace(f"App chat [{conversation}]: no notification for a {kind} — "
                  f"{'it has no text' if devices else 'no phone of this user to send it to'}")
            return
        info(f"App chat [{conversation}]: a {kind} goes to {len(devices)} phone(s) as a notification")
        for device in devices:
            self._sender.push(device, kind, body, title)

    def _push_question(self, conversation, kind: str, heading: str, title: str) -> None:
        """A question only the owner answers rings the owner's phones while the app is the
        chat that alerts, and during a turn of the app's own — the owner's, asked nowhere
        else, or a household member's that waits for it."""
        with self._turns:
            own_turn = any(state.replying > 0 for state in self._state.values())
        if own_turn or self._alert_channel() is self:
            self._push(conversation, kind, plain_text(title), heading)
        else:
            trace(f"App chat: the {kind} is not pushed — another chat alerts, and no turn of the app's is running")

    def _turns_of(self, conversation) -> _Turns:
        # Caller holds _turns.
        return self._state.setdefault(str(conversation), _Turns())

    def _reply_final(self, conversation, turn: int, html: str) -> None:
        with self._turns:
            state = self._turns_of(conversation)
            if turn == state.turn:
                state.final = html
            else:
                trace("App chat: a bubble of a superseded reply, not what the reply's end announces")

    # --- from the apps ------------------------------------------------------------------------

    def submit(self, item_id: str, text: str, user: str = "", pictures: list = (), device: str = "",
               quote: str = "", returning: bool = False, chat: str = "", about: str = "") -> bool:
        """A message typed in an app, under the id the app gave its bubble, with the pictures
        staged beside it (their bytes): a text message, or a photo message carrying every
        picture with the text as its caption, as the console sends one. *device* is the phone
        it was typed on: the message goes to the list of the user that device is linked to
        (the owner's for a device that is nobody's, where *user* is who wrote it), and
        the end of its reply is a notification there. *quote* is the text of the message it
        was written as a reply to, as the app showed it: the bubble carries it and the turn
        is told, as for a reply in Telegram. *returning* says the app came on screen and has
        not yet heard which chat is in progress: the message is its return too (`returned`),
        so it lands in the chat the app drew it in. *chat* is the id of the earlier chat whose
        page it was typed on: it lands in the chat in progress all the same, the turn is told
        which chat that was (`written_under`), and a message that is no reply to one carries
        what was said last there as its quote. *about* names what the message is about — an
        entry of the memory, opened in the app (`Subjects`): the bubble carries its name and
        the turn is told which entry it is; the owner's alone, as the memory is. False for an
        empty message;
        `PicturesRefused` for pictures that cannot be taken. An id the list already holds is
        an app sending again what did arrive: taken, and no second turn."""
        text = (text or "").strip()
        pictures = list(pictures)
        if not text and not pictures:
            trace("App chat: empty message ignored")
            return False
        who = self.users.of(device)
        conversation = conversation_of(who)
        transcript = self.transcript_of(conversation)
        if item_id and transcript.item(item_id) is not None:
            info(f"App chat [{conversation}]: message {item_id} is in the list already, sent again — no second turn")
            return True
        jpegs = self._as_jpegs(pictures)
        quote = (quote or "").strip()
        if returning:
            self._returned(conversation)
        under = self._under(conversation, chat)
        subject = self._subject(conversation, who, about)
        answered = quote or (under or {}).get("said", "")
        shown = {"quote": answered if len(answered) <= QUOTE_CHARS else answered[:QUOTE_CHARS] + "…"} if answered else {}
        transcript.upsert(item_id or new_id(), KIND_USER, text=text,
                          images=[self._keep_picture(jpeg) for jpeg in jpegs], **shown,
                          **({"about": subject.item()} if subject else {}))
        self._await_pass(conversation)
        if self._hub is None:
            info("App chat: no chat hub attached, cannot send the message")
            self.send_text(conversation, "Sorry, the chat is not connected to the assistant.")
            return True
        debug = not jpegs and DebugCommands.is_command(text)
        if debug and who != FIRST_OWNER:
            info(f"App chat [{conversation}]: debug command {text} from {self.users.name_of(who)}, "
                 f"who is not the owner — refused")
            self.send_text(conversation, DEBUG_IS_THE_OWNERS)
            return True
        info(f"App chat [{conversation}]: {text or '[no text]'}" + (f" (+{len(jpegs)} picture(s))" if jpegs else "")
             + (f" (a reply to a message of {len(quote)} chars)" if quote else "")
             + (f" (typed under the earlier chat {under['id'][:8]})" if under else "")
             + (f" (about {subject.ref})" if subject else ""))
        told = [written_under(under, time.time(), ended=not quote)] if under else []
        told += [subject.told] if subject else []
        message = IncomingMessage(conversation=conversation, sender=self._writer(who, user), message_id=item_id,
                                  text=text, reply_to_text=quote or None,
                                  context="\n".join(told) or None)
        if jpegs:
            message.kind = KIND_PHOTO
            message.attachments = [Attachment(jpeg, "image/jpeg", "photo") for jpeg in jpegs]
        # A debug command is answered without a reply: it must not pass for the next turn's asker.
        if not debug:
            with self._turns:
                self._turns_of(conversation).asked_by = device or ""
        if self._hub.receive(self, message) is False:
            with self._turns:
                self._turns_of(conversation).asked_by = None    # dropped on the spot: no reply will start for it
        return True

    def _subject(self, conversation: str, who: str, about: str) -> Optional[Subjects.Subject]:
        """What a message of *who* says it is about; None for nothing, and for anybody but the
        owner: the memory is the owner's to read, and a name of it is not told on request."""
        if about and who != FIRST_OWNER:
            info(f"App chat [{conversation}]: the message names a subject and {self.users.name_of(who)} is not "
                 f"the owner — the turn is told of none")
            return None
        return Subjects.resolve(about, self._memory)

    def _under(self, conversation: str, chat_id: str) -> Optional[dict]:
        """The earlier chat of *conversation* a message was typed under, as the apps are sent
        one; None for no id, the chat in progress and an id that is no chat of the list's (the
        idle pass joined it to another since the app drew it)."""
        if not chat_id:
            return None
        chats = self.transcript_of(conversation).chats
        current = chats.current()
        if current is not None and current["id"] == chat_id:
            trace(f"App chat [{conversation}]: the message names the chat in progress, nothing to tell the turn")
            return None
        found = chats.find(chat_id)
        if found is None:
            info(f"App chat [{conversation}]: the message names chat {chat_id[:8]}, which is none of the list's — "
                 f"the turn is told of no earlier chat")
            return None
        return found[0]

    def _writer(self, who: str, user: str) -> str:
        """Who a device's user is to the assistant; for a device that is nobody's, the name it sent."""
        return self.users.name_of(who) if who else (user or config.get_owner_name())

    def react(self, item_id: str, reaction: str, user: str = "", device: str = "") -> bool:
        """A thumb put on a message of Keep's in the list of *device*'s user — one of
        `REACTIONS`, or "" to take it back. The item carries it from now on, for every device
        of that list, and a thumb that is new is a turn as a reaction in Telegram is: the
        assistant is told what was reacted to and answers only when it has something to say.
        One taken back is no turn. False for an item the list no longer holds;
        `ReactionRefused` for a reaction or an item that takes none."""
        if reaction and reaction not in REACTIONS:
            info(f"App chat: a reaction of {len(reaction)} chars that is none of {' '.join(REACTIONS)} — refused")
            raise ReactionRefused(f"the reaction must be one of {' '.join(REACTIONS)}, or empty")
        who = self.users.of(device)
        conversation = conversation_of(who)
        transcript = self.transcript_of(conversation)
        item = transcript.item(item_id)
        if item is None:
            info(f"App chat [{conversation}]: a reaction to {item_id[:8] or 'no item'}, which the list does not hold")
            return False
        if item["kind"] not in (KIND_ASSISTANT, KIND_NOTICE):
            info(f"App chat [{conversation}]: a reaction to a {item['kind']} item — refused, only what Keep said takes one")
            raise ReactionRefused("only a message of Keep's takes a reaction")
        if item["kind"] == KIND_ASSISTANT and not item.get("final"):
            # The reply's next word would write the item anew, without the thumb.
            info(f"App chat [{conversation}]: a reaction to a reply still being written — refused")
            raise ReactionRefused("the reply is still being written")
        if item.get("reaction", "") == reaction:
            trace(f"App chat [{conversation}]: {item_id[:8]} has the reaction {reaction or 'none'} already, nothing changes")
            return True
        transcript.amend(item_id, reaction=reaction)
        transcript.chats.wrote()
        if not reaction:
            info(f"App chat [{conversation}]: the reaction to {item_id[:8]} was taken back, which is no turn")
            return True
        info(f"App chat [{conversation}]: reaction {reaction} to {item_id[:8]}")
        if self._hub is None:
            info("App chat: no chat hub attached, the reaction is shown and told to nobody")
            return True
        with self._turns:
            self._turns_of(conversation).asked_by = device or ""
        self._hub.receive(self, IncomingMessage(
            conversation=conversation, sender=self._writer(who, user), message_id=item_id, kind=KIND_REACTION,
            reaction=reaction, reaction_target_text=plain_text(item.get("html") or "") or None))
        return True

    @staticmethod
    def _as_jpegs(pictures: list) -> list:
        """The pictures as the vision tier reads them, whatever an app sent them as."""
        if len(pictures) > MAX_PICTURES:
            info(f"App chat: {len(pictures)} pictures in one message, more than the {MAX_PICTURES} it may carry — refused")
            raise PicturesRefused(f"more than {MAX_PICTURES} pictures")
        jpegs = [picture_as_jpeg(data) for data in pictures]
        unread = sum(jpeg is None for jpeg in jpegs)
        if unread:
            info(f"App chat: {unread} of {len(pictures)} picture(s) could not be read — the message is refused")
            raise PicturesRefused("a picture could not be read")
        return jpegs

    def interrupt(self, device: str = "") -> None:
        """The stop button of *device*: the reply in its user's list ends, nobody else's."""
        if self._hub is None:
            trace("App chat: stop with no hub attached, nothing to cancel")
            return
        conversation = conversation_of(self.users.of(device))
        info(f"App chat [{conversation}]: stopping the in-flight reply")
        self._hub.session_for(self, conversation).cancel()
        with self._turns:
            state = self._turns_of(conversation)
            if state.asked_by is not None:
                trace("App chat: the stopped message never became a turn, the next turn is not its phone's")
            state.asked_by = None

    def answer_approval(self, token: str, decision: str) -> bool:
        """False when the question is no longer open."""
        if self._hub is None:
            trace("App chat: approval answered with no hub attached, dropped")
            return False
        taken = self._hub.resolve_approval(token, decision, "app")
        if not taken:
            self._close_stale(KIND_APPROVAL, token)
        return taken

    def answer_secret(self, token: str, value: Optional[str]) -> bool:
        """An app's masked field was submitted (*value*) or dismissed (None)."""
        if self._hub is None:
            trace("App chat: secret answered with no hub attached, dropped")
            return False
        if value is None:
            taken = self._hub.cancel_secret(token, "app")
        else:
            taken = self._hub.claim_secret(self, CONVERSATION, value, "app", token=token)
        if not taken:
            self._close_stale(KIND_SECRET, token)
        return taken

    def _close_stale(self, kind: str, token: str) -> None:
        # A prompt only ever stands in the owner's list.
        item = self.transcript.item(self._prompt_id(kind, token))
        if item is None or item.get("outcome"):
            trace(f"App chat: no open {kind} prompt [{token[:8]}] to close")
            return
        info(f"App chat: the {kind} prompt [{token[:8]}] is no longer pending, closing it")
        self._close_prompt(CONVERSATION, kind, item["id"], NO_LONGER_PENDING)

    # --- ChatTransport ----------------------------------------------------------------------

    def send_text(self, conversation, html: str, *, silent: bool = False, preview: bool = True) -> bool:
        if not html.strip():
            trace("App chat: empty text not shown")
            return False
        item_id = new_id()
        if silent:
            # Sent quietly is the server saying it is up again: no title for a chat that says more.
            self._routine.add(item_id)
        self.transcript_of(conversation).upsert(item_id, KIND_NOTICE, html=html)
        return True

    def send_photo(self, conversation, data: bytes, caption: str = "") -> bool:
        self._add_photo(conversation, data, caption, album="")
        return True

    def send_photo_album(self, conversation, photos: list[tuple[bytes, str]]) -> bool:
        album = new_id()
        for data, caption in photos:
            self._add_photo(conversation, data, caption, album)
        return True

    def send_video(self, conversation, data: bytes, caption: str = "",
                   thumbnail: Optional[bytes] = None) -> bool:
        poster, width, height = "", 0, 0
        if thumbnail is None:
            trace("App chat: video without a poster frame")
        else:
            extension, width, height = self._picture_facts(thumbnail)
            poster = self.transcript.add_media(thumbnail, extension)
        self.transcript_of(conversation).upsert(
            new_id(), KIND_MEDIA, media="video", url=self.transcript.add_media(data, "mp4"),
            poster=poster, caption=caption, width=width, height=height, album="")
        return True

    def send_file(self, conversation, data: bytes, name: str, mime_type: str, caption: str = "") -> bool:
        """A picture or a video as the list always shows them; any other file as a notice that
        carries it in `file` — its `html` names the file for an app from before files."""
        if (mime_type or "").split("/")[0].lower() in ("image", "video"):
            return super().send_file(conversation, data, name, mime_type, caption)
        name = name.strip() or "file"
        extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if not FILE_EXTENSION.match(extension):
            extension = "bin"
        url = self.transcript.add_media(data, extension)
        line = f"📎 {escape(name)} ({size_words(len(data))})"
        self.transcript_of(conversation).upsert(
            new_id(), KIND_NOTICE, html=f"{line}\n{caption}" if caption else line,
            file={"url": url, "name": name, "mime_type": mime_type or "", "size": len(data), "caption": caption})
        info(f"App chat [{conversation}]: the file {name!r} ({mime_type or 'no type'}, {len(data)} bytes) is in the list")
        return True

    def _add_photo(self, conversation, data: bytes, caption: str, album: str) -> None:
        self.transcript_of(conversation).upsert(new_id(), KIND_MEDIA, media="photo", poster="", caption=caption,
                                                album=album, **self._keep_picture(data))

    def _keep_picture(self, data: bytes) -> dict:
        """A picture kept in the media folder every list shares, as an item names it: its
        address and its size."""
        extension, width, height = self._picture_facts(data)
        return {"url": self.transcript.add_media(data, extension), "width": width, "height": height}

    @staticmethod
    def _picture_facts(data: bytes) -> tuple[str, int, int]:
        return CommandResult.picture_facts(data)

    def begin_draft(self, conversation) -> AppDraft:
        with self._turns:
            turn = self._turns_of(conversation).turn
        return AppDraft(self.transcript_of(conversation),
                        on_final=lambda html: self._reply_final(conversation, turn, html))

    def reply_started(self, conversation) -> None:
        with self._turns:
            state = self._turns_of(conversation)
            state.replying += 1
            state.turn += 1
            state.final = None
            state.answers, state.asked_by = state.asked_by, None
        self.transcript_of(conversation).set_working(working_facts(Progress(phase=PHASE_WAITING)))

    def reply_finished(self, conversation) -> None:
        self.transcript_of(conversation).set_working(None)
        with self._turns:
            state = self._turns_of(conversation)
            state.replying = max(0, state.replying - 1)
            if state.replying:
                trace("App chat: a superseded reply is over, its successor's end is the one announced")
                return
            final, state.final = state.final, None
            answers = state.answers
        if final is None:
            trace("App chat: the reply ended without a bubble, nothing to announce")
        elif answers == "":
            trace("App chat: the reply's end is not pushed — its message named no phone")
        else:
            # The asking phone alone, so a reply read on one device does not ring the others;
            # every phone of the list's user for a turn the server started.
            self._push(conversation, KIND_ASSISTANT, plain_text(final), only=answers)

    def send_command_line(self, conversation, text: str) -> Any:
        return self.transcript_of(conversation).upsert(new_id(), KIND_COMMAND, text=text, state=STATE_RUNNING, detail="")

    def finish_command_line(self, conversation, ref, text: str, detail: str, result=None) -> None:
        # The contract carries no verdict, only CommandEcho.describe_completion's words.
        state = STATE_FAILED if detail.startswith("failed") else STATE_DONE
        self.transcript_of(conversation).upsert(ref, KIND_COMMAND, text=text, state=state, detail=detail,
                                                **self._keep_result(text, result))

    def _keep_result(self, command: str, result) -> dict:
        """What a command handed back for the model, as its item names it: `result`, the
        address of the text kept beside the log ("" for none), and `images`, its pictures.
        Nothing of it is in the item, so a long result costs the chat nothing until an app
        asks for it. Keeping it never costs the row its ending."""
        try:
            text, pictures = self._result_parts(result)
            images = [self._keep_picture(picture) for picture in pictures]
            address = self.transcript.add_media(self._result_file(text), "txt") if text else ""
        except Exception as e:
            error(f"App chat: the result of '{command}' could not be kept ({e!r}), its row ends without one")
            return {"result": "", "images": []}
        if address or images:
            info(f"App chat: kept the result of '{command}' ({len(text)} chars, {len(images)} picture(s))")
        else:
            trace(f"App chat: '{command}' handed nothing back, its row has no result")
        return {"result": address, "images": images}

    @staticmethod
    def _result_parts(result) -> tuple[str, list[bytes]]:
        return CommandResult.parts(result)

    @staticmethod
    def _result_file(text: str) -> bytes:
        return CommandResult.stored_text(text)

    def set_status_line(self, conversation, html: Optional[str]) -> None:
        if html:
            trace("App chat: a status line is not shown, the app's command echoes are lines of their own")

    def send_approval_prompt(self, conversation, token: str, title: str, details: str, card=None) -> Any:
        info(f"App chat [{conversation}]: showing approval prompt [{token[:8]}]: {title}")
        self._push_question(conversation, KIND_APPROVAL, APPROVAL_NEEDED, title)
        laid_out = {"card": card.as_dict()} if card is not None else {}
        return self.transcript_of(conversation).upsert(self._prompt_id(KIND_APPROVAL, token), KIND_APPROVAL,
                                                       token=token, title=title, details=details, outcome="",
                                                       **laid_out)

    def close_approval_prompt(self, conversation, prompt_ref, outcome_text: str) -> None:
        self._close_prompt(conversation, KIND_APPROVAL, prompt_ref, outcome_text)

    def asked_elsewhere(self, conversation, what: str, where: list[str]) -> None:
        """A household member's turn waits for the owner: said in their own list, where no
        prompt is shown."""
        line = ASKED_ELSEWHERE.get(what)
        if line is None:
            trace(f"App chat [{conversation}]: a question of an unknown kind ({what}) is with the owner, nothing said")
            return
        info(f"App chat [{conversation}]: the {what} is asked in {', '.join(where) or 'no chat'}, said in the asker's list")
        self.send_text(conversation, line.format(owner=escape(self.users.name_of(FIRST_OWNER)),
                                                 where=escape(", ".join(where)) or "their chats"))

    def send_secret_prompt(self, conversation, token: str, title: str, details: str) -> Any:
        info(f"App chat [{conversation}]: showing secret prompt [{token[:8]}]: {title}")
        self._push_question(conversation, KIND_SECRET, SECRET_NEEDED, title)
        return self.transcript_of(conversation).upsert(self._prompt_id(KIND_SECRET, token), KIND_SECRET,
                                                       token=token, title=title, details=details, outcome="")

    def close_secret_prompt(self, conversation, prompt_ref, outcome_text: str) -> None:
        self._close_prompt(conversation, KIND_SECRET, prompt_ref, outcome_text)

    @staticmethod
    def _prompt_id(kind: str, token: str) -> str:
        """One item per question: asked again under the same token, the prompt is updated in place."""
        return f"{kind}-{token}"

    def _close_prompt(self, conversation, kind: str, item_id: str, outcome_text: str) -> None:
        if self.transcript_of(conversation).amend(item_id, outcome=outcome_text or "Closed") is None:
            trace(f"App chat [{conversation}]: the {kind} prompt {item_id} is gone from the log, nothing to close")
