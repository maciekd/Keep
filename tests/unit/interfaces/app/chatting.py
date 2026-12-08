"""What the tests of the app's chats share: a clock, a model that answers by a script, and a
turn written into a list the way the chat layer writes one."""
import json

from interfaces.app.AppTransport import CONVERSATION, AppTransport
from interfaces.app.Transcript import new_id
from interfaces.chat.ChatTypes import PHASE_THINKING, Progress


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class ScriptedLLM:
    """The idle pass's model: each call is answered by the next of *replies* — a text, an
    exception to raise, or a callable that is run while the pass waits for its answer."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.read = []      # what each call was given to read

    def name(self) -> str:
        return "scripted"

    def think(self, system_message: str, user_message: str) -> str:
        self.read.append(user_message)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply() if callable(reply) else reply


def answer(*chats, continues: bool = False) -> str:
    """The pass's answer as the model writes it: each chat the number of its first message and its title."""
    return json.dumps({"continues": continues, "chats": [{"first": first, "title": title} for first, title in chats]})


def turn(transport: AppTransport, text: str, reply: str = "Done.", conversation: str = CONVERSATION,
         thinking: str = "", command: str = "", result: str = "") -> str:
    """A message of the user's and the reply to it, as the chat layer renders one: the reply's
    items arrive while a reply is being written. Returns the message's id."""
    message = transport.transcript_of(conversation).upsert(new_id(), "user", text=text, images=[])
    transport.reply_started(conversation)
    draft = transport.begin_draft(conversation)
    if thinking:
        draft.show_progress(Progress(phase=PHASE_THINKING, thinking_text=thinking))
    if command:
        ref = transport.send_command_line(conversation, command)
        transport.finish_command_line(conversation, ref, command, "done after 1s", result)
    draft.finalize(reply)
    transport.reply_finished(conversation)
    return message


def chats_of(transport: AppTransport, conversation: str = CONVERSATION) -> list[dict]:
    """A list's chats, oldest first."""
    return transport.transcript_of(conversation).chats.before()[0][::-1]


def items_of(transport: AppTransport, chat: dict, conversation: str = CONVERSATION) -> list[dict]:
    return transport.transcript_of(conversation).chat(chat["id"])["items"]
