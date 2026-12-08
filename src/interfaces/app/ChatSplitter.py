"""The idle pass over one user's chats in the app: an LLM reads what they wrote since its last
run and says where one subject ends and the next begins, whether the first carries on the chat
before, and what each chat is called (`docs/plans/APP_CHATS_PLAN.md`).

It runs on the `smart` tier — the model the chat itself runs on, whatever the install chats
with — as a call of its own with a short prompt, not as a request of the assistant's. What
it reads is the stretch's blocks as plain text: the user's message or what Keep sent unasked,
and the reply, each cut short; no command, no result, no thinking. What it answers is JSON,
and `Chats.recut` takes from it only cuts at the blocks it was given and one-line titles; an
answer that is anything else is refused whole and the chats stand as the clock and the button
made them. Without the model — no key, a backend that is down — nothing happens, and the
stretch is read by a later run."""
import json
import re
import threading
from datetime import datetime
from typing import Optional

from assistant.Telemetry import Telemetry
from common.logging import error, info, trace
from interfaces.app.AppTransport import KIND_ASSISTANT, KIND_MEDIA, KIND_NOTICE, KIND_USER, said
from interfaces.app.Chats import BUTTON, TITLE_CHARS, Refused, Stale, Stretch
from interfaces.app.Transcript import Transcript

MAX_BLOCKS = 60         # the most one run reads; of a longer stretch, the last
CONTEXT_BLOCKS = 3      # of the chat in front, shown for the question whether it goes on
MESSAGE_CHARS = 400     # of a message, and of the reply to it
OUTCOMES = (CUT, REFUSED, STALE, FAILED, OFF) = ("cut", "refused", "stale", "failed", "off")

PROMPT = """You file one person's messages to Keep, their home assistant, into chats, the way a chat app lists conversations: a chat is one sitting on one matter.

You get the messages written since the last filing, numbered, each with its time and Keep's answer. "Keep, unasked" is a message Keep sent on its own. Before them may stand the end of the chat they followed.

A long pause or a new matter starts a chat. A follow-up on the same matter does not, even after a pause, and a few short exchanges in one sitting are one chat. A message marked "started by hand" begins a chat whatever it says.

Answer with JSON and nothing else:
{"continues": true or false, "chats": [{"first": 1, "title": "..."}]}
"continues": message 1 carries on the chat that stands before the messages; false when none does.
"chats": every chat in order. "first" is the number of its first message — the first chat's is 1. "title" is its matter in two to five words, in the language of the messages, without a full stop."""


class ChatSplitter:
    """Runs the idle pass: the blocks as text, the call, the answer checked and handed to `Chats`."""

    def __init__(self, llm=None):
        self._llm = llm                     # None: the smart tier's, made when first needed
        self._running = threading.Lock()    # one pass at a time, whoever's list it reads

    def run(self, transcript: Transcript, name: str) -> Optional[str]:
        """One pass over *name*'s list: one of `OUTCOMES`, or None when the user wrote
        nothing that no pass has read."""
        with self._running:
            stretch = transcript.chats.stretch(MAX_BLOCKS)
            if stretch is None:
                trace(f"App chats pass [{name}]: nothing of theirs to read")
                return None
            outcome, began = self._read(transcript, stretch, name)
            Telemetry.get_instance().app_chats_pass(outcome, len(stretch.blocks), began)
            return outcome

    def _read(self, transcript: Transcript, stretch: Stretch, name: str) -> tuple[str, int]:
        llm = self._model()
        if llm is None:
            return OFF, 0
        first = stretch.blocks[0]["order"]
        items = transcript.between(stretch.front["start"] if stretch.front else first, stretch.end)
        numbered = [block["order"] for block in stretch.blocks]
        text = self._text(stretch, items, name)
        info(f"App chats pass [{name}]: reading {len(numbered)} block(s) ({len(text)} chars) on {llm.name()}")
        try:
            reply = llm.think(PROMPT, text)
        except Exception as e:
            error(f"App chats pass [{name}]: the model gave no answer: {e!r}")
            return FAILED, 0
        try:
            continues, chats = self._answer(reply, numbered)
            began = transcript.chats.recut(stretch, chats, continues, [(item["order"], item["at"]) for item in items])
        except Refused as e:
            info(f"App chats pass [{name}]: the answer is not taken — {e}. The chats stand as they are. "
                 f"It began: {reply.strip()[:200]!r}")
            return REFUSED, 0
        except Stale:
            info(f"App chats pass [{name}]: the chats changed while the model read them, the answer is dropped")
            return STALE, 0
        return CUT, began

    def _model(self):
        if self._llm is None:
            from assistant.llm import create_llm, parse_llm_config     # the tree of backends, only once a pass runs
            llm = create_llm(*parse_llm_config('smart'))
            missing = llm.missing_api_key()
            if missing:
                info(f"App chats pass: no {missing}, the chats keep the cuts of the clock and the button")
                return None
            llm.initialize()
            self._llm = llm
        return self._llm

    # --- what the model reads -------------------------------------------------------------------

    def _text(self, stretch: Stretch, items: list[dict], name: str) -> str:
        first = stretch.blocks[0]["order"]
        parts = []
        if stretch.front is not None:
            context = stretch.context[-CONTEXT_BLOCKS:]
            title = f' "{stretch.front["title"]}"' if stretch.front["title"] else ""
            parts.append(f"The chat before{title} ended with:")
            parts += [self._block(block, self._end(context, index, first), items, name)
                      for index, block in enumerate(context)]
            parts.append("The messages:")
        for index, block in enumerate(stretch.blocks):
            origin = stretch.starts.get(block["order"])
            mark = " (started by hand)" if origin == BUTTON else ""
            parts.append(f"{index + 1}.{mark} " + self._block(block, self._end(stretch.blocks, index, stretch.end),
                                                             items, name))
        return "\n\n".join(parts)

    @staticmethod
    def _end(blocks: list[dict], index: int, last: int) -> int:
        return blocks[index + 1]["order"] if index + 1 < len(blocks) else last

    @staticmethod
    def _block(block: dict, end: int, items: list[dict], name: str) -> str:
        """A block as text: its time, who opened it with what, and what Keep answered."""
        own = [item for item in items if block["order"] <= item["order"] < end]
        opening = next((item for item in own if item["order"] == block["order"]), None)
        lines = [datetime.fromtimestamp(block["at"]).strftime("%a %d %b %H:%M")]
        if opening is not None:
            pictures = len(opening.get("images") or []) if opening["kind"] == KIND_USER else int(opening["kind"] == KIND_MEDIA)
            words = " ".join(filter(None, [f"[{pictures} picture(s)]" if pictures else "", _cut(said(opening))]))
            lines.append(f"{name if block['user'] else 'Keep, unasked'}: {words or '[nothing in words]'}")
        answer = " ".join(said(item) for item in own
                          if item is not opening and item["kind"] in (KIND_ASSISTANT, KIND_NOTICE, KIND_MEDIA)).strip()
        if answer:
            lines.append(f"Keep: {_cut(answer)}")
        return "\n".join(lines)

    # --- what it answers ------------------------------------------------------------------------

    @staticmethod
    def _answer(reply: str, numbered: list[int]) -> tuple[bool, list[tuple[int, str]]]:
        """The model's reply as `Chats.recut` takes it: whether the first chat carries on the
        one in front, and each chat's first block (its order) and title. `Refused` for a
        reply that is not the JSON asked for."""
        found = re.search(r"\{.*\}", reply or "", re.S)
        try:
            answer = json.loads(found.group(0)) if found else None
        except ValueError:
            answer = None
        if not isinstance(answer, dict) or not isinstance(answer.get("chats"), list):
            raise Refused("it is not the JSON asked for")
        chats = []
        for chat in answer["chats"]:
            number, title = (chat.get("first"), chat.get("title")) if isinstance(chat, dict) else (None, None)
            if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= len(numbered):
                raise Refused("a chat starts at a message it was not given")
            title = title.strip() if isinstance(title, str) else ""
            if not title or "\n" in title:
                raise Refused("a title is not one line of words")
            if len(title) > TITLE_CHARS:
                title = title[:TITLE_CHARS - 1].rstrip() + "…"
            chats.append((numbered[number - 1], title))
        return answer.get("continues") is True, chats


def _cut(words: str) -> str:
    words = " ".join(words.split())
    return words if len(words) <= MESSAGE_CHARS else words[:MESSAGE_CHARS] + "…"
