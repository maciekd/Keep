"""A talk of the Recent activity over the rows the dialog history really writes for a spoken
request — the clock's note in front of the query, the reply's rounds, what a command handed
back between two — and read back by the reader a server builds for itself."""
import time
from unittest.mock import patch

import pytest

from assistant.ActivityView import VOICE, ActivityView
from assistant.agents.AutonomousActionManager import AutonomousActionManager
from assistant.ChannelProfile import SOURCE_APP, SOURCE_VOICE
from assistant.prompt.MessageHistory import MessageHistory
from tests.unit.assistant.activity_fakes import KINDS, MINUTE, NOW, own_timeline

pytestmark = pytest.mark.unit


@pytest.fixture
def history(tmp_path, monkeypatch):
    """The dialog history over a database of the test's own, on a clock that `spoken` sets to
    each request and that moves on with every reading as a real one does: the history dates a
    reply by it."""
    own_timeline(tmp_path, monkeypatch)
    clock = [NOW]

    def tick() -> float:
        clock[0] += 0.5
        return clock[0]

    monkeypatch.setattr(time, "time", tick)
    with patch.object(MessageHistory, "_load_history"):
        history = MessageHistory()
    history.clock = clock
    return history


@pytest.fixture
def view():
    return ActivityView(kinds=lambda: KINDS)


def spoken(history, minutes_ago: float, words: str, *rounds: str, who: str = "marcus", place: str = "Kitchen",
           source: str = SOURCE_VOICE) -> float:
    """A request as `RequestProcessor` stores one: the note and the query with the first round's
    reply, then each further round behind what the commands of the round before handed back.
    The rounds are stored within seconds of the moment the request was sent."""
    at = NOW - minutes_ago * MINUTE
    history.clock[0] = at
    first, *more = rounds
    history.add_exchange(who, words, first, source=source, location=place, timestamp=at,
                         note="[It is 18:42 on a Tuesday]")
    for reply in more:
        history.add_command_result("result: 21.5")
        history.add_exchange(None, None, reply)
    return at


def checked(history, *rounds: str):
    """An autonomous check as `AutonomousActionManager` stores one, seconds after the last
    request: its opening row, then each round's reply behind the note of the round before."""
    history.add_command_result(AutonomousActionManager._opening_note(None, None))
    first, *more = rounds
    history.add_exchange(None, None, first)
    for reply in more:
        history.add_command_result(AutonomousActionManager._round_note(["get_news()"]))
        history.add_exchange(None, None, reply)


def opened(view) -> dict:
    (row,) = view.page(kind=VOICE)["rows"]
    return view.detail(row["id"])


def shown(items: list[dict]) -> list[tuple[str, str]]:
    return [(item["kind"], item.get("text") or item.get("html")) for item in items]


class TestATalkTheHistoryWrote:
    def test_a_request_of_two_rounds_opens_as_what_was_said_the_command_and_both_things_keep_said(self, history, view):
        spoken(history, 5, "Is there a ferry strike?", 'One moment.\ngoogle("ferry strike")', "The ferries run again.")
        items = opened(view)["items"]
        assert [item["kind"] for item in items] == ["user", "assistant", "command", "assistant"]
        assert shown(items)[0] == ("user", "Is there a ferry strike?")
        assert [text for kind, text in shown(items) if kind == "assistant"] == ["One moment.", "The ferries run again."]
        assert "ferry strike" in items[2]["text"]

    def test_the_clocks_note_and_a_commands_result_are_no_part_of_the_talk(self, history, view):
        spoken(history, 5, "How warm is the cabin?", 'get_temperature("Cabin")', "Twenty-one and a half.")
        told = " ".join(text for _, text in shown(opened(view)["items"]))
        assert "18:42" not in told and "result:" not in told and "21.5" not in told

    def test_the_note_in_front_of_the_next_turn_is_no_row_and_parts_no_talk(self, history, view):
        spoken(history, 6, "Is the sauna on?", "It is.")
        spoken(history, 5, "Turn it off", "Done.")
        (row,) = view.page()["rows"]
        assert row["title"] == "Is the sauna on?"
        assert shown(view.detail(row["id"])["items"]) == [("user", "Is the sauna on?"), ("assistant", "It is."),
                                                          ("user", "Turn it off"), ("assistant", "Done.")]

    def test_what_was_typed_in_the_app_right_after_is_none_of_the_talk(self, history, view):
        spoken(history, 6, "Is the sauna on?", "It is.")
        spoken(history, 5.9, "and the pool?", 'get_temperature("Pool")', "The pool is off.", source=SOURCE_APP, place=None)
        assert shown(opened(view)["items"]) == [("user", "Is the sauna on?"), ("assistant", "It is.")]

    def test_what_a_check_did_right_after_is_none_of_what_keep_said(self, history, view):
        spoken(history, 6, "Is the sauna on?", 'get_temperature("Sauna")', "It is.")
        alone = shown(opened(view)["items"])
        checked(history, 'post_message("owner", "The ferry is late.")', "The ferry was said.")
        assert shown(opened(view)["items"]) == alone

    def test_a_check_right_after_a_talk_does_not_make_it_a_misfire(self, history, view):
        spoken(history, 6, "Is the sauna on?", "It is.")
        checked(history, 'false_positive("nothing new")')
        assert [row["title"] for row in view.page(kind=VOICE)["rows"]] == ["Is the sauna on?"]

    def test_the_row_says_who_spoke_and_where_the_history_put_them(self, history, view):
        spoken(history, 6, "Is the sauna on?", "It is.", who="charlotte", place="Sauna")
        spoken(history, 5, "Turn it off", "Done.", who="marcus", place="Sauna")
        (row,) = view.page(kind=VOICE)["rows"]
        assert row["text"].split(" · ") == ["Charlotte, Marcus", "Sauna"]

    def test_a_talk_named_with_a_reach_newer_than_itself_opens_as_nothing(self, history, view):
        spoken(history, 6, "Is the sauna on?", "It is.")
        (row,) = view.page(kind=VOICE)["rows"]
        newest = row["id"].split(".")[1]
        assert view.detail(row["id"]) is not None
        assert view.detail(f"v.{newest}.{int((NOW + 3600) * 1000)}") is None
