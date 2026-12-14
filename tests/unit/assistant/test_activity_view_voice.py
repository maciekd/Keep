"""What was said to Keep aloud, in the timeline of `assistant/ActivityView`: which spoken turns of
the dialog history are one row, what the row says, and what it opens as."""
import pytest

from assistant import ActivityView as view_module
from assistant.ActivityView import MESSAGE, VOICE, ActivityView
from assistant.commands.StoredReplyReader import StoredReplyReader
from tests.unit.assistant.activity_fakes import KINDS, MINUTE, NOW, message, own_timeline, row, said

pytestmark = pytest.mark.unit

MISFIRE = "false_positive()"
READER = []     # one for the module: it is built over every command there is


@pytest.fixture(autouse=True)
def timeline(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)
    monkeypatch.setattr(view_module, "mask_for_display", lambda text: text.replace("hunter2", "••••"))


class Reader:
    """The real reader of stored replies, built when a test first opens a talk."""

    def read(self, reply: str):
        if not READER:
            READER.append(StoredReplyReader())
        return READER[0].read(reply)


@pytest.fixture
def view():
    return ActivityView(kinds=lambda: KINDS, reader=Reader())


def kinds(opened: dict) -> list[str]:
    return [item["kind"] for item in opened["items"]]


def opened_talk(view) -> dict:
    (found,) = view.page(kind=VOICE)["rows"]
    return view.detail(found["id"])


class TestATalkIsARow:
    def test_the_turns_said_one_after_another_are_one_row_called_by_what_it_began_with(self, view):
        said(30, "How warm is it in the cabin?", "Twenty-one degrees.")
        said(29, "And outside?", "Minus five.")
        newest = said(28, "Thanks", "Any time.")
        (found,) = view.page()["rows"]
        assert (found["kind"], found["title"], found["count"], found["at"]) == (VOICE, "How warm is it in the cabin?", 3, newest)

    def test_who_spoke_and_where_stand_under_it_in_the_order_they_first_spoke(self, view):
        said(30, "Is the sauna on?", "It is.", who="charlotte", place="Kitchen")
        said(29, "Turn it off then", "Done.", who="marcus", place="Kitchen")
        said(28, "No, leave it", "Left on.", who="charlotte", place="Kitchen")
        (found,) = view.page()["rows"]
        assert found["text"].split(" · ") == ["Charlotte, Marcus", "Kitchen"]

    def test_a_voice_the_server_did_not_know_is_given_no_name(self, view):
        said(30, "Is the sauna on?", "It is.", who="user", place="Kitchen")
        (found,) = view.page()["rows"]
        assert found["text"] == "Kitchen"

    def test_what_was_said_in_another_room_is_another_row(self, view):
        said(30, "Is the sauna on?", "It is.", place="Kitchen")
        said(29, "Play some jazz", "Playing.", place="Hallway")
        assert [found["count"] for found in view.page()["rows"]] == [1, 1]

    def test_something_between_two_turns_keeps_them_two_rows(self, view):
        said(30, "Is the sauna on?", "It is.")
        message(29, "Alice", "Marcus", "are you coming?")
        said(28, "Turn it off", "Done.")
        assert [found["kind"] for found in view.page()["rows"]] == [VOICE, MESSAGE, VOICE]

    def test_what_is_said_after_a_long_quiet_is_another_talk(self, view, monkeypatch):
        monkeypatch.setattr(view_module, "TALK_QUIET", 5 * MINUTE)
        said(30, "Is the sauna on?", "It is.")
        said(26, "Turn it off", "Done.")
        said(20, "Play some jazz", "Playing.")
        assert [(found["title"], found["count"]) for found in view.page()["rows"]] == [("Play some jazz", 1), ("Is the sauna on?", 2)]

    def test_a_wake_words_misfire_is_no_row(self, view):
        said(30, "and then he said to her", MISFIRE)
        assert view.page()["rows"] == []

    def test_a_misfire_does_not_part_the_talk_around_it(self, view):
        said(30, "Is the sauna on?", "It is.")
        said(29, "mm", MISFIRE)
        said(28, "Turn it off", "Done.")
        (found,) = view.page()["rows"]
        assert found["count"] == 2

    def test_a_turn_typed_in_a_chat_is_no_row(self, view):
        said(30, "Is the sauna on?", "It is.", source="App")
        assert view.page()["rows"] == []

    def test_the_voice_filter_holds_the_talks_alone_and_another_filter_none_of_them(self, view):
        said(30, "Is the sauna on?", "It is.")
        message(29, "Alice", "Marcus", "are you coming?")
        row(28, "Indigo", "Charlotte got home.")
        assert [found["kind"] for found in view.page(kind=VOICE)["rows"]] == [VOICE]
        assert VOICE not in [found["kind"] for kind in ("message", "home", "system", "check") for found in view.page(kind=kind)["rows"]]

    def test_a_talk_is_among_the_rows_under_the_cube(self, view):
        said(30, "Is the sauna on?", "It is.")
        assert [found["kind"] for found in view.snapshot()["rows"]] == [VOICE]

    def test_a_vault_value_said_aloud_is_masked_in_the_row(self, view):
        said(30, "The code is hunter2", "Noted.")
        (found,) = view.page()["rows"]
        assert "hunter2" not in found["title"] and "••••" in found["title"]

    def test_the_talks_are_paged_with_the_rest_of_the_timeline(self, view, monkeypatch):
        monkeypatch.setattr(view_module, "READ_TURNS", 2)
        for minutes_ago in (50, 40, 30, 20, 10):
            said(minutes_ago, f"Turn {minutes_ago}", "Done.")
            message(minutes_ago - 1, "Alice", "Marcus", f"after {minutes_ago}")
        found, cursor = [], None
        while True:
            page = view.page(before=cursor, limit=3)
            found += page["rows"]
            cursor = page["next"]
            if cursor is None:
                break
        assert [each["title"] for each in found if each["kind"] == VOICE] == [f"Turn {n}" for n in (10, 20, 30, 40, 50)]
        assert len({each["id"] for each in found}) == len(found) == 10


class TestATalkOpened:
    def test_it_opens_as_what_was_said_and_what_keep_answered_oldest_first(self, view):
        first = said(30, "How warm is it in the cabin?", "Twenty-one degrees.")
        said(29, "And outside?", "Minus five.")
        opened = opened_talk(view)
        assert kinds(opened) == ["user", "assistant", "user", "assistant"]
        assert [item.get("text") or item["html"] for item in opened["items"]] == [
            "How warm is it in the cabin?", "Twenty-one degrees.", "And outside?", "Minus five."]
        assert opened["items"][0]["at"] == first and opened["items"][1]["final"] is True

    def test_a_command_the_reply_ran_is_a_row_of_its_own_before_what_keep_said_next(self, view):
        said(30, "Is there a ferry strike?", 'google("ferry strike")', "The ferries run again.")
        opened = opened_talk(view)
        assert kinds(opened) == ["user", "command", "assistant"]
        command = opened["items"][1]
        assert "ferry strike" in command["text"] and "google(" not in command["text"]
        assert command["state"] == "done" and not command["result"]

    def test_a_call_is_never_part_of_what_keep_said(self, view):
        said(30, "Is there a ferry strike?", 'One moment.\ngoogle("ferry strike")', "The ferries run again.")
        said_by_keep = [item["html"] for item in opened_talk(view)["items"] if item["kind"] == "assistant"]
        assert said_by_keep == ["One moment.", "The ferries run again."]

    def test_what_only_the_voice_reads_is_not_in_the_reply(self, view):
        said(30, "Tell me a joke", "[laughs] A ferry walks into a bar. [sighs]")
        (reply,) = [item["html"] for item in opened_talk(view)["items"] if item["kind"] == "assistant"]
        assert reply == "A ferry walks into a bar."

    def test_what_was_said_is_escaped_and_masked(self, view):
        said(30, "Read it back", "The code is <b>hunter2</b>.")
        (reply,) = [item["html"] for item in opened_talk(view)["items"] if item["kind"] == "assistant"]
        assert "hunter2" not in reply and "<b>" not in reply and "&lt;b&gt;" in reply

    def test_a_misfire_among_the_turns_is_not_in_the_talk(self, view):
        said(30, "Is the sauna on?", "It is.")
        said(29, "mm", MISFIRE)
        said(28, "Turn it off", "Done.")
        assert [item["text"] for item in opened_talk(view)["items"] if item["kind"] == "user"] == ["Is the sauna on?", "Turn it off"]

    def test_the_reply_to_what_was_typed_next_is_not_the_talks(self, view):
        said(30, "Is the sauna on?", "It is.")
        said(29.9, "and the pool?", "The pool is off.", source="App")
        assert [item["html"] for item in opened_talk(view)["items"] if item["kind"] == "assistant"] == ["It is."]

    def test_what_keep_wrote_long_after_a_turn_is_not_its_reply(self, view):
        at = said(30, "Is the sauna on?")
        view_module.FloxyDatabase.get_instance().add_history_entry("assistant", "The parcel has arrived.", at + 20 * MINUTE)
        assert kinds(opened_talk(view)) == ["user"]

    def test_it_is_called_by_who_spoke_and_where(self, view):
        said(30, "Is the sauna on?", "It is.", who="charlotte", place="Kitchen")
        assert opened_talk(view)["title"].split(" · ") == ["Charlotte", "Kitchen"]

    def test_a_talk_of_no_known_voice_and_no_room_still_has_a_title(self, view):
        said(30, "Is the sauna on?", "It is.", who="user")
        assert opened_talk(view)["title"]

    def test_only_the_turns_of_the_row_are_opened(self, view):
        said(40, "Is the sauna on?", "It is.")
        message(35, "Alice", "Marcus", "are you coming?")
        said(30, "Turn it off", "Done.")
        newest, _, oldest = view.page()["rows"]
        assert [item["text"] for item in view.detail(newest["id"])["items"] if item["kind"] == "user"] == ["Turn it off"]
        assert [item["text"] for item in view.detail(oldest["id"])["items"] if item["kind"] == "user"] == ["Is the sauna on?"]

    @pytest.mark.parametrize("row_id", ["v.999.1", "v.x.1", "v.1", f"v.1.{int(NOW * 1000)}x"])
    def test_a_talk_that_is_not_there_opens_as_nothing(self, view, row_id):
        said(30, "Is the sauna on?", "It is.")
        assert view.detail(row_id) is None
