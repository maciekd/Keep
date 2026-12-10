"""The timeline a screen shows of what went on without the user (`assistant/ActivityView`): which
rows of the history and which checks become one row, what the few rows under the app's cube
are, how the whole is paged, and what a row opens as."""
import pytest

from assistant import ActivityView as view_module
from assistant.ActivityView import CHECK, HOME, MESSAGE, SECTION_ROWS, SYSTEM, ActivityView, headline
from assistant.agents import CheckRecord as records
from tests.unit.assistant.activity_fakes import KINDS, check, message, own_timeline, row, sent

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def timeline(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)
    monkeypatch.setattr(view_module, "mask_for_display", lambda text: text.replace("hunter2", "••••"))


@pytest.fixture
def view():
    return ActivityView(kinds=lambda: KINDS)


def titles(rows: list[dict]) -> list[str]:
    return [found["title"] for found in rows]


WORKED = [("Loading the mail.", [("search_email", "Searching mail", None, "2 mails")]),
          ("The parcel was delivered on Wednesday at 17:32. It needs no push.", [("delete_watch", "Deleting the item", None, None)])]


class TestRows:
    def test_messages_of_one_sender_to_one_chat_in_a_row_are_one_row(self, view):
        message(30, "Alice", "Marcus", "one")
        message(29, "Alice", "Marcus", "two")
        newest = message(28, "Alice", "Marcus", "three")
        (found,) = view.page()["rows"]
        assert (found["kind"], found["source"], found["title"], found["text"], found["count"]) == (
            MESSAGE, "iMessage", "Alice → Marcus", "three", 3)
        assert found["at"] == newest

    def test_another_sender_or_another_chat_is_another_row(self, view):
        message(30, "Alice", "Marcus", "one")
        message(29, "Bob", "Marcus", "two")
        message(28, "Bob", "The Cabin", "three")
        assert titles(view.page()["rows"]) == ["Bob → The Cabin", "Bob → Marcus", "Alice → Marcus"]

    def test_something_between_two_messages_keeps_them_two_rows(self, view):
        message(30, "Alice", "Marcus", "one")
        row(29, "Indigo", "Charlotte got home.")
        message(28, "Alice", "Marcus", "two")
        assert [found["count"] for found in view.page()["rows"]] == [1, 1, 1]

    def test_what_the_owner_and_somebody_wrote_each_other_is_one_row_named_both_ways(self, view):
        newest = message(28, "Alice", "Marcus", "see you there")
        sent(29, "Alice", "on my way")
        message(30, "Alice", "Marcus", "are you coming?")
        (found,) = view.page()["rows"]
        assert (found["kind"], found["title"], found["text"], found["count"]) == (
            MESSAGE, "Marcus ←→ Alice", "see you there", 3)
        assert found["at"] == newest

    def test_an_exchange_opens_as_its_messages_each_under_who_wrote_it(self, view):
        message(30, "Alice", "Marcus", "are you coming?")
        sent(29, "Alice", "on my way")
        (found,) = view.page()["rows"]
        opened = view.detail(found["id"])
        assert opened["title"] == "Marcus ←→ Alice"
        assert [(item["title"], item["html"]) for item in opened["items"]] == [
            ("iMessage · Alice → Marcus", "are you coming?"), ("iMessage · Marcus → Alice", "on my way")]

    def test_messages_only_the_owner_sent_keep_the_one_way_arrow(self, view):
        sent(30, "Alice", "leaving now")
        sent(29, "Alice", "on my way")
        (found,) = view.page()["rows"]
        assert (found["title"], found["count"]) == ("Marcus → Alice", 2)

    def test_in_a_group_the_owners_messages_are_a_row_beside_each_other_senders(self, view):
        message(30, "Bob", "The Cabin", "who brings the wine?")
        sent(29, "The Cabin", "I do")
        assert titles(view.page()["rows"]) == ["Marcus → The Cabin", "Bob → The Cabin"]

    def test_the_same_person_in_another_app_is_another_row(self, view):
        message(30, "Alice", "Marcus", "one")
        sent(29, "Alice", "two", source="Telegram")
        assert titles(view.page()["rows"]) == ["Marcus → Alice", "Alice → Marcus"]

    def test_a_described_photo_is_named_by_its_short_description(self, view):
        message(5, "Frances", "Marcus", "Image description: [A notice board] A long account of a corridor and a board.")
        (found,) = view.page()["rows"]
        assert "A notice board" in found["text"] and "corridor" not in found["text"]

    @pytest.mark.parametrize("body, said, unsaid", [
        ("[Photo]\nText message: look at this", "look at this", "Text message"),
        ("[Video]", "Video", "["),
        ("Image description: [A notice board] A corridor.\nText message: found it", "found it", "corridor"),
        ("\ufffc", "Attachment", "\ufffc"),
        ("\ufffd", "Attachment", "\ufffd"),
        ("\ufffc see the file", "see the file", "\ufffc"),
    ])
    def test_a_file_a_message_carried_is_a_word_and_what_was_said_with_it_comes_first(self, view, body, said, unsaid):
        message(5, "Frances", "Marcus", body)
        (found,) = view.page()["rows"]
        assert said in found["text"] and unsaid not in found["text"]

    def test_the_events_of_one_source_fold_and_the_row_says_the_newest(self, view):
        row(10, "Indigo", "Charlotte got home.")
        row(9, "Indigo", "Turning on TV mode.")
        (found,) = view.page()["rows"]
        assert (found["kind"], found["title"], found["count"]) == (HOME, "Turning on TV mode.", 2)

    def test_a_row_of_no_feed_is_the_systems(self, view):
        row(10, "server", "Server restart: update initiated\nPulled 3 commits")
        (found,) = view.page()["rows"]
        assert (found["kind"], found["title"], found["text"]) == (SYSTEM, "Server restart: update initiated", "Pulled 3 commits")

    def test_checks_that_found_nothing_fold_and_one_that_worked_stands_alone(self, view):
        check(50, rounds=[("All quiet.", [])])
        check(40, rounds=[("Still quiet.", [])])
        worked = check(30, records.WATCH, ["parcel", "tickets"], WORKED)
        check(20, rounds=[("Quiet again.", [])])
        rows = view.page()["rows"]
        assert [(found["kind"], found["count"]) for found in rows] == [(CHECK, 1), (CHECK, 1), (CHECK, 2)]
        assert rows[1]["id"] == f"c.{worked.id}"

    def test_a_check_is_titled_by_where_its_thinking_ended_up(self, view):
        check(30, records.WATCH, ["parcel", "tickets"], WORKED)
        (found,) = view.page()["rows"]
        assert found["title"] == "The parcel was delivered on Wednesday at 17:32."
        assert "2 watch items" in found["text"] and "2 commands" in found["text"]

    def test_a_check_without_thinking_is_titled_by_what_it_ran(self, view):
        check(30, rounds=[("", [("search_email", "Searching mail", None, "2 mails"), ("open_url", "Reading a page", None, "text")])])
        (found,) = view.page()["rows"]
        assert found["title"].startswith("Searching mail") and "1 more" in found["title"]

    def test_a_check_that_wrote_to_somebody_says_so(self, view):
        check(30, rounds=[("Telling Marcus.", [("post_message", "Writing to owner", "Hello", None)])])
        assert "sent a message" in view.page()["rows"][0]["text"]

    def test_a_check_that_still_runs_is_running(self, view):
        check(1, rounds=[("Looking at the calendar.", [])], running=True)
        (found,) = view.page()["rows"]
        assert found["state"] == "running" and found["title"] == "Looking at the calendar."

    def test_a_vault_value_is_masked_in_a_row(self, view):
        message(5, "Alice", "Marcus", "the code is hunter2")
        check(4, rounds=[("The code hunter2 works.", [("open_url", "Reading", None, "text")])])
        for found in view.page()["rows"]:
            assert "hunter2" not in found["title"] + found["text"]


class TestHeadline:
    def test_a_decimal_point_ends_no_sentence(self):
        assert headline("It costs 17.32 in all. More follows.") == "It costs 17.32 in all."

    def test_a_long_sentence_is_cut_at_a_word(self):
        cut = headline("word " * 100)
        assert len(cut) <= view_module.HEADLINE_CHARS + 1 and cut.endswith("word…")


class TestUnderTheCube:
    def test_it_is_the_newest_rows_and_says_there_are_more(self, view):
        for minute in range(SECTION_ROWS + 2):
            message(60 - minute, f"Sender {minute}", "Marcus", "hello")
        found = view.snapshot()
        assert titles(found["rows"]) == [f"Sender {minute} → Marcus" for minute in range(SECTION_ROWS + 1, 1, -1)]
        assert found["more"] is True

    def test_what_a_server_writes_as_it_comes_and_goes_is_not_there(self, view):
        row(10, "startup", "Server started up successfully.")
        row(9, "voice", "Voice is ready.")
        message(8, "Alice", "Marcus", "hello")
        row(7, "shutdown", "Server is shutting down.")
        assert titles(view.snapshot()["rows"]) == ["Alice → Marcus"]
        assert len(view.page()["rows"]) == 4

    def test_the_last_check_that_did_something_keeps_a_row_under_newer_messages(self, view):
        worked = check(120, records.WATCH, ["parcel"], WORKED)
        for minute in range(SECTION_ROWS + 3):
            message(60 - minute, f"Sender {minute}", "Marcus", "hello")
        rows = view.snapshot()["rows"]
        assert len(rows) == SECTION_ROWS and rows[-1]["id"] == f"c.{worked.id}"

    def test_a_check_that_found_nothing_is_given_no_such_row(self, view):
        check(120, rounds=[("All quiet.", [])])
        for minute in range(SECTION_ROWS + 3):
            message(60 - minute, f"Sender {minute}", "Marcus", "hello")
        assert all(found["kind"] == MESSAGE for found in view.snapshot()["rows"])


class TestPages:
    def test_the_pages_hold_every_row_once_in_order(self, view):
        for minute in range(7):
            message(60 - minute, f"Sender {minute}", "Marcus", "hello")
        first = view.page(limit=3)
        second = view.page(before=first["next"], limit=3)
        third = view.page(before=second["next"], limit=3)
        assert titles(first["rows"] + second["rows"] + third["rows"]) == [f"Sender {minute} → Marcus" for minute in range(6, -1, -1)]
        assert third["next"] is None

    def test_a_timeline_longer_than_one_reading_is_read_to_its_end(self, view, monkeypatch):
        monkeypatch.setattr(view_module, "READ_ROWS", 4)
        for minute in range(11):
            message(60 - minute, f"Sender {minute}", "Marcus", "hello")
        seen, cursor = [], None
        for _ in range(11):
            found = view.page(before=cursor, limit=3)
            seen += titles(found["rows"])
            cursor = found["next"]
            if cursor is None:
                break
        assert seen == [f"Sender {minute} → Marcus" for minute in range(10, -1, -1)]

    def test_a_kind_asked_for_folds_across_what_it_leaves_out(self, view):
        message(30, "Alice", "Marcus", "one")
        row(29, "Indigo", "Charlotte got home.")
        check(28, rounds=[("All quiet.", [])])
        message(27, "Alice", "Marcus", "two")
        (found,) = view.page(kind=MESSAGE)["rows"]
        assert found["count"] == 2
        assert [found["kind"] for found in view.page(kind=CHECK)["rows"]] == [CHECK]
        assert [found["kind"] for found in view.page(kind=HOME)["rows"]] == [HOME]

    def test_the_system_filter_holds_what_is_neither_a_message_nor_the_homes(self, view):
        row(30, "server", "Server restart")
        row(29, "Photos", "New photo taken")
        message(28, "Alice", "Marcus", "hello")
        row(27, "Indigo", "Charlotte got home.")
        assert titles(view.page(kind=SYSTEM)["rows"]) == ["New photo taken", "Server restart"]


class TestARowOpened:
    def test_a_run_of_messages_opens_as_its_messages_oldest_first(self, view):
        message(30, "Alice", "Marcus", "one")
        message(29, "Bob", "Marcus", "not hers")
        message(28, "Alice", "Marcus", "two\nlines")
        message(27, "Alice", "Marcus", "three")
        opened = view.detail(view.page()["rows"][0]["id"])
        assert opened["title"] == "Alice → Marcus"
        assert [item["html"] for item in opened["items"]] == ["two<br>lines", "three"]
        assert all(item["kind"] == "notice" and "iMessage" in item["title"] for item in opened["items"])

    def test_a_message_that_was_a_file_alone_opens_as_a_word_for_it(self, view):
        message(5, "Alice", "Marcus", "\ufffc")
        (item,) = view.detail(view.page()["rows"][0]["id"])["items"]
        assert item["html"] == view.page()["rows"][0]["text"]

    def test_a_rows_text_is_escaped_and_masked(self, view):
        message(5, "Alice", "Marcus", "<b>hunter2</b>")
        (item,) = view.detail(view.page()["rows"][0]["id"])["items"]
        assert "<b>" not in item["html"] and "hunter2" not in item["html"]

    def test_a_check_opens_as_its_rounds(self, view):
        record = check(30, records.WATCH, ["parcel", "tickets"], [
            ("Loading the mail.", [("search_email", "Searching mail", None, "2 mails")]),
            ("Delivered. Telling Marcus.", [("post_message", "Writing to owner", "<b>Delivered</b>", None)])])
        opened = view.detail(f"c.{record.id}", lambda ref: f"/files/{ref}")
        kinds = [item["kind"] for item in opened["items"]]
        assert kinds == ["notice", "thinking", "command", "thinking", "command", "notice"]
        head, thought, command, _, _, said = opened["items"]
        assert "parcel" in head["html"] and "tickets" in head["html"]
        assert thought["text"] == "Loading the mail." and thought["open"] is True and thought["done"] is True
        assert command["result"] == f"/files/{record.id}/1.txt" and command["state"] == "done"
        assert said["html"] == "<b>Delivered</b>"
        assert opened["state"] == ""

    def test_the_items_are_in_order_under_ids_of_their_own(self, view):
        record = check(30, rounds=WORKED)
        items = view.detail(f"c.{record.id}")["items"]
        assert [item["order"] for item in items] == sorted(item["order"] for item in items)
        assert len({item["id"] for item in items}) == len(items)

    def test_a_check_that_still_runs_opens_as_running(self, view):
        record = check(1, rounds=[("Looking.", [])], running=True)
        assert view.detail(f"c.{record.id}")["state"] == "running"

    def test_a_run_of_quiet_checks_opens_as_each_ones_thinking(self, view):
        check(50, rounds=[("All quiet.", [])])
        check(40, rounds=[("Still quiet.", [])])
        check(30, rounds=WORKED)
        check(20, rounds=[("Not part of the run.", [])])
        folded = view.page()["rows"][-1]
        opened = view.detail(folded["id"])
        assert [item["text"] for item in opened["items"] if item["kind"] == "thinking"] == ["All quiet.", "Still quiet."]

    @pytest.mark.parametrize("row_id", ["", "c.nosuchcheck", "s.999.1", "q.nosuch.1", "x.1.2", "s.abc.def", "s.1"])
    def test_a_row_that_is_not_there_opens_as_nothing(self, view, row_id):
        assert view.detail(row_id) is None
