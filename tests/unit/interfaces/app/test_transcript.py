"""The app chat's item log: sequence numbers, replay from a cursor, the chats it is cut into and
the cap that follows them, the search of them, listeners, the file."""
import json
import threading
from types import SimpleNamespace

import pytest

from interfaces.app import Chats as chats_module
from interfaces.app import Transcript as transcript_module
from interfaces.app.Chats import QUIET_SECONDS, SETTLE_SECONDS, Arrival
from interfaces.app.Transcript import Subscription, Transcript


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def transcript(tmp_path, clock):
    return Transcript(tmp_path, autosave=False, clock=clock)


def replay(transcript, after=0, log=None):
    lines, subscription = transcript.subscribe(after, transcript.log if log is None else log, lambda: None)
    transcript.unsubscribe(subscription)
    # Without the line naming the log, the chats after it and the line that ends the catching up.
    return lines[2:-1]


def a_message_may_start_a_chat(transcript):
    """What the transport tells the chats of a new item, in short: a chat may start at a
    message of the user's, and that message is their word."""
    def told(item):
        user = item["kind"] == "user"
        transcript.chats.added(item["order"], item["at"], Arrival(block=user, wrote=user, words=item.get("text", "")))
    transcript.on_new = told


def finished(item) -> bool:
    return True


def chat_ids(transcript) -> list[str]:
    return [chat["id"] for chat in transcript.chats.before()[0]][::-1]


def ids(lines):
    return [line["item"]["id"] if "item" in line else ("removed", line["remove"]) for line in lines]


class TestItems:
    def test_a_changed_item_keeps_its_place_and_its_time(self, transcript, clock):
        transcript.upsert("a", "command", text="Checking", state="running")
        transcript.upsert("b", "assistant", html="Hi", final=False)
        clock.now += 30
        transcript.upsert("a", "command", text="Checking", state="done")
        first, second = transcript.items()
        assert (first["id"], first["state"], second["id"]) == ("a", "done", "b")
        assert first["order"] < second["order"]
        assert first["at"] == second["at"]

    def test_a_change_replaces_the_fields(self, transcript):
        transcript.upsert("a", "approval", token="t", outcome="")
        transcript.upsert("a", "approval", token="t")
        assert "outcome" not in transcript.item("a")

    def test_an_amended_item_keeps_what_it_was_not_given_anew(self, transcript):
        transcript.upsert("a", "notice", html="Done.")
        transcript.upsert("b", "notice", html="Later.")
        before = transcript.amend("a", reaction="👍")
        assert "reaction" not in before
        first, second = transcript.items()
        assert (first["id"], first["kind"], first["html"], first["reaction"]) == ("a", "notice", "Done.", "👍")
        assert first["order"] == before["order"] and second["id"] == "b"

    def test_an_amended_item_is_told_to_whoever_saw_it(self, transcript):
        transcript.upsert("a", "notice", html="Done.")
        seen = replay(transcript)[-1]["seq"]
        transcript.amend("a", reaction="👍")
        (line,) = replay(transcript, after=seen)
        assert line["item"]["reaction"] == "👍"

    def test_amending_what_the_log_does_not_hold_writes_nothing(self, transcript):
        transcript.upsert("a", "notice", html="Done.")
        seen = replay(transcript)[-1]["seq"]
        assert transcript.amend("gone", reaction="👍") is None
        assert replay(transcript, after=seen) == [] and ids(replay(transcript)) == ["a"]


class TestReplay:
    def test_a_fresh_app_gets_every_item(self, transcript):
        transcript.upsert("a", "user", text="hi")
        transcript.upsert("b", "assistant", html="Hello", final=True)
        assert ids(replay(transcript)) == ["a", "b"]

    def test_from_a_cursor_only_what_changed_since(self, transcript):
        transcript.upsert("a", "user", text="hi")
        transcript.upsert("b", "assistant", html="Hel", final=False)
        cursor = replay(transcript)[-1]["seq"]
        transcript.upsert("b", "assistant", html="Hello", final=True)
        transcript.upsert("c", "notice", html="By the way")
        lines = replay(transcript, after=cursor)
        assert ids(lines) == ["b", "c"]
        assert lines[0]["item"]["html"] == "Hello"
        assert all(line["seq"] > cursor for line in lines)

    def test_a_removed_item_is_told_to_whoever_saw_it(self, transcript):
        transcript.upsert("a", "assistant", html="Hm", final=False)
        cursor = replay(transcript)[-1]["seq"]
        transcript.remove("a")
        assert ids(replay(transcript, after=cursor)) == [("removed", "a")]
        assert replay(transcript) == []

    def test_a_cursor_from_another_log_starts_over(self, transcript):
        transcript.upsert("a", "user", text="hi")
        lines = replay(transcript, after=1, log="some-other-log")
        assert lines[0] == {"reset": True}
        assert ids(lines[1:]) == ["a"]

    def test_a_cursor_ahead_of_the_log_starts_over(self, transcript):
        transcript.upsert("a", "user", text="hi")
        assert replay(transcript, after=99)[0] == {"reset": True}

    def test_a_cursor_older_than_the_log_reaches_starts_over(self, transcript, clock, monkeypatch):
        monkeypatch.setattr(transcript_module, "CAP_ITEMS", 3)
        a_message_may_start_a_chat(transcript)
        transcript.upsert("a", "user", text="1")
        cursor = replay(transcript)[-1]["seq"]
        transcript.upsert("b", "assistant", html="One.", final=True)
        clock.now += QUIET_SECONDS
        for name in "cde":
            transcript.upsert(name, "user", text=name)
        clock.now += SETTLE_SECONDS
        assert transcript.archive_chats(finished) == 1     # the chat of "a" and "b": the log lets go of it
        lines = replay(transcript, after=cursor)
        assert lines[0] == {"reset": True}
        assert ids(lines[1:]) == ["c", "d", "e"]

    def test_a_cursor_older_than_the_removals_still_remembered_starts_over(self, transcript, monkeypatch):
        """A removal the log has forgotten cannot be told: the app would keep the item for ever."""
        monkeypatch.setattr(transcript_module, "MAX_TOMBSTONES", 2)
        for name in "abcd":
            transcript.upsert(name, "user", text=name)
        saw_them_all = replay(transcript)[-1]["seq"]
        transcript.remove("a")
        saw_the_first_removal = saw_them_all + 1
        transcript.remove("b")
        transcript.remove("c")
        lines = replay(transcript, after=saw_them_all)
        assert lines[0] == {"reset": True} and ids(lines[1:]) == ["d"]
        assert ids(replay(transcript, after=saw_the_first_removal)) == [("removed", "b"), ("removed", "c")]

    def test_an_item_that_comes_back_under_its_id_is_not_told_as_removed(self, transcript):
        transcript.upsert("a", "user", text="hi")
        cursor = replay(transcript)[-1]["seq"]
        transcript.remove("a")
        transcript.upsert("a", "user", text="hi again")
        lines = replay(transcript, after=cursor)
        assert ids(lines) == ["a"] and lines[0]["item"]["text"] == "hi again"

    def test_a_current_cursor_gets_nothing(self, transcript):
        transcript.upsert("a", "user", text="hi")
        assert replay(transcript, after=replay(transcript)[-1]["seq"]) == []


class TestChats:
    """The log is cut into chats (`docs/plans/APP_CHATS_PLAN.md`); what starts one is `Chats`' to say."""

    def test_a_joining_listener_is_sent_the_chats_after_the_log_a_contract_with_the_apps(self, transcript):
        transcript.upsert("a", "user", text="hi")
        lines, _ = transcript.subscribe(0, "", lambda: None)
        assert set(lines[0]) == {"log"} and set(lines[1]) == {"chats", "quiet"}
        (chat,) = lines[1]["chats"]
        assert set(chat) == {"id", "title", "start", "at", "last", "said", "by"}
        assert chat["start"] == transcript.item("a")["order"]

    def test_an_empty_log_names_no_chat(self, transcript):
        lines, _ = transcript.subscribe(0, "", lambda: None)
        assert lines[1]["chats"] == []

    def test_a_listener_is_told_of_a_chat_that_starts_before_its_first_item(self, transcript):
        _, subscription = transcript.subscribe(0, "", lambda: None)
        transcript.upsert("a", "user", text="hi")
        chats, item = subscription.drain()
        assert [chat["start"] for chat in chats["chats"]] == [item["item"]["order"]]
        assert "seq" not in chats, "the chats are outside the sequence numbers, as the working line is"

    def test_an_item_that_joins_the_chat_in_progress_tells_no_chats(self, transcript):
        transcript.upsert("a", "user", text="hi")
        _, subscription = transcript.subscribe(0, "", lambda: None)
        transcript.upsert("b", "assistant", html="Hello", final=True)
        assert ids(subscription.drain()) == ["b"]

    def test_a_chat_the_button_starts_is_told_to_whoever_listens(self, transcript):
        transcript.upsert("a", "user", text="hi")
        _, subscription = transcript.subscribe(0, "", lambda: None)
        started = transcript.chats.new_chat()
        (line,) = subscription.drain()
        assert [chat["id"] for chat in line["chats"]][-1] == started["id"] and len(line["chats"]) == 2

    def test_the_items_between_two_orders(self, transcript):
        for name in "abcd":
            transcript.upsert(name, "notice", html=name)
        orders = {item["id"]: item["order"] for item in transcript.items()}
        assert [item["id"] for item in transcript.between(orders["b"], orders["d"])] == ["b", "c"]
        assert [item["id"] for item in transcript.between(orders["c"])] == ["c", "d"]

    def test_a_chat_is_served_from_the_log_until_it_is_archived_and_from_the_archive_after(self, transcript, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("a", "user", text="is the car charged?")
        transcript.upsert("b", "assistant", html="78 %.", final=True)
        clock.now += QUIET_SECONDS
        transcript.upsert("c", "user", text="and the door?")
        first, second = chat_ids(transcript)
        assert [item["id"] for item in transcript.chat(first)["items"]] == ["a", "b"]
        assert [item["id"] for item in transcript.chat(second)["items"]] == ["c"]
        clock.now += SETTLE_SECONDS
        assert transcript.archive_chats(finished) == 1
        transcript.amend("b", reaction="👍")       # the log's copy goes on living, the archive's does not
        served = transcript.chat(first)
        assert [item["id"] for item in served["items"]] == ["a", "b"] and "reaction" not in served["items"][1]
        assert served["chat"]["id"] == first

    def test_an_id_that_is_no_chats_serves_nothing(self, transcript):
        transcript.upsert("a", "user", text="hi")
        assert transcript.chat("0" * 32) is None

    def test_a_chat_with_an_unfinished_item_waits_and_so_does_every_chat_after_it(self, transcript, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("a", "user", text="one")
        transcript.upsert("ask", "approval", token="t", outcome="")
        clock.now += QUIET_SECONDS
        transcript.upsert("b", "user", text="two")
        clock.now += QUIET_SECONDS
        transcript.upsert("c", "user", text="three")
        clock.now += SETTLE_SECONDS
        assert transcript.archive_chats(lambda item: item["id"] != "ask") == 0
        transcript.amend("ask", outcome="Approved")
        assert transcript.archive_chats(finished) == 2

    def test_the_chats_are_there_again_after_a_restart(self, transcript, tmp_path, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("a", "user", text="one")
        clock.now += QUIET_SECONDS
        transcript.upsert("b", "user", text="two")
        transcript.flush(closed=True)
        again = Transcript(tmp_path, autosave=False, clock=clock)
        assert chat_ids(again) == chat_ids(transcript)
        assert not again.chats.fresh

    def test_the_orders_go_on_rising_when_the_logs_file_is_lost(self, transcript, tmp_path, clock):
        """A chat's start is an order: one that started over would put new items into old chats."""
        for name in "abc":
            transcript.upsert(name, "user", text=name)
        top = transcript.item("c")["order"]
        transcript.flush(closed=True)
        (tmp_path / transcript_module.FILE_NAME).unlink()
        again = Transcript(tmp_path, autosave=False, clock=clock)
        again.upsert("d", "user", text="after the loss")
        assert again.item("d")["order"] > top
        assert [item["id"] for item in again.chat(chat_ids(again)[-1])["items"]] == ["d"]


def spoken(item: dict) -> str:
    """What a search reads of an item in these tests — the transport's to say, so a reading of
    the tests' own: a message's text and a reply's words, nothing of a command."""
    return {"user": item.get("text", ""), "assistant": item.get("html", "")}.get(item["kind"], "")


class TestSearch:
    """A list is searched in the chats the log still holds and in the archived ones alike
    (`docs/plans/APP_CHATS_PLAN.md`)."""

    @pytest.fixture
    def transcript(self, tmp_path, clock):
        transcript = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        a_message_may_start_a_chat(transcript)
        return transcript

    @pytest.fixture
    def two_chats(self, transcript, clock):
        """A chat the log has let go of — it is in the archive alone — and the one in progress."""
        transcript.upsert("a", "user", text="Is the car charged?")
        transcript.upsert("b", "assistant", html="The car is at 78 %.", final=True)
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("c", "user", text="Where is the car now?")
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["c"]
        return chat_ids(transcript)

    def found(self, transcript, text, **page) -> list[str]:
        return [hit["item"] for hit in transcript.search(text, **page)[0]]

    def test_the_log_and_the_archive_are_searched_as_one_list_newest_first(self, transcript, two_chats):
        old, current = two_chats
        hits, more = transcript.search("car")
        assert [hit["item"] for hit in hits] == ["c", "b", "a"] and more is False
        assert [hit["chat"]["id"] for hit in hits] == [current, old, old]

    def test_a_message_is_found_alike_before_and_after_its_chat_is_archived(self, transcript, clock):
        transcript.upsert("a", "user", text="Försäkringen för bilen")
        transcript.upsert("b", "assistant", html="Betald i maj.", final=True)
        before = transcript.search("forsak bil")
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("c", "user", text="Where is the car now?")
        transcript.archive_chats(finished)
        assert transcript.item("a") is None
        after = transcript.search("forsak bil")
        assert [hit["item"] for hit in before[0]] == ["a"]
        assert [(hit["item"], hit["order"], hit["kind"], hit["snippet"]) for hit in after[0]] == [
            (hit["item"], hit["order"], hit["kind"], hit["snippet"]) for hit in before[0]]

    def test_an_item_that_is_archived_and_still_in_the_log_is_one_hit(self, transcript, clock):
        transcript.upsert("a", "user", text="Is the car charged?")
        clock.now += SETTLE_SECONDS
        transcript.upsert("b", "user", text="And the door?")
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["a", "b"], "archived, and not yet let go of"
        assert self.found(transcript, "charged") == ["a"]

    def test_what_the_archive_holds_of_an_item_is_what_is_found_once_it_is_archived(self, transcript, clock):
        """Nothing of an archived chat changes again: the log's copy of an item no longer counts."""
        transcript.upsert("a", "user", text="Is the car charged?")
        clock.now += SETTLE_SECONDS
        transcript.upsert("b", "user", text="And the door?")
        transcript.archive_chats(finished)
        transcript.upsert("a", "user", text="Is the bike charged?")
        assert self.found(transcript, "car") == ["a"] and self.found(transcript, "bike") == []

    def test_what_is_read_of_an_item_is_the_transports_to_say(self, transcript, two_chats):
        transcript.upsert("line", "command", text="get_car_status", state="done")
        transcript.upsert("note", "notice", html="The car is home.")
        assert self.found(transcript, "get_car_status") == []
        assert self.found(transcript, "home") == []

    def test_a_transcript_told_nothing_of_its_items_finds_no_item(self, tmp_path, clock):
        transcript = Transcript(tmp_path, autosave=False, clock=clock)
        transcript.upsert("a", "user", text="Is the car charged?")
        assert self.found(transcript, "car") == []

    def test_a_reply_still_being_written_is_found_as_far_as_it_is(self, transcript):
        transcript.upsert("a", "user", text="What is for dinner?")
        transcript.upsert("b", "assistant", html="Pasta with", final=False)
        assert self.found(transcript, "pasta") == ["b"] and self.found(transcript, "pesto") == []
        transcript.upsert("b", "assistant", html="Pasta with pesto.", final=True)
        assert self.found(transcript, "pesto") == ["b"]

    @pytest.mark.parametrize("text", ["", "a", " ? "])
    def test_a_question_too_short_to_ask_finds_nothing(self, transcript, two_chats, text):
        assert transcript.search(text) == ([], False)

    def test_before_and_limit_page_across_the_log_and_the_archive(self, transcript, two_chats):
        newest, more = transcript.search("car", limit=2)
        assert [hit["item"] for hit in newest] == ["c", "b"] and more is True
        assert transcript.search("car", before=newest[-1]["order"], limit=2)[1] is False
        assert self.found(transcript, "car", before=newest[-1]["order"], limit=2) == ["a"]

    def test_without_a_limit_a_page_is_as_long_as_the_server_makes_one(self, transcript, monkeypatch):
        monkeypatch.setattr(chats_module, "SEARCH_PAGE", 2)
        for name in "abc":
            transcript.upsert(name, "user", text="Is the car charged?")
        hits, more = transcript.search("car")
        assert [hit["item"] for hit in hits] == ["c", "b"] and more is True

    def test_it_is_found_again_after_a_restart(self, transcript, two_chats, tmp_path, clock):
        transcript.flush(closed=True)
        again = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        assert self.found(again, "car") == ["c", "b", "a"]

    def test_the_orders_go_on_rising_when_only_the_archive_is_left(self, transcript, two_chats, tmp_path, clock):
        """The index and the log lost, a new item still takes no order an archived one holds —
        it would be written over it when its chat is archived."""
        top = transcript.item("c")["order"]
        archived = transcript.chat(two_chats[0])["items"]
        transcript.flush(closed=True)
        (tmp_path / transcript_module.FILE_NAME).unlink()
        (tmp_path / chats_module.FOLDER / chats_module.OWNER_FOLDER / chats_module.INDEX_NAME).unlink()
        again = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        again.upsert("d", "user", text="after the loss")
        assert again.item("d")["order"] > max(item["order"] for item in archived)
        assert top > max(item["order"] for item in archived)


class TestWhatWasSaidLast:
    """A chat's row in the app's list says who spoke last in it and how that began."""

    @pytest.fixture
    def transcript(self, tmp_path, clock):
        transcript = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        a_message_may_start_a_chat(transcript)
        return transcript

    def rows(self, transcript) -> list[tuple[str, str]]:
        """(by, said) of every chat, oldest first."""
        return [(chat["by"], chat["said"]) for chat in transcript.chats.before()[0]][::-1]

    def test_it_is_the_users_message_until_keep_answers(self, transcript):
        transcript.upsert("a", "user", text="Is the car charged?")
        assert self.rows(transcript) == [("user", "Is the car charged?")]
        transcript.upsert("b", "assistant", html="The car is at 78 %.")
        assert self.rows(transcript) == [("keep", "The car is at 78 %.")]

    def test_an_item_that_says_nothing_leaves_it_as_it_was(self, transcript):
        transcript.upsert("a", "user", text="Is the car charged?")
        transcript.upsert("b", "command", text="Asking the car", state="running")
        assert self.rows(transcript) == [("user", "Is the car charged?")]

    def test_a_chat_nothing_was_said_in_says_nothing(self, transcript):
        transcript.upsert("a", "command", text="Asking the car", state="done")
        assert self.rows(transcript) == [("", "")]

    def test_each_chat_has_its_own(self, transcript, clock):
        transcript.upsert("a", "user", text="Is the car charged?")
        transcript.upsert("b", "assistant", html="The car is at 78 %.")
        clock.now += QUIET_SECONDS
        transcript.upsert("c", "user", text="Book the barber for Friday")
        assert self.rows(transcript) == [("keep", "The car is at 78 %."), ("user", "Book the barber for Friday")]

    def test_it_is_one_line_cut_to_a_rows_length(self, transcript):
        transcript.upsert("a", "user", text="Two things:\n\n" + "the car and the door " * 20)
        (_, said), = self.rows(transcript)
        assert said.startswith("Two things: the car and the door")
        assert "\n" not in said and len(said) <= chats_module.SAID_CHARS

    def test_a_reply_being_written_is_told_as_it_begins_and_no_more_once_the_row_is_full(self, transcript):
        transcript.upsert("a", "user", text="Tell me about the car")
        _, subscription = transcript.subscribe(0, "", lambda: None)
        subscription.drain()
        transcript.upsert("b", "assistant", html="The car")
        told = [line for line in subscription.drain() if "chats" in line]
        assert [chat["said"] for chat in told[0]["chats"]] == ["The car"]
        long = "The car is in the garage and " * 10
        transcript.upsert("b", "assistant", html=long)
        assert any("chats" in line for line in subscription.drain())
        transcript.upsert("b", "assistant", html=long + "it is charged.")
        assert not any("chats" in line for line in subscription.drain())

    def test_the_last_words_taken_away_leave_the_ones_before(self, transcript):
        transcript.upsert("a", "user", text="Is the car charged?")
        transcript.upsert("b", "assistant", html="Sorry, something went wrong.")
        transcript.remove("b")
        assert self.rows(transcript) == [("user", "Is the car charged?")]

    def test_a_chat_keeps_it_when_the_log_has_let_go_of_its_items(self, transcript, clock, tmp_path):
        transcript.upsert("a", "user", text="Is the car charged?")
        transcript.upsert("b", "assistant", html="The car is at 78 %.")
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("c", "user", text="Where is the car now?")
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["c"]
        assert self.rows(transcript) == [("keep", "The car is at 78 %."), ("user", "Where is the car now?")]
        transcript.flush(closed=True)
        again = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        assert self.rows(again) == [("keep", "The car is at 78 %."), ("user", "Where is the car now?")]

    def test_a_joining_listener_is_sent_it_with_the_chats(self, transcript):
        transcript.upsert("a", "user", text="Is the car charged?")
        lines, _ = transcript.subscribe(0, "", lambda: None)
        (chat,) = lines[1]["chats"]
        assert (chat["by"], chat["said"]) == ("user", "Is the car charged?")


class TestCap:
    """The cap is what the log aims at: it lets go of a whole chat at a time, and only of one
    that is archived."""

    def test_the_chat_in_progress_is_whole_however_old_and_however_long(self, transcript, clock, monkeypatch):
        monkeypatch.setattr(transcript_module, "CAP_ITEMS", 2)
        a_message_may_start_a_chat(transcript)
        transcript.upsert("old", "user", text="long ago")
        transcript.upsert("reply", "assistant", html="Yes.", final=True)
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("late", "notice", html="The washing machine is done.")
        assert [item["id"] for item in transcript.items()] == ["old", "reply", "late"]

    def test_a_closed_chat_stays_until_it_is_archived_and_goes_when_it_is_past_its_age(self, transcript, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("old", "user", text="long ago")
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("new", "user", text="now")
        assert [item["id"] for item in transcript.items()] == ["old", "new"]
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["new"]

    def test_a_list_its_user_only_reads_stays_within_what_the_log_keeps(self, transcript, clock):
        """What Keep sends on its own lands in the app's list of an owner who writes elsewhere:
        with nobody writing there the chats still close, so the trim has something to let go of."""
        def told(item):     # as the transport does: what Keep sends is a block start, and each item archives what is due
            transcript.chats.added(item["order"], item["at"], Arrival(block=True, words=item["html"]))
            transcript.archive_chats(finished)
        transcript.on_new = told
        a_day, sent, days = 24 * 3600, 25, 40
        for number in range(days * sent):
            clock.now += a_day / sent
            transcript.upsert(f"notice-{number}", "notice", html="The washing machine is done.")
        items = transcript.items()
        assert len(items) <= transcript_module.CAP_ITEMS
        assert clock.now - items[0]["at"] <= transcript_module.MAX_AGE_SECONDS + 3 * a_day
        assert transcript.chats.archived() >= days - 10

    def test_an_archived_chat_younger_than_the_cap_stays_in_the_log(self, transcript, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("old", "user", text="yesterday")
        clock.now += SETTLE_SECONDS
        transcript.upsert("new", "user", text="now")
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["old", "new"]

    def test_over_the_cap_an_archived_chat_goes_whole_when_a_new_item_arrives(self, transcript, clock, monkeypatch):
        monkeypatch.setattr(transcript_module, "CAP_ITEMS", 3)
        a_message_may_start_a_chat(transcript)
        transcript.upsert("a", "user", text="one")
        transcript.upsert("b", "assistant", html="1", final=True)
        clock.now += QUIET_SECONDS
        transcript.upsert("c", "user", text="two")
        clock.now += SETTLE_SECONDS
        assert transcript.archive_chats(finished) == 1
        assert [item["id"] for item in transcript.items()] == ["a", "b", "c"]
        transcript.upsert("d", "assistant", html="2", final=True)
        assert [item["id"] for item in transcript.items()] == ["c", "d"]

    def test_what_the_log_let_go_of_is_no_longer_among_the_chats_a_listener_is_sent(self, transcript, clock):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("old", "user", text="long ago")
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("new", "user", text="now")
        old, new = chat_ids(transcript)
        _, subscription = transcript.subscribe(0, "", lambda: None)
        transcript.archive_chats(finished)
        (line,) = subscription.drain()
        assert [chat["id"] for chat in line["chats"]] == [new]
        assert [item["id"] for item in transcript.chat(old)["items"]] == ["old"], "the archive still serves it"

    def test_a_chat_that_leaves_the_log_keeps_the_files_its_items_name(self, transcript, clock):
        """The archive names them for good: a photo, a message's pictures, a command's result."""
        a_message_may_start_a_chat(transcript)
        photo = transcript.add_media(b"jpeg-bytes", "jpg")
        sent = transcript.add_media(b"sent-bytes", "jpg")
        result = transcript.add_media("Battery 78 %".encode(), "txt")
        transcript.upsert("sent", "user", text="look", images=[{"url": sent, "width": 4, "height": 3}])
        transcript.upsert("photo", "media", url=photo, poster="")
        transcript.upsert("ran", "command", text="Checking the car", state="done", detail="done", result=result, images=[])
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("new", "user", text="now")
        transcript.archive_chats(finished)
        assert [item["id"] for item in transcript.items()] == ["new"]
        for address in (photo, sent, result):
            assert transcript.media(address.rsplit("/", 1)[1]) is not None

    def test_a_chat_the_archive_cannot_be_written_for_stays_in_the_log(self, transcript, clock, tmp_path):
        a_message_may_start_a_chat(transcript)
        transcript.upsert("old", "user", text="long ago")
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        transcript.upsert("new", "user", text="now")
        folder = tmp_path / chats_module.FOLDER
        assert not folder.exists()
        folder.write_text("a file where the folder should be")
        assert transcript.archive_chats(finished) == 0
        assert [item["id"] for item in transcript.items()] == ["old", "new"]


class TestMedia:
    @pytest.mark.parametrize("media_id", ["../app_chat.json", "..%2Fconfig.yaml", "", "abc.jpg", "/etc/passwd"])
    def test_an_id_that_is_not_one_reads_no_file(self, transcript, media_id):
        transcript.upsert("a", "user", text="hi")
        transcript.flush()
        assert transcript.media(media_id) is None


class TestListeners:
    def test_a_listener_is_woken_with_each_change_and_the_working_line(self, transcript):
        woken = []
        transcript.upsert("earlier", "notice", html="The chat in progress.")
        _, subscription = transcript.subscribe(0, "", lambda: woken.append(1))
        transcript.upsert("a", "user", text="hi")
        transcript.set_working({"phase": "waiting"})
        lines = subscription.drain()
        assert [sorted(line) for line in lines] == [["item", "seq"], ["working"]]
        assert len(woken) == 2
        assert subscription.drain() == []

    def test_in_a_burst_the_newest_state_of_an_item_wins(self, transcript):
        transcript.upsert("earlier", "notice", html="The chat in progress.")
        _, subscription = transcript.subscribe(0, "", lambda: None)
        for text in ("H", "He", "Hel"):
            transcript.upsert("reply", "assistant", html=text, final=False)
        transcript.upsert("other", "notice", html="x")
        transcript.upsert("reply", "assistant", html="Hello", final=True)
        lines = subscription.drain()
        assert ids(lines) == ["other", "reply"]
        assert lines[1]["item"]["html"] == "Hello"

    def test_a_removal_supersedes_the_changes_waiting_before_it(self, transcript):
        transcript.upsert("earlier", "notice", html="The chat in progress.")
        _, subscription = transcript.subscribe(0, "", lambda: None)
        transcript.upsert("reply", "assistant", html="H", final=False)
        transcript.remove("reply")
        assert ids(subscription.drain()) == [("removed", "reply")]

    def test_the_working_line_is_not_logged_but_a_joining_listener_sees_the_current_one(self, transcript):
        transcript.set_working({"phase": "thinking"})
        lines, subscription = transcript.subscribe(0, "", lambda: None)
        assert lines[-2:] == [{"working": {"phase": "thinking"}}, {"live": True}]
        transcript.unsubscribe(subscription)
        transcript.set_working(None)
        assert replay(transcript) == []

    def test_an_unchanged_working_line_wakes_nobody(self, transcript):
        woken = []
        transcript.subscribe(0, "", lambda: woken.append(1))
        transcript.set_working(None)
        transcript.set_working({"phase": "waiting"})
        transcript.set_working({"phase": "waiting"})
        assert len(woken) == 1

    def test_listeners_are_counted_while_they_listen(self, transcript):
        _, subscription = transcript.subscribe(0, "", lambda: None)
        assert transcript.listeners() == 1
        transcript.unsubscribe(subscription)
        assert transcript.listeners() == 0


class TestStopping:
    def test_a_stopping_server_ends_every_listener_and_wakes_it(self, transcript):
        woken = []
        _, subscription = transcript.subscribe(0, "", lambda: woken.append(1))
        assert not subscription.ended
        transcript.end_listeners()
        assert subscription.ended and woken

    def test_a_listener_that_joins_a_stopping_server_is_ended_at_once(self, transcript):
        transcript.end_listeners()
        _, subscription = transcript.subscribe(0, "", lambda: None)
        assert subscription.ended


class TestFile:
    def test_a_restarted_server_continues_the_same_log(self, transcript, tmp_path, clock):
        transcript.upsert("a", "user", text="hi")
        transcript.upsert("b", "assistant", html="Hello", final=True)
        cursor = replay(transcript)[-1]["seq"]
        transcript.remove("a")
        transcript.flush(closed=True)
        again = Transcript(tmp_path, autosave=False, clock=clock)
        assert again.log == transcript.log
        assert ids(replay(again, after=cursor)) == [("removed", "a")]
        again.upsert("c", "user", text="more")
        assert [line["seq"] for line in replay(again, after=cursor)] == [cursor + 1, cursor + 2]

    def test_a_run_that_was_killed_after_its_last_save_is_not_continued_under_its_numbers(self, transcript, tmp_path, clock):
        transcript.upsert("a", "user", text="hi")
        transcript.flush()
        transcript.upsert("b", "assistant", html="Hello", final=True)     # never saved: the run is killed
        cursor, log = replay(transcript)[-1]["seq"], transcript.log
        again = Transcript(tmp_path, autosave=False, clock=clock)
        again.upsert("c", "user", text="more")
        lines = replay(again, after=cursor, log=log)
        assert lines[0] == {"reset": True} and ids(lines[1:]) == ["a", "c"]

    def test_a_run_killed_before_its_first_save_does_not_pass_for_the_closed_one_before_it(self, transcript, tmp_path, clock):
        transcript.upsert("a", "user", text="hi")
        transcript.flush(closed=True)
        killed = Transcript(tmp_path, autosave=False, clock=clock)
        killed.upsert("b", "user", text="seen by a phone, never saved")
        cursor = replay(killed)[-1]["seq"]
        again = Transcript(tmp_path, autosave=False, clock=clock)
        again.upsert("c", "user", text="more")
        lines = replay(again, after=cursor, log=killed.log)
        assert lines[0] == {"reset": True} and ids(lines[1:]) == ["a", "c"]

    def test_a_change_after_the_closing_save_is_not_continued_under_its_numbers(self, transcript, tmp_path, clock):
        transcript.upsert("a", "user", text="hi")
        transcript.flush(closed=True)
        transcript.upsert("b", "assistant", html="Stopped.", final=True)    # a cancelled reply settling late
        transcript.upsert("c", "notice", text="seen by a phone, the process ends before any timer")
        cursor, log = replay(transcript)[-1]["seq"], transcript.log
        again = Transcript(tmp_path, autosave=False, clock=clock)
        again.upsert("d", "user", text="more")
        lines = replay(again, after=cursor, log=log)
        assert lines[0] == {"reset": True} and "d" in ids(lines[1:])

    def test_a_save_due_after_the_closing_one_leaves_the_file_closed(self, transcript, tmp_path, clock):
        transcript.upsert("a", "user", text="hi")
        cursor = replay(transcript)[-1]["seq"]
        transcript.flush(closed=True)
        transcript.flush()      # the timer that was already waiting for the lock
        again = Transcript(tmp_path, autosave=False, clock=clock)
        assert again.log == transcript.log and replay(again, after=cursor) == []

    def test_a_save_cancels_the_one_that_was_pending(self, tmp_path, clock, monkeypatch):
        timers = []

        class Timer:
            def __init__(self, delay, body):
                self.cancelled = False
                timers.append(self)

            def start(self):
                pass

            def cancel(self):
                self.cancelled = True

        monkeypatch.setattr(transcript_module, "threading",
                            SimpleNamespace(Timer=Timer, RLock=threading.RLock, Lock=threading.Lock))
        saving = Transcript(tmp_path, clock=clock)
        saving.upsert("a", "user", text="hi")
        saving.flush(closed=True)
        assert [timer.cancelled for timer in timers] == [True]

    def test_an_unreadable_file_starts_an_empty_log(self, tmp_path, clock):
        (tmp_path / transcript_module.FILE_NAME).write_text("{not json")
        assert Transcript(tmp_path, autosave=False, clock=clock).items() == []

    @pytest.mark.parametrize("state", [
        {"log": "l", "seq": 2, "floor": 0, "removed": [], "entries": []},
        {"log": "l", "seq": 2, "floor": 0, "removed": {}, "entries": [{"seq": 1, "item": {"id": "a", "kind": "user"}}]},
    ], ids=["the removals as a list", "an item without its time"])
    def test_a_file_of_another_shape_starts_an_empty_log_too(self, tmp_path, clock, state):
        (tmp_path / transcript_module.FILE_NAME).write_text(json.dumps(state))
        transcript = Transcript(tmp_path, autosave=False, clock=clock)
        transcript.upsert("b", "user", text="hi")
        assert [item["id"] for item in transcript.items()] == ["b"]

    def test_a_save_that_cannot_be_written_leaves_the_log_in_use(self, tmp_path, clock):
        (tmp_path / "taken").write_text("a file where the folder should be")
        transcript = Transcript(tmp_path / "taken", autosave=False, clock=clock)
        transcript.upsert("a", "user", text="hi")
        transcript.flush()
        transcript.upsert("b", "user", text="more")
        assert [item["id"] for item in transcript.items()] == ["a", "b"]

    def test_a_burst_of_changes_is_one_save_and_the_next_change_is_saved_again(self, tmp_path, clock, monkeypatch):
        timers = []

        class Timer:
            def __init__(self, delay, save):
                self.save = save
                timers.append(self)

            def start(self):
                pass

            def cancel(self):
                pass

        monkeypatch.setattr(transcript_module, "threading",
                            SimpleNamespace(Timer=Timer, RLock=threading.RLock, Lock=threading.Lock))
        transcript = Transcript(tmp_path, clock=clock)
        for text in ("Hel", "Hello", "Hello there"):
            transcript.upsert("a", "assistant", html=text)
        assert len(timers) == 1 and not (tmp_path / transcript_module.FILE_NAME).exists()
        timers[0].save()
        assert Transcript(tmp_path, autosave=False, clock=clock).item("a")["html"] == "Hello there"
        transcript.remove("a")
        assert len(timers) == 2
        timers[1].save()
        assert Transcript(tmp_path, autosave=False, clock=clock).items() == []


class TestSubscription:
    def test_drain_hands_out_each_line_once(self):
        subscription = Subscription(lambda: None)
        subscription.push("a", {"n": 1})
        assert subscription.drain() == [{"n": 1}]
        assert subscription.drain() == []


def media_id_of(address: str) -> str:
    return address.rsplit("/", 1)[1]


class TestAUsersLog:
    """Each user of the app has a log beside the owner's (`docs/plans/APP_USERS_PLAN.md`)."""

    USER = "0f" * 16

    def test_it_is_a_log_of_its_own_in_a_file_of_its_own(self, transcript, tmp_path):
        other = transcript.for_user(self.USER)
        transcript.upsert("a", "notice", html="for the owner")
        other.upsert("b", "notice", html="for Charlotte")
        transcript.flush()
        other.flush()
        assert [item["id"] for item in transcript.items()] == ["a"]
        assert [item["id"] for item in other.items()] == ["b"]
        assert other.log != transcript.log
        assert (tmp_path / transcript_module.USERS_FOLDER / f"{self.USER}.json").is_file()
        assert (tmp_path / transcript_module.FILE_NAME).is_file()

    def test_a_cursor_of_one_log_starts_over_in_the_other(self, transcript):
        other = transcript.for_user(self.USER)
        transcript.upsert("a", "notice", html="one")
        transcript.upsert("b", "notice", html="two")
        other.upsert("c", "notice", html="three")
        lines = replay(other, after=2, log=transcript.log)
        assert lines[0] == {"reset": True}
        assert ids(lines[1:]) == ["c"]

    def test_it_is_there_again_after_a_restart(self, transcript, tmp_path, clock):
        other = transcript.for_user(self.USER)
        other.upsert("b", "notice", html="for Charlotte")
        other.flush(closed=True)
        again = Transcript(tmp_path, autosave=False, clock=clock).for_user(self.USER)
        assert [item["id"] for item in again.items()] == ["b"]
        assert again.log == other.log

    def test_the_media_of_every_log_is_served_from_one_folder(self, transcript):
        other = transcript.for_user(self.USER)
        address = other.add_media(b"jpeg-bytes", "jpg")
        assert transcript.media(media_id_of(address)) == (b"jpeg-bytes", "image/jpeg")

    def test_its_chats_are_kept_in_a_folder_of_its_own(self, transcript, tmp_path):
        other = transcript.for_user(self.USER)
        transcript.upsert("a", "notice", html="for the owner")
        other.upsert("b", "notice", html="for Charlotte")
        transcript.flush()
        other.flush()
        folders = {path.name for path in (tmp_path / chats_module.FOLDER).iterdir()}
        assert folders == {chats_module.OWNER_FOLDER, self.USER}
        assert chat_ids(other) != chat_ids(transcript)

    def test_it_is_searched_with_the_owners_reading_of_an_item_and_finds_nothing_of_the_owners(self, tmp_path, clock):
        owner = Transcript(tmp_path, autosave=False, clock=clock, said=spoken)
        other = owner.for_user(self.USER)
        a_message_may_start_a_chat(owner)
        a_message_may_start_a_chat(other)
        owner.upsert("a", "user", text="Is the car charged?")
        other.upsert("b", "user", text="What is for dinner?")
        other.upsert("c", "assistant", html="Pasta, and the car is home.", final=True)
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        owner.upsert("d", "user", text="Where is the car now?")
        other.upsert("e", "user", text="Dinner at seven?")
        assert (owner.archive_chats(finished), other.archive_chats(finished)) == (1, 1)
        assert [hit["item"] for hit in other.search("dinner")[0]] == ["e", "b"], "in her log and in her archive"
        assert [hit["item"] for hit in other.search("car")[0]] == ["c"]
        assert [hit["item"] for hit in owner.search("car")[0]] == ["d", "a"]
        assert owner.search("dinner") == ([], False)

    def test_dropped_it_takes_the_media_of_its_archived_chats_along_and_its_chats(self, transcript, clock, tmp_path):
        """A chat the log let go of long ago still names files: they leave with the user."""
        other = transcript.for_user(self.USER)
        a_message_may_start_a_chat(other)
        mine = transcript.add_media(b"the owner's", "jpg")
        transcript.upsert("photo", "media", url=mine, poster="")
        theirs = other.add_media(b"charlotte's", "jpg")
        other.upsert("old", "user", text="look", images=[{"url": theirs, "width": 4, "height": 3}])
        clock.now += transcript_module.MAX_AGE_SECONDS + 1
        other.upsert("new", "user", text="a week later")
        assert other.archive_chats(finished) == 1 and [item["id"] for item in other.items()] == ["new"]
        assert transcript.media(media_id_of(theirs)) is not None
        other.drop()
        assert transcript.media(media_id_of(theirs)) is None
        assert transcript.media(media_id_of(mine)) is not None
        assert not (tmp_path / chats_module.FOLDER / self.USER).exists()

    def test_dropped_it_takes_its_file_and_the_media_its_items_name_and_nothing_else(self, transcript, tmp_path):
        other = transcript.for_user(self.USER)
        mine = transcript.add_media(b"the owner's", "jpg")
        transcript.upsert("photo", "media", url=mine, poster="")
        theirs = other.add_media(b"charlotte's", "jpg")
        result = other.add_media(b"Battery 78 %", "txt")
        invoice = other.add_media(b"%PDF-1.7", "pdf")
        other.upsert("photo", "media", url=theirs, poster="")
        other.upsert("file", "notice", html="invoice.pdf", file={"url": invoice, "name": "invoice.pdf"})
        other.upsert("cmd", "command", text="Checking the car", state="done", detail="", result=result, images=[])
        transcript.flush()
        other.flush()
        other.drop()
        assert not (tmp_path / transcript_module.USERS_FOLDER / f"{self.USER}.json").exists()
        assert transcript.media(media_id_of(theirs)) is None and transcript.media(media_id_of(result)) is None
        assert transcript.media(media_id_of(invoice)) is None
        assert transcript.media(media_id_of(mine)) == (b"the owner's", "image/jpeg")
        assert (tmp_path / transcript_module.FILE_NAME).is_file()
        assert other.items() == []

    def test_dropped_it_ends_the_streams_of_whoever_listens(self, transcript):
        other = transcript.for_user(self.USER)
        woken = []
        _, subscription = other.subscribe(0, "", lambda: woken.append(True))
        _, the_owners = transcript.subscribe(0, "", lambda: None)
        other.drop()
        assert subscription.ended and woken
        assert other.subscribe(0, "", lambda: None)[1].ended, "a stream that joins late ends as well"
        assert not the_owners.ended

    def test_what_is_written_after_the_drop_is_kept_nowhere(self, transcript, tmp_path):
        other = transcript.for_user(self.USER)
        other.upsert("b", "notice", html="for Charlotte")
        other.flush()
        other.drop()
        other.upsert("late", "assistant", html="a reply that was on its way", final=True)
        other.flush()
        other.flush(closed=True)
        assert not (tmp_path / transcript_module.USERS_FOLDER / f"{self.USER}.json").exists()
        assert not list((tmp_path / transcript_module.USERS_FOLDER).glob("*.tmp"))
