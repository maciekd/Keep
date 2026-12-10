"""One user's chats in the app (`docs/plans/APP_CHATS_PLAN.md`): when one starts — by the
clock, by the button, by what the idle pass answered — which are archived, what the apps
are told of them, and what a search finds in them. Over a clock of the test's own; no
transcript, no transport."""
import json

import pytest

from interfaces.app import ChatArchive as archive_module
from interfaces.app import Chats as chats_module
from interfaces.app.Chats import (QUIET_SECONDS, SETTLE_SECONDS, TITLE_CHARS, UNANSWERED_SECONDS, Arrival, Chats,
                                  Refused, Stale)
from interfaces.app.ChatSearch import Query

HOUR = 3600.0
SOON = QUIET_SECONDS / 4    # a pause well inside the quiet that starts a chat


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class Log:
    """What a transcript does for its chats: it numbers the items and says when each appeared."""

    def __init__(self, chats: Chats, clock: Clock):
        self.chats, self.clock = chats, clock
        self.order = 0
        self.stamps = []        # (order, at) of every item, as `recut` is handed them

    def _add(self, arrival: Arrival) -> int:
        self.order += 1
        self.stamps.append((self.order, self.clock.now))
        self.chats.added(self.order, self.clock.now, arrival)
        return self.order

    def user(self, words: str = "hi") -> int:
        return self._add(Arrival(block=True, wrote=True, words=words))

    def keep(self, words: str = "The washing machine is done.") -> int:
        """What Keep sends while no reply is being written."""
        return self._add(Arrival(block=True, wrote=False, words=words))

    def routine(self, words: str = "Server is up again.") -> int:
        """What the server says of itself, sent quietly."""
        return self._add(Arrival(block=True, wrote=False, words=words, routine=True))

    def reply(self) -> int:
        """An item of a reply: no chat may start at it."""
        return self._add(Arrival())

    def changed(self) -> int:
        """An item that is not new changed: it took a sequence number and told the chats nothing."""
        self.order += 1
        return self.order

    def starts(self) -> list[int]:
        return [chat["start"] for chat in self.all()]

    def titles(self) -> list[str]:
        return [chat["title"] for chat in self.all()]

    def all(self) -> list[dict]:
        return self.chats.before()[0][::-1]

    def recut(self, chats, continues=False, stretch=None) -> int:
        return self.chats.recut(stretch or self.chats.stretch(60), chats, continues, self.stamps)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def chats(tmp_path, clock):
    return Chats(tmp_path / "chats", clock)


@pytest.fixture
def log(chats, clock):
    return Log(chats, clock)


class TestByTheClock:
    def test_the_first_item_of_a_list_starts_its_first_chat_whatever_it_is(self, log):
        first = log.reply()
        assert log.starts() == [first]

    def test_a_message_soon_after_the_last_joins_the_chat(self, log, clock):
        first = log.user()
        clock.now += QUIET_SECONDS - 1
        log.user()
        assert log.starts() == [first]

    def test_a_message_after_the_user_has_been_quiet_starts_a_chat_at_itself(self, log, clock):
        first = log.user()
        log.reply()
        clock.now += QUIET_SECONDS
        second = log.user()
        assert log.starts() == [first, second]

    def test_what_keep_sends_into_a_quiet_list_starts_a_chat_too(self, log, clock):
        first = log.user()
        clock.now += QUIET_SECONDS
        notice = log.keep()
        log.user("thanks")
        assert log.starts() == [first, notice]

    def test_the_quiet_is_counted_from_the_users_last_message_not_from_keeps(self, log, clock):
        first = log.user()
        clock.now += QUIET_SECONDS - SOON
        log.keep()
        clock.now += SOON
        second = log.user()
        assert log.starts() == [first, second]

    def test_a_chat_the_user_has_not_written_in_is_not_quiet_by_their_silence(self, log, clock):
        """What Keep sends collects in one chat, long after the quiet of a chat they wrote in."""
        first = log.user()
        clock.now += QUIET_SECONDS
        notice = log.keep()
        clock.now += UNANSWERED_SECONDS - 1
        log.keep()
        assert log.starts() == [first, notice]

    def test_their_answer_stands_under_what_it_answers_however_late_it_comes(self, log, clock):
        first = log.user()
        clock.now += QUIET_SECONDS
        notice = log.keep()
        clock.now += 9 * UNANSWERED_SECONDS
        log.user("thanks")
        assert log.starts() == [first, notice]

    def test_what_keep_sends_long_into_a_chat_nobody_wrote_in_starts_the_next(self, log, clock):
        """A list its user only reads is cut into chats that close, or its log would never be trimmed."""
        first = log.keep()
        clock.now += UNANSWERED_SECONDS - HOUR
        log.keep()
        clock.now += HOUR
        second = log.keep()
        log.reply()
        clock.now += UNANSWERED_SECONDS
        third = log.keep()
        assert log.starts() == [first, second, third]

    def test_a_chat_the_user_wrote_in_is_cut_by_their_quiet_alone(self, log, clock):
        first = log.user()
        for _ in range(8):
            clock.now += QUIET_SECONDS - SOON
            log.user()
        log.keep()
        assert log.starts() == [first]

    def test_an_item_of_a_reply_starts_no_chat_however_late_it_comes(self, log, clock):
        first = log.user()
        clock.now += 2 * QUIET_SECONDS
        log.reply()
        assert log.starts() == [first]

    def test_a_thumb_is_the_users_word_and_the_chat_is_not_quiet_after_it(self, log, chats, clock):
        first = log.user()
        clock.now += QUIET_SECONDS - SOON
        chats.wrote()
        clock.now += 2 * SOON
        log.keep()
        assert log.starts() == [first]

    def test_how_each_chat_began_is_told(self, log, chats, clock):
        began = []
        chats.began = began.append
        log.user()
        clock.now += QUIET_SECONDS
        log.user()
        chats.new_chat()
        assert began == [chats_module.FIRST, chats_module.CLOCK, chats_module.BUTTON]

    def test_whoever_listens_is_told_when_a_chat_starts_and_not_when_an_item_joins_one(self, log, chats, clock):
        told = []
        chats.changed = lambda: told.append(log.starts())
        first = log.user()
        told.clear()
        log.reply()
        log.user("more")
        assert told == []
        clock.now += QUIET_SECONDS
        second = log.user()
        assert told == [[first, second]]


class TestTitles:
    def test_a_chat_is_called_by_the_first_line_of_its_first_message(self, log):
        log.user("Is the car charged?\nI leave at eight.")
        log.user("And the garage door?")
        assert log.titles() == ["Is the car charged?"]

    def test_a_chat_that_opens_without_words_takes_them_from_the_next_message(self, log):
        log.user("")       # a picture alone
        log.reply()
        log.user("What plant is this?")
        assert log.titles() == ["What plant is this?"]

    def test_a_reply_never_names_a_chat(self, log, chats, clock):
        log.user("")
        chats.added(99, clock.now, Arrival(block=False, wrote=False, words="It is a monstera."))
        assert log.titles() == [""]

    def test_a_long_first_line_is_cut_to_a_titles_length(self, log):
        log.user("word " * 60)
        (title,) = log.titles()
        assert title.startswith("word word") and len(title) <= TITLE_CHARS

    def test_a_chat_keep_opens_is_called_by_what_keep_said(self, log, clock):
        log.user("hello")
        clock.now += QUIET_SECONDS
        log.keep("The washing machine is done.")
        log.user("thanks")
        assert log.titles() == ["hello", "The washing machine is done."]

    def test_a_routine_notice_names_a_chat_only_until_something_else_is_said(self, log, chats):
        log.user("hello")
        chats.new_chat()
        log.routine("Server is up again.")
        assert log.titles() == ["hello", "Server is up again."]
        log.routine("Server is up again, once more.")
        assert log.titles() == ["hello", "Server is up again."]
        log.keep("The washing machine is done.")
        log.keep("The dryer is done.")
        assert log.titles() == ["hello", "The washing machine is done."]

    def test_a_routine_notice_leaves_the_name_a_message_gave(self, log):
        log.user("Is the car charged?")
        log.routine()
        log.keep("The washing machine is done.")
        assert log.titles() == ["Is the car charged?"]

    def test_a_chat_named_by_a_routine_notice_is_still_renamed_after_a_restart(self, log, chats, tmp_path, clock):
        log.routine("Server is up again.")
        chats.flush()
        again = Chats(tmp_path / "chats", clock)
        again.added(log.order + 1, clock.now, Arrival(block=True, words="The washing machine is done."))
        assert [chat["title"] for chat in again.before()[0]] == ["The washing machine is done."]


class TestTheButton:
    def test_it_starts_an_empty_chat_after_everything_there_is(self, log, chats):
        last = log.user()
        chat = chats.new_chat()
        assert chat["start"] > last and chat["title"] == ""
        assert log.all()[-1]["id"] == chat["id"] and len(log.all()) == 2

    def test_pressed_again_while_the_chat_is_empty_it_is_the_same_chat(self, log, chats):
        log.user()
        first = chats.new_chat()
        assert chats.new_chat() == first
        assert len(log.all()) == 2

    def test_pressed_in_a_list_with_nothing_in_it_the_first_message_lands_in_that_chat(self, log, chats):
        chat = chats.new_chat()
        message = log.user("hello")
        (only,) = log.all()
        assert (only["id"], only["start"], only["title"]) == (chat["id"], message, "hello")

    def test_the_chats_start_is_its_first_items_order_once_one_arrives(self, log, chats, clock):
        """An item that changed in between took a number: the start is where the chat's first
        item really stands, and when it appeared."""
        log.user()
        chat = chats.new_chat()
        log.changed()
        clock.now += HOUR
        message = log.user("a new matter")
        current = log.all()[-1]
        assert (current["id"], current["start"], current["at"]) == (chat["id"], message, clock.now)

    def test_what_arrives_after_it_lands_in_the_new_chat_however_soon(self, log, chats):
        first = log.user()
        chats.new_chat()
        second = log.user("a new matter")
        log.reply()
        assert log.starts() == [first, second]

    def test_an_empty_chat_waits_for_its_first_item_however_long(self, log, chats, clock):
        log.user()
        chat = chats.new_chat()
        clock.now += 5 * 24 * HOUR
        notice = log.keep()
        assert [(c["id"], c["start"]) for c in log.all()][-1] == (chat["id"], notice)
        assert len(log.all()) == 2


class TestTheReturn:
    """The app came on screen (`Chats.returned`): a chat long quiet is left behind."""

    def test_back_to_a_chat_long_quiet_an_empty_one_starts_after_everything_there_is(self, log, chats, clock):
        last = log.user()
        clock.now += QUIET_SECONDS
        chat = chats.returned()
        assert chat["start"] > last and chat["title"] == ""
        assert [c["id"] for c in log.all()][-1] == chat["id"] and len(log.all()) == 2

    def test_back_sooner_the_chat_in_progress_goes_on(self, log, chats, clock):
        log.user()
        (before,) = log.all()
        clock.now += QUIET_SECONDS - 1
        assert chats.returned()["id"] == before["id"] and len(log.all()) == 1

    def test_the_quiet_is_counted_from_the_chats_last_item_whoever_it_is_from(self, log, chats, clock):
        """What Keep sent an hour ago is not left behind, though the user's next message would start a chat."""
        first = log.user()
        clock.now += QUIET_SECONDS - SOON
        log.keep()
        clock.now += SOON
        assert chats.returned()["start"] == first and len(log.all()) == 1
        assert log.user() != first and len(log.all()) == 2

    def test_a_thumb_is_no_quiet(self, log, chats, clock):
        first = log.user()
        clock.now += QUIET_SECONDS
        chats.wrote()
        clock.now += SOON
        assert chats.returned()["start"] == first and len(log.all()) == 1

    def test_back_again_to_the_empty_chat_it_is_the_same_chat(self, log, chats, clock):
        log.user()
        clock.now += QUIET_SECONDS
        chat = chats.returned()
        clock.now += 3 * QUIET_SECONDS
        assert chats.returned() == chat and chats.new_chat() == chat
        assert len(log.all()) == 2

    def test_a_list_with_nothing_in_it_has_no_chat_to_come_back_to(self, chats):
        assert chats.returned() is None and chats.before() == ([], False)

    def test_what_arrives_after_it_lands_in_the_new_chat(self, log, chats, clock):
        first = log.user()
        clock.now += QUIET_SECONDS
        chat = chats.returned()
        notice = log.keep()
        assert log.starts() == [first, notice] and log.all()[-1]["id"] == chat["id"]

    def test_it_is_told_as_a_way_of_its_own_that_a_chat_began(self, log, chats, clock):
        began = []
        log.user()
        chats.began = began.append
        clock.now += QUIET_SECONDS - 1
        chats.returned()
        clock.now += 1
        chats.returned()
        assert began == [chats_module.RETURN]

    def test_whoever_listens_is_told_of_the_chat_it_starts_and_of_no_return_that_starts_none(self, log, chats, clock):
        first = log.user()
        told = []
        chats.changed = lambda: told.append(log.starts())
        chats.returned()
        assert told == []
        clock.now += QUIET_SECONDS
        chat = chats.returned()
        assert told == [[first, chat["start"]]]


class TestWhatTheAppsAreTold:
    def test_the_fields_of_a_chat_are_a_contract_with_the_apps(self, log, chats, clock):
        """`docs/plans/APP_CHATS_PLAN.md`, "The wire"."""
        started = clock.now
        first = log.user("Is the car charged?")
        clock.now += 60
        log.reply()
        (chat,) = log.all()
        assert set(chat) == {"id", "title", "start", "at", "last", "said", "by"}
        assert (chat["title"], chat["start"], chat["at"], chat["last"]) == ("Is the car charged?", first, started, clock.now)

    def test_an_empty_chat_has_no_title_and_its_last_is_when_it_started(self, log, chats, clock):
        log.user()
        clock.now += HOUR
        chat = chats.new_chat()
        assert (chat["title"], chat["at"], chat["last"]) == ("", clock.now, clock.now)

    def test_an_id_is_never_given_twice(self, log, chats, clock):
        for _ in range(5):
            log.user()
            clock.now += QUIET_SECONDS
        assert len({chat["id"] for chat in log.all()}) == 5

    def five_chats(self, log, clock) -> list[int]:
        starts = []
        for _ in range(5):
            starts.append(log.user())
            log.reply()
            clock.now += QUIET_SECONDS
        return starts

    def test_the_chats_before_a_start_come_newest_first(self, log, chats, clock):
        starts = self.five_chats(log, clock)
        found, more = chats.before(starts[3])
        assert [chat["start"] for chat in found] == starts[2::-1] and not more

    def test_a_page_says_whether_there_are_older_chats_still(self, log, chats, clock):
        starts = self.five_chats(log, clock)
        page, more = chats.before(limit=2)
        assert [chat["start"] for chat in page] == [starts[4], starts[3]] and more
        page, more = chats.before(page[-1]["start"], limit=2)
        assert [chat["start"] for chat in page] == [starts[2], starts[1]] and more
        page, more = chats.before(page[-1]["start"], limit=2)
        assert [chat["start"] for chat in page] == [starts[0]] and not more

    def test_nothing_is_before_the_first_chat(self, log, chats, clock):
        starts = self.five_chats(log, clock)
        assert chats.before(starts[0]) == ([], False)

    def test_the_chats_of_a_log_are_the_one_its_oldest_item_is_in_and_every_later_one(self, log, chats, clock):
        starts = self.five_chats(log, clock)
        reply_in_the_third = starts[2] + 1
        assert [chat["start"] for chat in chats.listed(reply_in_the_third)] == starts[2:]
        assert [chat["start"] for chat in chats.listed(starts[0])] == starts

    def test_a_chat_is_found_with_the_orders_it_runs_between(self, log, chats, clock):
        starts = self.five_chats(log, clock)
        second, last = log.all()[1], log.all()[-1]
        assert chats.find(second["id"]) == (second, starts[1], starts[2], False)
        assert chats.find(last["id"])[1:3] == (starts[4], None)
        assert chats.find("0" * 32) is None


class TestTheArchive:
    def test_the_chat_in_progress_is_never_due_however_old(self, log, chats, clock):
        log.user()
        clock.now += 30 * 24 * HOUR
        assert chats.due() == []

    def test_a_closed_chat_is_due_a_day_after_its_last_item(self, log, chats, clock):
        first = log.user()
        log.reply()
        clock.now += QUIET_SECONDS
        second = log.user()
        closed = log.all()[0]["id"]
        clock.now += SETTLE_SECONDS - QUIET_SECONDS - 1
        assert chats.due() == []
        clock.now += 1
        assert chats.due() == [(closed, first, second)]

    def test_it_is_due_at_once_when_the_pass_has_been_over_the_chat_after_it(self, log, chats, clock):
        """The pass's one chance to join the two is over."""
        first = log.user("dinner")
        clock.now += QUIET_SECONDS
        second = log.user("the car")
        assert chats.due() == []
        log.recut([(first, "Dinner"), (second, "The car")])
        assert [due[0] for due in chats.due()] == [log.all()[0]["id"]]

    def test_the_pass_over_a_chat_alone_does_not_close_it_to_the_one_that_comes_after(self, log, chats, clock):
        first = log.user("dinner")
        log.recut([(first, "Dinner")])
        clock.now += QUIET_SECONDS
        log.user("more about dinner")
        assert chats.due() == [], "the pass has not read the new chat yet: it may still join the two"

    def test_a_chat_closed_by_the_button_waits_for_the_pass_over_what_is_written_next(self, log, chats, clock):
        first = log.user("dinner")
        log.recut([(first, "Dinner")])
        chats.new_chat()
        assert chats.due() == []
        second = log.user("the car")
        assert chats.due() == []
        log.recut([(second, "The car")])
        assert [due[1] for due in chats.due()] == [first]

    def test_what_is_due_ends_at_the_first_chat_that_is_not(self, log, chats, clock):
        first = log.user()
        clock.now += SETTLE_SECONDS
        second = log.user()
        clock.now += QUIET_SECONDS
        third = log.user()
        assert chats.due() == [(log.all()[0]["id"], first, second)]
        clock.now += SETTLE_SECONDS
        assert [due[1] for due in chats.due()] == [first, second]
        assert third not in [due[1] for due in chats.due()]

    @pytest.fixture
    def archived(self, log, chats, clock):
        """A closed chat in the archive, and the chat in progress after it."""
        log.user("Is the car charged?")
        log.reply()
        clock.now += SETTLE_SECONDS
        log.user("And the door?")
        (chat_id, start, end), = chats.due()
        items = [{"id": "bubble-1", "kind": "user", "order": start, "text": "Is the car charged?"},
                 {"id": "reply-1", "kind": "assistant", "order": start + 1, "html": "78 %."}]
        assert chats.archive(chat_id, items)
        return chat_id, items

    def test_an_archived_chat_is_read_from_the_archive(self, chats, archived):
        chat_id, items = archived
        assert chats.archived_items(chat_id) == items
        assert chats.find(chat_id)[3] is True

    def test_a_chat_archived_before_the_rows_said_what_was_said_last_is_read_from_the_archive(self, tmp_path, clock):
        chats = Chats(tmp_path / "said", clock, said=lambda item: item.get("text") or item.get("html") or "")
        log = Log(chats, clock)
        start = log.user("Is the car charged?")
        log.reply()
        clock.now += SETTLE_SECONDS
        log.user("And the door?")
        (chat_id, _, _), = chats.due()
        assert chats.archive(chat_id, [{"id": "bubble-1", "kind": "user", "order": start, "text": "Is the car charged?"},
                                       {"id": "reply-1", "kind": "assistant", "order": start + 1, "html": "78 %."},
                                       {"id": "command-1", "kind": "command", "order": start + 2}])
        listed, _ = chats.before()
        assert [(chat["by"], chat["said"]) for chat in listed] == [("", ""), ("keep", "78 %.")]

    def test_how_many_are_archived_is_counted(self, log, chats, clock):
        assert chats.archived() == 0
        for _ in range(3):
            log.user()
            clock.now += SETTLE_SECONDS
        for chat_id, _, _ in chats.due():
            chats.archive(chat_id, [])
        assert chats.archived() == 2, "every chat but the one in progress"

    def test_it_is_not_due_again(self, chats, archived, clock):
        clock.now += 10 * SETTLE_SECONDS
        assert chats.due() == []

    def test_the_transcript_may_let_go_of_its_items_and_of_no_others(self, log, chats, archived):
        first, second = log.starts()
        end, last = chats.archived_span(first + 1)
        assert end == second and last == log.all()[0]["last"]
        assert chats.archived_span(second) is None

    def test_the_chat_in_progress_cannot_be_archived(self, log, chats, archived):
        assert chats.archive(log.all()[-1]["id"], []) is False
        assert chats.find(log.all()[-1]["id"])[3] is False

    def test_it_is_there_after_a_restart_with_everything_else(self, log, chats, archived, tmp_path, clock):
        chat_id, items = archived
        chats.flush()
        again = Chats(tmp_path / "chats", clock)
        assert not again.fresh
        assert again.before() == chats.before()
        assert again.find(chat_id)[3] is True and again.archived_items(chat_id) == items

    def test_a_chat_the_archive_does_not_hold_has_no_archived_items(self, log, chats, archived):
        assert chats.archived_items("0" * 32) is None
        assert chats.archived_items(log.all()[-1]["id"]) is None, "the chat in progress is in the log alone"

    def test_a_chat_that_cannot_be_written_stays_as_it_is(self, log, chats, clock, tmp_path):
        log.user("Is the car charged?")
        clock.now += SETTLE_SECONDS
        log.user("And the door?")
        (chat_id, start, _), = chats.due()
        (tmp_path / "chats").mkdir()
        (tmp_path / "chats" / archive_module.FILE_NAME).write_bytes(b"no database at all, " * 100)
        assert chats.archive(chat_id, [{"id": "bubble-1", "kind": "user", "order": start}]) is False
        assert chats.find(chat_id)[3] is False and [due[0] for due in chats.due()] == [chat_id]

    def test_chats_kept_nowhere_archive_nothing(self, clock):
        chats = Chats(None, clock)
        log = Log(chats, clock)
        log.user()
        clock.now += SETTLE_SECONDS
        log.user()
        assert chats.due() == []

    def test_wiped_they_leave_nothing_on_disk_and_write_nothing_back(self, log, chats, archived, tmp_path):
        chats.flush()
        chats.wiped()
        log.user("after the wipe")
        chats.new_chat()
        chats.flush()
        assert not (tmp_path / "chats").exists()
        assert len(log.all()) == 3, "whoever is listening still has them"

    def test_dropped_they_hand_back_the_items_of_every_archived_chat_and_are_gone(self, chats, archived, tmp_path):
        _, items = archived
        assert chats.drop() == items
        assert not (tmp_path / "chats").exists() and chats.before() == ([], False)

    def test_an_index_that_cannot_be_read_starts_the_chats_anew(self, log, chats, tmp_path, clock):
        log.user()
        chats.flush()
        (tmp_path / "chats" / chats_module.INDEX_NAME).write_text("{not json")
        again = Chats(tmp_path / "chats", clock)
        assert again.fresh and again.before() == ([], False)


def text_of(item: dict) -> str:
    """What a search reads of an item in these tests: a message's text."""
    return item.get("text", "")


def message(order: int, at: float, text: str) -> dict:
    return {"id": f"bubble-{order}", "kind": "user", "order": order, "at": at, "text": text}


class TestFromBeforeTheArchive:
    """An install from before `chats.db` kept each archived chat in `<chat id>.json`."""

    @pytest.fixture
    def old(self, log, chats, clock, tmp_path):
        """An old install's folder: the index naming an archived chat, its items in a file of
        the chat's own and no archive. (the folder, the chat's id, its items)"""
        first = log.user("Is the car charged?")
        log.reply()
        clock.now += SETTLE_SECONDS
        log.user("And the door?")
        (chat_id, start, _), = chats.due()
        items = [message(first, 1_000_000.0, "Is the car charged?"),
                 {"id": "reply-1", "kind": "assistant", "order": start + 1, "html": "78 %.", "final": True}]
        assert chats.archive(chat_id, items)
        chats.flush()
        folder = tmp_path / "chats"
        (folder / archive_module.FILE_NAME).unlink()
        (folder / f"{chat_id}.json").write_text(json.dumps({"chat": chats.find(chat_id)[0], "items": items}))
        return folder, chat_id, items

    def test_an_archived_chats_file_is_taken_into_the_archive_and_gone(self, old, clock):
        folder, chat_id, items = old
        again = Chats(folder, clock, said=text_of)
        assert again.archived_items(chat_id) == items
        assert not (folder / f"{chat_id}.json").exists()
        assert (folder / archive_module.FILE_NAME).is_file()

    def test_what_it_held_is_found_by_a_search_from_then_on(self, old, clock):
        folder, chat_id, items = old
        again = Chats(folder, clock, said=text_of)
        (hit,), more = again.search(Query("charged"), [])
        assert (hit["item"], hit["chat"]["id"], more) == (items[0]["id"], chat_id, False)

    def test_the_start_after_that_finds_nothing_left_to_take_in(self, old, clock):
        folder, chat_id, items = old
        Chats(folder, clock)
        again = Chats(folder, clock)
        assert again.archived_items(chat_id) == items
        assert sorted(path.name for path in folder.iterdir()) == sorted([archive_module.FILE_NAME, chats_module.INDEX_NAME])

    def test_the_file_of_a_chat_the_index_does_not_call_archived_is_left(self, old, log, clock):
        folder, _, _ = old
        current = log.all()[-1]["id"]
        (folder / f"{current}.json").write_text(json.dumps({"items": [{"id": "stray", "kind": "user", "order": 99}]}))
        again = Chats(folder, clock)
        assert (folder / f"{current}.json").is_file()
        assert again.archived_items(current) is None and again.find(current)[3] is False

    def test_a_file_that_cannot_be_read_is_left_where_it_is(self, old, clock):
        folder, chat_id, _ = old
        (folder / f"{chat_id}.json").write_text("{not json")
        again = Chats(folder, clock)
        assert (folder / f"{chat_id}.json").read_text() == "{not json"
        assert again.archived_items(chat_id) is None

    def test_a_file_that_is_no_chats_is_not_looked_at(self, old, clock):
        folder, chat_id, _ = old
        (folder / "notes.json").write_text('{"items": ["not a chat"]}')
        Chats(folder, clock)
        assert (folder / "notes.json").is_file() and not (folder / f"{chat_id}.json").exists()

    def test_a_file_stays_while_the_archive_cannot_take_it(self, old, clock):
        folder, chat_id, items = old
        (folder / archive_module.FILE_NAME).write_bytes(b"no database at all, " * 100)
        again = Chats(folder, clock)
        assert json.loads((folder / f"{chat_id}.json").read_text())["items"] == items
        assert again.archived_items(chat_id) is None

    def test_the_orders_do_not_start_over_when_the_index_is_lost_and_the_archive_is_there(self, log, chats, clock, tmp_path):
        """An archived item holds its order for good: a list that counted from one again would
        write a new chat over it."""
        first = log.user("Is the car charged?")
        clock.now += SETTLE_SECONDS
        log.user("And the door?")
        (chat_id, _, _), = chats.due()
        chats.archive(chat_id, [message(first, clock.now, "Is the car charged?"),
                                message(first + 40, clock.now, "a late item of the same chat")])
        (tmp_path / "chats" / chats_module.INDEX_NAME).unlink()
        again = Chats(tmp_path / "chats", clock)
        assert again.fresh and again.top == first + 40
        assert again.new_chat()["start"] > first + 40


class TestSearch:
    """`Chats.search`: the archived chats through their index, the items still in the log as
    they are handed over, and the titles (`docs/plans/APP_CHATS_PLAN.md`)."""

    @pytest.fixture
    def chats(self, tmp_path, clock):
        return Chats(tmp_path / "chats", clock, said=text_of)

    def chat(self, log, clock, *texts, title=None) -> list[dict]:
        """A chat of the user's messages, the next one a day later: its items."""
        items = []
        for number, text in enumerate(texts):
            order = log.user(title if title is not None and number == 0 else text)
            items.append(message(order, clock.now, text))
            clock.now += 60
        clock.now += SETTLE_SECONDS
        return items

    def archive_closed(self, chats, items: list[dict]) -> None:
        for chat_id, start, end in chats.due():
            assert chats.archive(chat_id, [item for item in items if start <= item["order"] < end])

    def answering(self, query: Query, items: list[dict]) -> list[tuple[dict, str]]:
        """The items the transcript would hand over: the ones in the log that answer."""
        return [(item, item["text"]) for item in items if query.finds(item["text"])]

    @pytest.fixture
    def three(self, log, chats, clock):
        """Two archived chats and the one in progress. (archived items, items in the log)"""
        archived = self.chat(log, clock, "Is the car charged?", "Charge it to 80 % then")
        archived += self.chat(log, clock, "Book the car service", "And the dentist for Ingeborg")
        live = self.chat(log, clock, "Where is the car now?")
        self.archive_closed(chats, archived)
        assert chats.archived() == 2
        return archived, live

    def test_the_hits_are_newest_first_whether_archived_or_still_in_the_log(self, chats, three):
        archived, live = three
        query = Query("car")
        hits, more = chats.search(query, self.answering(query, live))
        assert [hit["order"] for hit in hits] == [live[0]["order"], archived[2]["order"], archived[0]["order"]]
        assert more is False

    def test_a_hit_names_the_chat_its_item_is_in(self, log, chats, three):
        archived, live = three
        query = Query("car")
        hits, _ = chats.search(query, self.answering(query, live))
        assert [hit["chat"]["id"] for hit in hits] == [chat["id"] for chat in log.all()[::-1]]
        assert [hit["item"] for hit in hits] == [live[0]["id"], archived[2]["id"], archived[0]["id"]]

    def test_every_word_has_to_be_in_the_one_message(self, chats, three):
        archived, _ = three
        hits, _ = chats.search(Query("ingeborg dentist"), [])
        assert [hit["item"] for hit in hits] == [archived[3]["id"]]
        assert chats.search(Query("dentist charged"), []) == ([], False)

    def test_limit_and_before_page_through_the_hits(self, chats, three):
        archived, live = three
        query = Query("car")
        handed = self.answering(query, live)
        newest, more = chats.search(query, handed, limit=2)
        assert [hit["order"] for hit in newest] == [live[0]["order"], archived[2]["order"]] and more is True
        older, more = chats.search(query, handed, before=newest[-1]["order"], limit=2)
        assert [hit["order"] for hit in older] == [archived[0]["order"]] and more is False
        assert chats.search(query, handed, before=older[-1]["order"]) == ([], False)

    def test_a_page_is_never_longer_than_the_most_a_search_hands_over(self, log, chats, clock, monkeypatch):
        monkeypatch.setattr(chats_module, "MAX_SEARCH_PAGE", 3)
        items = self.chat(log, clock, *["Is the car charged?"] * 5)
        query = Query("car")
        hits, more = chats.search(query, self.answering(query, items), limit=50)
        assert len(hits) == 3 and more is True

    def test_a_hits_fields_are_a_contract_with_the_apps(self, chats, three):
        archived, live = three
        query = Query("car")
        hits, _ = chats.search(query, self.answering(query, live))
        for hit, item in zip(hits, [live[0], archived[2], archived[0]]):
            assert set(hit) == {"chat", "item", "order", "at", "kind", "snippet"}
            assert set(hit["chat"]) == {"id", "title", "start", "at", "last", "said", "by"}
            assert (hit["item"], hit["order"], hit["at"], hit["kind"]) == (item["id"], item["order"], item["at"], "user")
            assert "".join(span["text"] for span in hit["snippet"]) == item["text"]
            assert [span["text"] for span in hit["snippet"] if span.get("hit")] == ["car"]

    def test_a_chat_whose_title_answers_and_none_of_whose_items_does_is_a_hit_itself(self, log, chats, clock):
        """Kind `chat`, no item, at the chat's start: a contract with the apps."""
        items = self.chat(log, clock, "Byt till vinterdäck på lördag", title="Winter tyres")
        items += self.chat(log, clock, "What is for dinner?")
        self.archive_closed(chats, items)
        first = log.all()[0]
        (hit,), more = chats.search(Query("tyres"), [])
        assert set(hit) == {"chat", "item", "order", "at", "kind", "snippet"}
        assert (hit["kind"], hit["item"], hit["order"], hit["at"]) == ("chat", None, first["start"], first["at"])
        assert hit["chat"] == first and more is False
        assert [span["text"] for span in hit["snippet"] if span.get("hit")] == ["tyres"]

    def test_a_chat_with_an_item_that_answers_is_not_a_hit_for_its_title_as_well(self, log, chats, clock):
        items = self.chat(log, clock, "Winter tyres on Saturday?", "Yes, the tyres are booked")
        items += self.chat(log, clock, "What is for dinner?")
        self.archive_closed(chats, items)
        assert log.titles()[0] == "Winter tyres on Saturday?"
        hits, _ = chats.search(Query("tyres"), [])
        assert [(hit["kind"], hit["item"]) for hit in hits] == [("user", items[1]["id"]), ("user", items[0]["id"])]

    def test_the_chat_in_progress_is_a_hit_for_its_title_too_unless_an_item_of_it_answers(self, log, chats, clock):
        items = self.chat(log, clock, "Byt till vinterdäck på lördag", title="Winter tyres")
        (only,) = log.all()
        (hit,), _ = chats.search(Query("winter"), [])
        assert (hit["kind"], hit["chat"]["id"], hit["order"]) == ("chat", only["id"], only["start"])
        (hit,), _ = chats.search(Query("vinter"), self.answering(Query("vinter"), items))
        assert (hit["kind"], hit["item"]) == ("user", items[0]["id"])

    def test_titles_and_items_are_one_list_newest_first(self, log, chats, clock):
        items = self.chat(log, clock, "Is the car charged?")
        items += self.chat(log, clock, "Boka service på lördag", title="The car service")
        items += self.chat(log, clock, "Where is the car now?")
        self.archive_closed(chats, items)
        query = Query("car")
        hits, _ = chats.search(query, self.answering(query, items[2:]))
        assert [hit["kind"] for hit in hits] == ["user", "chat", "user"]
        assert [hit["order"] for hit in hits] == sorted((hit["order"] for hit in hits), reverse=True)
        older, _ = chats.search(query, self.answering(query, items[2:]), before=hits[0]["order"], limit=1)
        assert [hit["kind"] for hit in older] == ["chat"]

    def test_chats_kept_nowhere_are_searched_in_what_the_log_holds(self, clock):
        chats = Chats(None, clock, said=text_of)
        log = Log(chats, clock)
        items = self.chat(log, clock, "Is the car charged?", "And the door?")
        query = Query("door")
        (hit,), more = chats.search(query, self.answering(query, items))
        assert (hit["item"], hit["chat"]["id"], more) == (items[1]["id"], log.all()[0]["id"], False)
        (hit,), _ = chats.search(Query("charged"), [])
        assert hit["kind"] == "chat", "the title is the chats' own, whatever the log handed over"

    def test_a_list_with_no_chat_has_nothing_to_find(self, chats):
        assert chats.search(Query("car"), []) == ([], False)

    def test_the_log_is_read_from_the_first_chat_that_is_not_archived(self, log, chats, three):
        assert chats.live_from() == log.starts()[-1]

    def test_a_list_with_no_chat_has_nothing_of_the_log_to_read(self, chats):
        assert chats.live_from() is None

    def test_wiped_no_item_of_an_archived_chat_is_found_any_more(self, chats, three):
        """The chats stay in memory for whoever is listening, so their titles still answer."""
        _, live = three
        chats.wiped()
        query = Query("car")
        hits, _ = chats.search(query, self.answering(query, live))
        assert [hit["item"] for hit in hits if hit["kind"] != "chat"] == [live[0]["id"]]


class TestAgainstTheLogAtStart:
    def test_a_chat_whose_items_are_all_gone_is_gone_unless_it_is_archived(self, log, chats, clock, tmp_path):
        first = log.user()
        clock.now += SETTLE_SECONDS
        second = log.user()
        (chat_id, _, _), = chats.due()
        chats.archive(chat_id, [{"id": "bubble-1", "kind": "user", "order": first}])
        clock.now += QUIET_SECONDS
        third = log.user()
        clock.now += QUIET_SECONDS
        fourth = log.user()
        chats.reconcile([fourth])       # the log lost what the second and the third chat held
        assert log.starts() == [first, fourth]
        assert second not in log.starts() and third not in log.starts()

    def test_the_chat_in_progress_is_empty_again_when_its_items_are_gone(self, log, chats, clock):
        """The log was saved behind the index: the next item is that chat's first."""
        first = log.user("one")
        clock.now += QUIET_SECONDS
        log.user("two")
        current = log.all()[-1]["id"]
        chats.reconcile([first])
        assert log.titles() == ["one", ""]
        message = log.user("two, again")
        assert [(chat["id"], chat["start"], chat["title"]) for chat in log.all()][-1] == (current, message, "two, again")

    def test_a_new_chat_never_starts_under_an_item_the_log_holds(self, chats):
        """The index was saved behind the log: the log's orders count."""
        chats.added(1, 0.0, Arrival(block=True, wrote=True, words="hi"))
        chats.reconcile([1, 2, 7])
        assert chats.top == 7 and chats.new_chat()["start"] > 7


class TestTheIdlePass:
    """What `Chats` hands the pass to read (`stretch`) and takes back from it (`recut`)."""

    def test_there_is_nothing_to_read_until_the_user_has_written(self, log, chats):
        log.keep()
        log.keep()
        assert chats.stretch(60) is None and chats.waiting() is None

    def test_it_reads_the_blocks_since_its_last_run_and_no_reply_item(self, log, chats, clock):
        first = log.user()
        log.reply()
        notice = log.keep()
        stretch = chats.stretch(60)
        assert [(block["order"], block["user"]) for block in stretch.blocks] == [(first, True), (notice, False)]
        assert chats.waiting() == clock.now

    def test_a_stretch_longer_than_it_reads_is_read_from_its_end(self, log, chats):
        orders = [log.user() for _ in range(5)]
        assert [block["order"] for block in chats.stretch(2).blocks] == orders[-2:]

    def test_once_read_a_stretch_is_not_read_again_until_the_user_writes(self, log, chats):
        first = log.user()
        log.recut([(first, "Dinner")])
        log.keep()
        assert chats.stretch(60) is None and chats.waiting() is None
        again = log.user()
        assert [block["order"] for block in chats.stretch(60).blocks][-1] == again

    def test_a_cut_starts_a_chat_at_the_block_with_its_title_and_its_times(self, log, chats, clock):
        began = []
        first = log.user("what is for dinner?")
        log.reply()
        clock.now += 600
        second = log.user("is the car charged?")
        clock.now += 60
        log.reply()
        chats.began = began.append
        assert log.recut([(first, "Dinner"), (second, "The car")]) == 1
        dinner, car = log.all()
        assert (dinner["title"], dinner["start"], dinner["last"]) == ("Dinner", first, clock.now - 660)
        assert (car["title"], car["start"], car["at"], car["last"]) == ("The car", second, clock.now - 60, clock.now)
        assert began == [chats_module.PASS]

    def test_a_cut_of_the_clock_the_answer_leaves_out_joins_the_two_under_the_earlier_id(self, log, chats, clock):
        first = log.user("the trip to Lisbon")
        clock.now += QUIET_SECONDS
        log.user("which hotel was it?")
        earlier = log.all()[0]["id"]
        assert log.recut([(first, "Lisbon trip")]) == 0
        (only,) = log.all()
        assert (only["id"], only["title"], only["start"], only["last"]) == (earlier, "Lisbon trip", first, clock.now)

    def test_a_first_chat_that_carries_on_the_one_in_front_joins_it(self, log, chats, clock):
        first = log.user("the trip to Lisbon")
        log.recut([(first, "Lisbon trip")])
        front = log.all()[0]["id"]
        clock.now += QUIET_SECONDS
        second = log.user("which hotel was it?")
        assert chats.stretch(60).front["id"] == front
        log.recut([(second, "Hotel")], continues=True)
        (only,) = log.all()
        assert (only["id"], only["title"], only["last"]) == (front, "Lisbon trip", clock.now)

    def test_one_that_does_not_carry_on_stays_a_chat_of_its_own(self, log, chats, clock):
        first = log.user("the trip to Lisbon")
        log.recut([(first, "Lisbon trip")])
        clock.now += QUIET_SECONDS
        second = log.user("is the car charged?")
        log.recut([(second, "The car")], continues=False)
        assert log.titles() == ["Lisbon trip", "The car"] and log.starts() == [first, second]

    def test_a_chat_in_front_that_no_pass_has_named_takes_the_title_of_what_carries_it_on(self, log, chats, clock):
        first = log.user("the trip")
        clock.now += QUIET_SECONDS
        second = log.user("which hotel was it?")
        stretch = chats.stretch(1)      # of a stretch longer than the pass reads, the end
        assert stretch.front["title"] == "the trip"
        log.recut([(second, "Lisbon hotel")], continues=True, stretch=stretch)
        (only,) = log.all()
        assert (only["start"], only["title"]) == (first, "Lisbon hotel")

    def test_more_written_into_a_chat_the_pass_has_read_may_be_cut_off_it_or_left_in_it(self, log, chats, clock):
        first = log.user("the trip to Lisbon")
        log.recut([(first, "Lisbon trip")])
        clock.now += SOON
        second = log.user("is the car charged?")
        stretch = chats.stretch(60)
        assert stretch.front["title"] == "Lisbon trip" and [block["order"] for block in stretch.context] == [first]
        log.recut([(second, "The car")], continues=True, stretch=stretch)
        assert log.starts() == [first]
        clock.now += SOON
        third = log.user("and the garage door?")
        assert log.recut([(third, "The garage")], continues=False) == 1
        assert log.starts() == [first, third] and log.titles() == ["Lisbon trip", "The garage"]

    def test_a_cut_the_button_made_stays_and_an_answer_without_it_is_refused_whole(self, log, chats, clock):
        first = log.user("what is for dinner?")
        chats.new_chat()
        second = log.user("and for dessert?")
        third = log.user("is the car charged?")
        before = log.all()
        with pytest.raises(Refused):
            log.recut([(first, "Dinner"), (third, "The car")])
        assert log.all() == before
        log.recut([(first, "Dinner"), (second, "Dessert")])
        assert log.titles() == ["Dinner", "Dessert"]

    def test_a_chat_the_button_started_never_carries_on_the_one_in_front(self, log, chats, clock):
        first = log.user("what is for dinner?")
        log.recut([(first, "Dinner")])
        chats.new_chat()
        second = log.user("and for dessert?")
        log.recut([(second, "Dessert")], continues=True)
        assert log.starts() == [first, second] and log.titles() == ["Dinner", "Dessert"]

    def test_a_chat_a_return_started_is_the_passs_to_join_to_the_one_in_front(self, log, chats, clock):
        """Unlike the button's: nobody asked for that cut, and a follow-up belongs to its chat."""
        first = log.user("what is for dinner?")
        log.recut([(first, "Dinner")])
        clock.now += QUIET_SECONDS
        chats.returned()
        second = log.user("and for dessert?")
        assert log.starts() == [first, second]
        log.recut([(second, "Dessert")], continues=True)
        assert log.starts() == [first]

    def test_a_chat_a_return_started_stands_when_the_pass_finds_a_new_matter_in_it(self, log, chats, clock):
        first = log.user("what is for dinner?")
        log.recut([(first, "Dinner")])
        clock.now += QUIET_SECONDS
        chat = chats.returned()
        second = log.user("is the car charged?")
        log.recut([(second, "The car")])
        assert log.starts() == [first, second] and log.titles() == ["Dinner", "The car"]
        assert log.all()[-1]["id"] == chat["id"]

    def test_a_button_chat_whose_first_item_is_part_of_a_reply_can_still_be_read(self, log, chats):
        """The reply to a thumb lands first in the new chat: the pass must find the button's cut there."""
        first = log.user("what is for dinner?")
        chats.new_chat()
        opening = log.reply()
        log.user("is the car charged?")
        log.recut([(first, "Dinner"), (opening, "The car")])
        assert log.starts() == [first, opening] and log.titles() == ["Dinner", "The car"]

    def test_an_empty_chat_the_button_made_is_left_where_it_is(self, log, chats):
        first = log.user("what is for dinner?")
        second = log.user("is the car charged?")
        empty = chats.new_chat()
        log.recut([(first, "Dinner"), (second, "The car")])
        assert [chat["id"] for chat in log.all()][-1] == empty["id"] and len(log.all()) == 3

    @pytest.mark.parametrize("answer", [
        lambda first, reply, second: [],
        lambda first, reply, second: [(second, "The car")],
        lambda first, reply, second: [(first, "Dinner"), (reply, "A reply")],
        lambda first, reply, second: [(second, "The car"), (first, "Dinner")],
        lambda first, reply, second: [(first, "Dinner"), (first, "Dinner again")],
    ], ids=["no chat at all", "not from the first block", "a cut off a block start", "out of order", "one block twice"])
    def test_an_answer_that_does_not_cut_at_the_blocks_it_was_given_is_refused_whole(self, log, chats, answer):
        first, reply, second = log.user("what is for dinner?"), log.reply(), log.user("is the car charged?")
        before = log.all()
        with pytest.raises(Refused):
            log.recut(answer(first, reply, second))
        assert log.all() == before and chats.stretch(60) is not None, "the stretch is read again by a later run"

    def test_an_answer_for_chats_that_have_changed_since_is_stale(self, log, chats, clock):
        first = log.user("what is for dinner?")
        stretch = chats.stretch(60)
        chats.new_chat()
        with pytest.raises(Stale):
            log.recut([(first, "Dinner")], stretch=stretch)
        assert log.titles()[0] == "what is for dinner?"

    def test_what_was_written_while_the_pass_read_is_left_for_the_next_one(self, log, chats, clock):
        first = log.user("what is for dinner?")
        stretch = chats.stretch(60)
        late = log.user("is the car charged?")
        log.recut([(first, "Dinner")], stretch=stretch)
        assert log.titles() == ["Dinner"]
        assert [block["order"] for block in chats.stretch(60).blocks] == [late]

    def test_the_last_chat_is_quiet_by_its_own_users_words_after_a_cut(self, log, chats, clock):
        """Cut off behind the user's last message, what Keep sent is a chat they have not written in."""
        first = log.user("what is for dinner?")
        clock.now += SOON
        notice = log.keep("The washing machine is done.")
        log.recut([(first, "Dinner"), (notice, "Laundry")])
        clock.now += 3 * QUIET_SECONDS
        log.keep("The dryer is done.")
        assert log.starts() == [first, notice]

    def test_a_thumb_since_the_cut_still_counts_for_the_last_chat(self, log, chats, clock):
        first = log.user("what is for dinner?")
        clock.now += SOON
        notice = log.keep("The washing machine is done.")
        clock.now += SOON
        chats.wrote()
        log.recut([(first, "Dinner"), (notice, "Laundry")])
        clock.now += QUIET_SECONDS
        late = log.keep("The dryer is done.")
        assert log.starts() == [first, notice, late]

    def test_an_archived_chat_is_never_the_one_in_front(self, log, chats, clock):
        first = log.user("the trip to Lisbon")
        clock.now += SETTLE_SECONDS
        second = log.user("which hotel was it?")
        (chat_id, start, end), = chats.due()
        chats.archive(chat_id, [])
        stretch = chats.stretch(60)
        assert stretch.front is None and [block["order"] for block in stretch.blocks] == [second]
        log.recut([(second, "Hotel")], continues=True, stretch=stretch)
        assert log.starts() == [first, second]
