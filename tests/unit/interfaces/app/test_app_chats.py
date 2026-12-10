"""The app transport and the chats its lists are cut into (`docs/plans/APP_CHATS_PLAN.md`):
which new item a chat may start at, the new-chat button, a list from before chats, what is
archived when, and the idle pass's timer — whose body the tests run themselves."""
import shutil

import pytest

from assistant import Destinations
from assistant.AssistantEvents import Done, RoundEnd
from interfaces.app import Chats as chats_module
from interfaces.app import Transcript as transcript_module
from interfaces.app.AppTransport import CONVERSATION, AppTransport, ChatRefused, conversation_of
from interfaces.app.Chats import IDLE_SECONDS, QUIET_SECONDS, SETTLE_SECONDS
from interfaces.app.ChatSplitter import ChatSplitter
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.interfaces.app.chatting import Clock, ScriptedLLM, answer, chats_of, items_of, turn
from tests.unit.interfaces.app.household import IPAD
from tests.unit.interfaces.chat.fakes import FakeAssistant, wait_until

HOUR = 3600.0
SOON = QUIET_SECONDS / 4    # a pause well inside the quiet that starts a chat


@pytest.fixture(autouse=True)
def a_clean_process():
    ChatHub.reset_instance()
    Destinations.clear()
    yield
    ChatHub.reset_instance()
    Destinations.clear()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def transcript(tmp_path, clock):
    return Transcript(tmp_path, autosave=False, clock=clock)


@pytest.fixture
def transport(transcript, llm):
    return AppTransport(transcript, splitter=ChatSplitter(llm))


@pytest.fixture
def started(transport):
    """The transport serving, on a hub whose assistant answers every message with one line."""
    hub = ChatHub()
    hub.assistant = FakeAssistant([RoundEnd("Done."), Done("Done.")])
    hub.register(transport)
    transport.start(hub)
    yield transport
    transport.stop()
    hub.stop()


def ids(transport, chat, conversation=CONVERSATION) -> list[str]:
    return [item["id"] for item in items_of(transport, chat, conversation)]


def kinds(transport, chat) -> list[str]:
    return [item["kind"] for item in items_of(transport, chat)]


class TestWhereAChatMayStart:
    def test_a_message_after_a_long_pause_starts_a_chat_and_its_reply_stays_with_it(self, transport, clock):
        turn(transport, "Is the car charged?", reply="78 %.")
        clock.now += QUIET_SECONDS
        turn(transport, "What is for dinner?", reply="Pasta.", command="Reading the meal plan")
        first, second = chats_of(transport)
        assert kinds(transport, first) == ["user", "assistant"]
        assert kinds(transport, second) == ["user", "command", "assistant"]

    def test_a_reply_that_takes_longer_than_the_pause_starts_no_chat(self, transport, clock):
        message = transport.transcript.upsert("bubble-1", "user", text="Research the heat pump.", images=[])
        transport.reply_started(CONVERSATION)
        clock.now += QUIET_SECONDS
        transport.send_command_line(CONVERSATION, "Searching the web")
        transport.send_text(CONVERSATION, "Still looking.")
        transport.begin_draft(CONVERSATION).finalize("Here is what I found.")
        transport.reply_finished(CONVERSATION)
        (only,) = chats_of(transport)
        assert ids(transport, only)[0] == message and len(ids(transport, only)) == 4

    def test_what_keep_sends_on_its_own_into_a_quiet_list_starts_one(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += QUIET_SECONDS
        transport.send_text(CONVERSATION, "The washing machine is done.")
        transport.send_photo(CONVERSATION, b"not a picture", "The driveway")
        first, second = chats_of(transport)
        assert kinds(transport, second) == ["notice", "media"] and second["title"] == "The washing machine is done."

    def test_while_the_user_is_away_what_keep_sends_collects_in_one_chat(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += QUIET_SECONDS
        for _ in range(4):
            clock.now += HOUR
            transport.send_text(CONVERSATION, "The washing machine is done.")
        clock.now += 9 * 24 * HOUR
        turn(transport, "Thanks, I was away.")
        first, second = chats_of(transport)
        assert kinds(transport, second) == ["notice"] * 4 + ["user", "assistant"]

    def test_away_for_days_what_keep_sends_is_a_chat_a_day_and_the_old_ones_are_archived(self, transport, clock):
        turn(transport, "Is the car charged?")
        for _ in range(4):
            clock.now += 2 * 24 * HOUR
            transport.send_text(CONVERSATION, "The washing machine is done.")
        chats = chats_of(transport)
        assert [kinds(transport, chat) for chat in chats[1:]] == [["notice"]] * 4
        assert transport.transcript.chats.archived() == len(chats) - 1

    def test_a_thumb_on_a_message_keeps_the_chat_going(self, transport, clock):
        turn(transport, "Is the car charged?")
        transport.send_text(CONVERSATION, "The washing machine is done.")
        notice = transport.transcript.items()[-1]["id"]
        clock.now += QUIET_SECONDS - SOON
        assert transport.react(notice, "👍")
        clock.now += 2 * SOON
        transport.send_text(CONVERSATION, "The dryer is done.")
        assert len(chats_of(transport)) == 1

    def test_each_users_list_is_cut_by_its_own_users_silence(self, transport, clock):
        hers, _ = transport.listen(IPAD, "Charlotte")
        her_conversation = conversation_of(transport.users.resolve("Charlotte"))
        turn(transport, "Is the car charged?")
        turn(transport, "When is the dentist?", conversation=her_conversation)
        clock.now += QUIET_SECONDS - SOON
        turn(transport, "And the tyres?")
        clock.now += SOON
        turn(transport, "And the hairdresser?", conversation=her_conversation)
        assert len(chats_of(transport)) == 1
        assert len(chats_of(transport, her_conversation)) == 2


class TestTheNewChatButton:
    def test_what_is_sent_after_it_lands_in_the_new_chat(self, transport):
        turn(transport, "Is the car charged?")
        chat = transport.new_chat()
        message = turn(transport, "What is for dinner?")
        first, second = chats_of(transport)
        assert second["id"] == chat["id"] and ids(transport, second)[0] == message
        assert message not in ids(transport, first)

    def test_a_chat_the_restart_notice_opened_is_called_by_what_keep_says_next(self, transport):
        turn(transport, "Is the car charged?")
        transport.new_chat()
        transport.send_text(CONVERSATION, "Server is up again.", silent=True)
        assert chats_of(transport)[-1]["title"] == "Server is up again."
        transport.send_text(CONVERSATION, "The washing machine is done.")
        assert chats_of(transport)[-1]["title"] == "The washing machine is done."

    def test_pressed_twice_it_is_one_chat(self, transport):
        turn(transport, "Is the car charged?")
        assert transport.new_chat() == transport.new_chat()
        assert len(chats_of(transport)) == 2

    def test_while_a_reply_is_being_written_it_is_refused(self, transport):
        """The rest of that reply would land in the new chat."""
        transport.transcript.upsert("bubble-1", "user", text="Is the car charged?", images=[])
        transport.reply_started(CONVERSATION)
        with pytest.raises(ChatRefused):
            transport.new_chat()
        transport.begin_draft(CONVERSATION).finalize("78 %.")
        transport.reply_finished(CONVERSATION)
        assert len(chats_of(transport)) == 1
        assert transport.new_chat()["title"] == "" and len(chats_of(transport)) == 2

    def test_a_reply_in_another_users_list_does_not_hold_it_back(self, transport):
        transport.listen(IPAD, "Charlotte")
        turn(transport, "Is the car charged?")
        transport.reply_started(conversation_of(transport.users.resolve("Charlotte")))
        assert transport.new_chat()["id"] == chats_of(transport)[-1]["id"]

    def test_it_starts_a_chat_in_the_list_of_its_devices_user(self, transport):
        transport.listen(IPAD, "Charlotte")
        hers = conversation_of(transport.users.resolve("Charlotte"))
        turn(transport, "Is the car charged?")
        chat = transport.new_chat(IPAD)
        assert [c["id"] for c in chats_of(transport, hers)][-1] == chat["id"]
        assert len(chats_of(transport)) == 1
        assert transport.chat(IPAD, chat["id"]) is not None and transport.chat("", chat["id"]) is None

    def test_how_the_chats_began_is_told_to_telemetry(self, transport, clock, monkeypatch):
        from interfaces.app import AppTransport as app_transport
        began = []

        class Recorder:
            @staticmethod
            def get_instance():
                return Recorder

            @staticmethod
            def app_chat(origin):
                began.append(origin)

        monkeypatch.setattr(app_transport, "Telemetry", Recorder)
        turn(transport, "Is the car charged?")
        clock.now += QUIET_SECONDS
        turn(transport, "What is for dinner?")
        transport.new_chat()
        assert began == [chats_module.FIRST, chats_module.CLOCK, chats_module.BUTTON]


class TestTheReturn:
    """The app says it came on screen (`AppTransport.returned`), by itself or with a message."""

    def test_back_after_a_long_quiet_what_is_sent_lands_in_a_chat_of_its_own(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += QUIET_SECONDS
        chat = transport.returned()
        message = turn(transport, "What is for dinner?")
        first, second = chats_of(transport)
        assert second["id"] == chat["id"] and ids(transport, second)[0] == message

    def test_back_sooner_the_chat_goes_on(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += QUIET_SECONDS - SOON
        (only,) = chats_of(transport)
        assert transport.returned()["id"] == only["id"] and len(chats_of(transport)) == 1

    def test_while_a_reply_is_being_written_the_chat_goes_on_and_nothing_is_refused(self, transport, clock):
        """A reply that took that long: the rest of it would land in the new chat."""
        transport.transcript.upsert("bubble-1", "user", text="Is the car charged?", images=[])
        transport.reply_started(CONVERSATION)
        clock.now += QUIET_SECONDS
        (only,) = chats_of(transport)
        assert transport.returned()["id"] == only["id"] and len(chats_of(transport)) == 1
        transport.begin_draft(CONVERSATION).finalize("78 %.")
        transport.reply_finished(CONVERSATION)
        assert len(chats_of(transport)) == 1

    def test_it_is_the_return_of_its_devices_user_and_of_nobody_else(self, transport, clock):
        transport.listen(IPAD, "Charlotte")
        hers = conversation_of(transport.users.resolve("Charlotte"))
        turn(transport, "Is the car charged?")
        turn(transport, "What is for dinner?", conversation=hers)
        clock.now += QUIET_SECONDS
        chat = transport.returned(IPAD)
        assert [c["id"] for c in chats_of(transport, hers)] == [chats_of(transport, hers)[0]["id"], chat["id"]]
        assert len(chats_of(transport)) == 1

    def test_a_list_nobody_wrote_in_has_no_chat_to_hand_back(self, transport):
        assert transport.returned() is None

    def test_a_message_that_is_the_return_too_lands_in_the_chat_the_app_drew_it_in(self, transport, clock):
        """The app shows an empty chat before the server has answered its return. By the clock
        alone the answer to what Keep sent would stand under it, however late."""
        transport.send_text(CONVERSATION, "The laundry is done.")
        clock.now += QUIET_SECONDS
        transport.submit("bubble-1", "What is for dinner?", returning=True)
        first, second = chats_of(transport)
        assert "bubble-1" not in ids(transport, first) and ids(transport, second)[0] == "bubble-1"

    def test_without_the_word_the_same_message_joins_what_keep_sent(self, transport, clock):
        transport.send_text(CONVERSATION, "The laundry is done.")
        clock.now += QUIET_SECONDS
        transport.submit("bubble-1", "Thanks")
        (only,) = chats_of(transport)
        assert "bubble-1" in ids(transport, only)

    def test_a_message_that_is_a_return_into_a_chat_still_going_joins_it(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += SOON
        transport.submit("bubble-1", "And the other one?", returning=True)
        (only,) = chats_of(transport)
        assert "bubble-1" in ids(transport, only)


class TestAListFromBeforeChats:
    """The first start on a log that has no chats cuts it by the clock, replayed over its items' times."""

    @pytest.fixture
    def old_log(self, tmp_path, clock):
        """Three sittings, written by a server from before chats, and the clock at the last one."""
        before = Transcript(tmp_path, autosave=False, clock=clock)
        before.upsert("ask-1", "user", text="Is the car charged?", images=[])
        before.upsert("think-1", "thinking", text="hm", done=True)
        before.upsert("run-1", "command", text="Checking the car", state="done", detail="done")
        before.upsert("note-1", "notice", html="Asked in the owner's chats.")       # inside the reply
        before.upsert("reply-1", "assistant", html="78 %.", final=True)
        clock.now += QUIET_SECONDS + HOUR
        before.upsert("note-2", "notice", html="The washing machine is done.")      # Keep, on its own
        before.upsert("ask-2", "user", text="Thanks!", images=[])
        before.upsert("reply-2", "assistant", html="You are welcome.", final=True)
        clock.now += SETTLE_SECONDS + HOUR
        before.upsert("ask-3", "user", text="What is for dinner?", images=[])
        clock.now += QUIET_SECONDS
        before.upsert("photo-3", "media", media="photo", url="", poster="", caption="The fridge")   # the reply, late
        before.flush(closed=True)
        shutil.rmtree(tmp_path / chats_module.FOLDER)
        return tmp_path

    def test_it_is_cut_where_the_user_had_been_quiet_and_never_inside_a_reply(self, old_log, clock, llm):
        transport = AppTransport(Transcript(old_log, autosave=False, clock=clock), splitter=ChatSplitter(llm))
        first, second, third = chats_of(transport)
        assert ids(transport, first) == ["ask-1", "think-1", "run-1", "note-1", "reply-1"]
        assert ids(transport, second) == ["note-2", "ask-2", "reply-2"]
        assert ids(transport, third) == ["ask-3", "photo-3"]

    def test_each_chat_is_called_by_its_first_words_until_a_pass_reads_it(self, old_log, clock, llm):
        transport = AppTransport(Transcript(old_log, autosave=False, clock=clock), splitter=ChatSplitter(llm))
        assert [chat["title"] for chat in chats_of(transport)] == [
            "Is the car charged?", "The washing machine is done.", "What is for dinner?"]

    def test_at_the_start_the_chats_long_closed_are_archived_and_the_rest_wait_for_the_pass(self, old_log, clock, llm):
        transport = AppTransport(Transcript(old_log, autosave=False, clock=clock), splitter=ChatSplitter(llm))
        transport.start(ChatHub())
        first, second, third = chats_of(transport)
        archived = [transport.transcript.chats.find(chat["id"])[3] for chat in (first, second, third)]
        assert archived == [True, True, False]
        assert ids(transport, first)[0] == "ask-1", "served from its file from now on"
        transport.stop()

    def test_a_second_start_reads_the_chats_it_made_and_cuts_nothing_anew(self, old_log, clock, llm):
        first = AppTransport(Transcript(old_log, autosave=False, clock=clock), splitter=ChatSplitter(llm))
        first.transcript.flush(closed=True)
        again = AppTransport(Transcript(old_log, autosave=False, clock=clock), splitter=ChatSplitter(llm))
        assert chats_of(again) == chats_of(first)


class TestWhatIsArchived:
    def test_a_closed_chat_is_archived_when_an_item_arrives_a_day_after_its_last(self, transport, clock):
        turn(transport, "Is the car charged?")
        clock.now += SETTLE_SECONDS
        turn(transport, "What is for dinner?")
        first, second = chats_of(transport)
        chats = transport.transcript.chats
        assert chats.find(first["id"])[3] is True and chats.find(second["id"])[3] is False
        assert transport.transcript.item(ids(transport, first)[0]) is not None, "under the cap the log keeps it too"

    def test_a_chat_with_a_question_still_open_is_not_archived_until_it_is_answered(self, transport, clock):
        turn(transport, "Send the mail to Alice.")
        ref = transport.send_approval_prompt(CONVERSATION, "t1", "Send?", "")
        clock.now += SETTLE_SECONDS
        turn(transport, "What is for dinner?")
        first = chats_of(transport)[0]
        assert transport.transcript.chats.find(first["id"])[3] is False
        transport.close_approval_prompt(CONVERSATION, ref, "Approved")
        transport.send_text(CONVERSATION, "Sent.")
        assert transport.transcript.chats.find(first["id"])[3] is True
        assert [item["outcome"] for item in items_of(transport, first) if item["kind"] == "approval"] == ["Approved"]

    def test_over_the_cap_the_log_lets_go_of_an_archived_chat_and_the_chat_is_still_served(self, transport, clock, monkeypatch):
        monkeypatch.setattr(transcript_module, "CAP_ITEMS", 3)
        message = turn(transport, "Is the car charged?", reply="78 %.")
        clock.now += SETTLE_SECONDS
        turn(transport, "What is for dinner?", reply="Pasta.")
        first, second = chats_of(transport)
        assert transport.transcript.item(message) is None
        assert [item.get("html") or item.get("text") for item in items_of(transport, first)] == ["Is the car charged?", "78 %."]
        assert [item["id"] for item in transport.transcript.items()] == ids(transport, second)


class TestTheIdlePassesHour:
    def test_a_message_sets_the_pass_half_an_hour_out_and_the_next_message_sets_it_anew(self, started, pass_timers):
        started.submit("bubble-1", "Is the car charged?")
        (first,) = pass_timers
        assert first.started and first.delay == IDLE_SECONDS
        started.submit("bubble-2", "And the tyres?")
        assert first.cancelled and len(pass_timers) == 2 and not pass_timers[-1].cancelled
        assert wait_until(lambda: not started._hub.session_for(started, CONVERSATION).busy)

    def test_when_its_hour_comes_the_pass_reads_the_list_the_message_was_in(self, started, pass_timers, llm):
        started.submit("bubble-1", "Is the car charged?")
        assert wait_until(lambda: not started._hub.session_for(started, CONVERSATION).busy)
        llm.replies = [answer((1, "The car"))]
        pass_timers[-1].fire()
        assert [chat["title"] for chat in chats_of(started)] == ["The car"]
        assert "Is the car charged?" in llm.read[0]

    def test_a_transport_that_is_not_serving_sets_no_timer(self, transport, pass_timers):
        transport.submit("bubble-1", "Is the car charged?")
        assert pass_timers == []

    def test_stopping_cancels_what_was_set(self, started, pass_timers):
        started.submit("bubble-1", "Is the car charged?")
        assert wait_until(lambda: not started._hub.session_for(started, CONVERSATION).busy)
        started.stop()
        assert [timer.cancelled for timer in pass_timers] == [True]

    def test_due_while_a_reply_is_being_written_it_is_put_off(self, started, pass_timers, llm):
        started.transcript.upsert("bubble-1", "user", text="Is the car charged?", images=[])
        started.reply_started(CONVERSATION)
        started.run_pass(CONVERSATION)
        assert llm.read == []
        (later,) = pass_timers
        assert later.started and later.delay == IDLE_SECONDS
        started.begin_draft(CONVERSATION).finalize("78 %.")
        started.reply_finished(CONVERSATION)
        llm.replies = [answer((1, "The car"))]
        later.fire()
        assert [chat["title"] for chat in chats_of(started)] == ["The car"]

    def test_a_list_nobody_wrote_in_costs_no_call(self, started, llm):
        started.send_text(CONVERSATION, "The washing machine is done.")
        started.run_pass(CONVERSATION)
        assert llm.read == []

    def test_the_pass_reads_the_list_it_is_run_for_and_no_other(self, started, llm):
        started.listen(IPAD, "Charlotte")
        hers = conversation_of(started.users.resolve("Charlotte"))
        turn(started, "Is the car charged?")
        turn(started, "When is the dentist?", conversation=hers)
        llm.replies = [answer((1, "The dentist"))]
        started.run_pass(hers)
        (read,) = llm.read
        assert "When is the dentist?" in read and "Charlotte" in read and "Is the car charged?" not in read
        assert [chat["title"] for chat in chats_of(started)] == ["Is the car charged?"]

    def test_once_the_pass_has_decided_a_chat_stands_alone_the_one_before_it_is_archived(self, started, llm, clock):
        turn(started, "Which hotel did we book in Lisbon?")
        llm.replies = [answer((1, "Lisbon trip")), answer((1, "The car"), continues=False)]
        started.run_pass(CONVERSATION)
        clock.now += QUIET_SECONDS
        turn(started, "Is the car charged?")
        first, second = chats_of(started)
        assert started.transcript.chats.find(first["id"])[3] is False, "the pass may still join the two"
        started.run_pass(CONVERSATION)
        assert started.transcript.chats.find(first["id"])[3] is True
        assert started.transcript.chats.find(second["id"])[3] is False

    def test_a_pass_that_fails_takes_nothing_down(self, started):
        class Broken:
            def run(self, transcript, name):
                raise RuntimeError("the pass broke")

        started._splitter = Broken()
        turn(started, "Is the car charged?")
        started.run_pass(CONVERSATION)
        assert [chat["title"] for chat in chats_of(started)] == ["Is the car charged?"]

    def test_what_was_written_before_a_stop_is_read_after_the_next_start(self, tmp_path, pass_timers, llm):
        """On the real clock, as the timer is: the ten minutes count from the message, a minute at the least."""
        before = AppTransport(Transcript(tmp_path, autosave=False), splitter=ChatSplitter(llm))
        turn(before, "Is the car charged?")
        before.transcript.flush(closed=True)
        after = AppTransport(Transcript(tmp_path, autosave=False), splitter=ChatSplitter(llm))
        after.start(ChatHub())
        (timer,) = pass_timers
        assert timer.started and 60 <= timer.delay <= IDLE_SECONDS
        llm.replies = [answer((1, "The car"))]
        timer.fire()
        assert [chat["title"] for chat in chats_of(after)] == ["The car"]
        after.stop()

    def test_a_start_with_nothing_unread_sets_no_timer(self, tmp_path, pass_timers, llm):
        before = AppTransport(Transcript(tmp_path, autosave=False), splitter=ChatSplitter(llm))
        before.send_text(CONVERSATION, "The washing machine is done.")
        before.transcript.flush(closed=True)
        after = AppTransport(Transcript(tmp_path, autosave=False), splitter=ChatSplitter(llm))
        after.start(ChatHub())
        assert pass_timers == []
        after.stop()
