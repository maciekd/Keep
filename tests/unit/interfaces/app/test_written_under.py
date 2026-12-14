"""A message typed on the page of an earlier chat (`docs/plans/APP_CHATS_PLAN.md`): it lands in
the chat in progress, and the turn — which knows nothing of chats — is told which chat it was
typed under."""
from datetime import datetime, timezone

import pytest

from assistant import Destinations
from assistant.AssistantEvents import Done, RoundEnd
from interfaces.app import AppTransport as app_transport
from interfaces.app.AppTransport import CONVERSATION, AppTransport, conversation_of, written_under
from interfaces.app.Chats import QUIET_SECONDS
from interfaces.app.ChatSplitter import ChatSplitter
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.interfaces.app.chatting import Clock, ScriptedLLM, chats_of, items_of, turn
from tests.unit.interfaces.app.household import IPAD
from tests.unit.interfaces.chat.fakes import FakeAssistant, wait_until


def noon(year: int, month: int, day: int) -> float:
    """Midday UTC: the same day of the calendar wherever the test runs."""
    return datetime(year, month, day, 12, tzinfo=timezone.utc).timestamp()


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
def transport(tmp_path, clock):
    """Serving, over a list read as the server reads one, on a hub whose assistant answers every message."""
    transcript = Transcript(tmp_path, autosave=False, clock=clock, said=app_transport.said)
    transport = AppTransport(transcript, splitter=ChatSplitter(ScriptedLLM()))
    hub = ChatHub()
    hub.assistant = FakeAssistant([RoundEnd("Done."), Done("Done.")])
    hub.register(transport)
    transport.start(hub)
    yield transport
    transport.stop()
    hub.stop()


@pytest.fixture
def two_chats(transport, clock):
    """The car's chat, closed by the clock, and the dinner's in progress."""
    turn(transport, "Is the car charged?", reply="78 %, enough for the trip.")
    clock.now += QUIET_SECONDS
    turn(transport, "What is for dinner?", reply="Pasta.")
    return chats_of(transport)


def asked(transport, conversation=CONVERSATION) -> str:
    """What the assistant was handed for the one message sent, once its reply is through."""
    assert wait_until(lambda: transport._hub.assistant.requests
                      and not transport._hub.session_for(transport, conversation).busy)
    return transport._hub.assistant.requests[0][1]


class TestTheTurn:
    def test_it_is_told_the_chats_title_and_how_it_ended_over_the_message(self, transport, two_chats):
        car, _ = two_chats
        transport.submit("bubble-1", "And the tyres?", chat=car["id"])
        query = asked(transport)
        assert "Is the car charged?" in query and "78 %, enough for the trip." in query
        assert query.endswith("And the tyres?") and "Pasta." not in query

    def test_the_message_lands_in_the_chat_in_progress(self, transport, two_chats):
        car, dinner = two_chats
        transport.submit("bubble-1", "And the tyres?", chat=car["id"])
        asked(transport)
        assert "bubble-1" in [item["id"] for item in items_of(transport, dinner)]
        assert "bubble-1" not in [item["id"] for item in items_of(transport, car)]

    def test_the_bubble_carries_the_chats_last_words(self, transport, two_chats):
        car, _ = two_chats
        transport.submit("bubble-1", "And the tyres?", chat=car["id"])
        asked(transport)
        assert transport.transcript.item("bubble-1")["quote"] == "78 %, enough for the trip."

    def test_a_reply_to_a_message_of_that_chat_keeps_its_own_quote(self, transport, two_chats):
        car, _ = two_chats
        transport.submit("bubble-1", "Since when?", quote="Is the car charged?", chat=car["id"])
        query = asked(transport)
        assert query.count("Is the car charged?") == 2      # the chat's title, and the message answered
        assert "78 %, enough for the trip." not in query
        assert transport.transcript.item("bubble-1")["quote"] == "Is the car charged?"

    def test_the_chat_in_progress_is_no_earlier_chat(self, transport, two_chats):
        _, dinner = two_chats
        transport.submit("bubble-1", "And for dessert?", chat=dinner["id"])
        assert asked(transport) == "And for dessert?"
        assert "quote" not in transport.transcript.item("bubble-1")

    def test_an_id_that_is_no_chat_of_the_list_is_told_nothing_of(self, transport, two_chats):
        transport.submit("bubble-1", "And the tyres?", chat="0" * 32)
        assert asked(transport) == "And the tyres?"

    def test_another_users_chat_is_none_of_this_list(self, transport, two_chats):
        car, _ = two_chats
        transport.listen(IPAD, "Charlotte")
        transport.submit("bubble-1", "And the tyres?", device=IPAD, chat=car["id"])
        charlotte = conversation_of(transport.users.of(IPAD))
        assert asked(transport, charlotte) == "And the tyres?"

    def test_a_return_that_starts_a_chat_makes_the_one_on_screen_an_earlier_one(self, transport, two_chats, clock):
        _, dinner = two_chats
        clock.now += QUIET_SECONDS
        transport.submit("bubble-1", "And for dessert?", returning=True, chat=dinner["id"])
        query = asked(transport)
        assert "What is for dinner?" in query and "Pasta." in query


class TestTheLine:
    CHAT = {"id": "c" * 32, "title": "Trip to Lisbon", "last": noon(2026, 12, 3), "said": "Booked for 19:00."}

    def test_it_names_the_day_of_the_chats_last_item(self):
        line = written_under(self.CHAT, noon(2026, 12, 14))
        assert "3 Dec" in line and "2026" not in line

    def test_a_chat_of_another_year_says_which(self):
        assert "3 Dec 2026" in written_under(self.CHAT, noon(2027, 1, 5))

    def test_a_chat_without_a_title_is_still_an_earlier_chat_of_that_day(self):
        line = written_under(self.CHAT | {"title": ""}, noon(2026, 12, 14))
        assert "3 Dec" in line and "Booked for 19:00." in line and '""' not in line

    def test_a_chat_nothing_was_said_in_has_no_ending(self):
        line = written_under(self.CHAT | {"said": ""}, noon(2026, 12, 14))
        assert "Trip to Lisbon" in line and "ended" not in line

    def test_it_is_one_bracketed_line(self):
        line = written_under(self.CHAT, noon(2026, 12, 14))
        assert line.startswith("[") and line.endswith("]") and "\n" not in line
