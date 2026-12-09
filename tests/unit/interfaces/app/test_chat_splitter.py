"""The idle pass over a user's chats (`docs/plans/APP_CHATS_PLAN.md`), over a model that
answers by a script: what it is given to read, what of its answer is taken, and the answers
that are refused whole."""
import json

import pytest

import assistant.llm as llm_package
from interfaces.app import ChatSplitter as splitter_module
from interfaces.app.AppTransport import CONVERSATION, AppTransport
from interfaces.app.Chats import QUIET_SECONDS, TITLE_CHARS
from interfaces.app.ChatSplitter import CUT, FAILED, MESSAGE_CHARS, OFF, REFUSED, STALE, ChatSplitter
from interfaces.app.Transcript import Transcript
from tests.unit.interfaces.app.chatting import Clock, ScriptedLLM, answer, chats_of, items_of, turn

HOUR = 3600.0
SOON = QUIET_SECONDS / 4    # a pause well inside the quiet that starts a chat


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def splitter(llm):
    return ChatSplitter(llm)


@pytest.fixture
def transport(tmp_path, clock, splitter):
    return AppTransport(Transcript(tmp_path, autosave=False, clock=clock), splitter=splitter)


def run(splitter, transport):
    return splitter.run(transport.transcript, "Marcus")


def titles(transport) -> list[str]:
    return [chat["title"] for chat in chats_of(transport)]


def texts(transport, chat) -> list[str]:
    return [item["text"] for item in items_of(transport, chat) if item["kind"] == "user"]


class TestWhatItReads:
    def test_the_users_messages_and_keeps_replies_under_the_users_name(self, transport, splitter, llm):
        turn(transport, "Is the car charged?", reply="It is at <b>78 %</b>.")
        llm.replies = [answer((1, "The car"))]
        run(splitter, transport)
        (read,) = llm.read
        assert "Marcus" in read and "Is the car charged?" in read and "It is at 78 %." in read

    def test_no_command_no_result_and_no_thinking(self, transport, splitter, llm):
        turn(transport, "Is the car charged?", reply="It is at 78 %.", thinking="The user asks about the Volvo",
             command="Checking the car", result="battery_level=78 range_km=310")
        llm.replies = [answer((1, "The car"))]
        run(splitter, transport)
        (read,) = llm.read
        assert "It is at 78 %." in read
        for hidden in ("The user asks about the Volvo", "Checking the car", "range_km"):
            assert hidden not in read

    def test_a_long_message_and_a_long_reply_are_cut_short(self, transport, splitter, llm):
        turn(transport, "ask " * 2000, reply="word " * 2000)
        llm.replies = [answer((1, "A long question"))]
        run(splitter, transport)
        (read,) = llm.read
        assert len(read) < 4 * MESSAGE_CHARS

    def test_what_keep_sent_unasked_is_a_message_a_chat_may_start_at(self, transport, splitter, llm, clock):
        turn(transport, "Is the car charged?")
        clock.now += SOON
        transport.send_text(CONVERSATION, "The washing machine is done.")
        llm.replies = [answer((1, "The car"), (2, "Laundry"))]
        assert run(splitter, transport) == CUT
        car, laundry = chats_of(transport)
        assert [item["kind"] for item in items_of(transport, laundry)] == ["notice"]
        assert "The washing machine is done." in llm.read[0]

    def test_a_picture_without_words_is_still_a_message(self, transport, splitter, llm):
        transport.transcript.upsert("bubble-1", "user", text="", images=[{"url": "/app/media/x.jpg", "width": 4, "height": 3}])
        turn(transport, "What plant is that?")
        llm.replies = [answer((1, "A plant"))]
        assert run(splitter, transport) == CUT
        assert titles(transport) == ["A plant"]

    def test_the_end_of_the_chat_in_front_is_shown_with_its_title(self, transport, splitter, llm, clock):
        turn(transport, "Which hotel did we book in Lisbon?", reply="The Lumiares.")
        llm.replies = [answer((1, "Lisbon trip")), answer((1, "Hotel"), continues=True)]
        run(splitter, transport)
        clock.now += QUIET_SECONDS
        turn(transport, "And when is check-in?")
        run(splitter, transport)
        later = llm.read[1]
        assert "Lisbon trip" in later and "Which hotel did we book in Lisbon?" in later and "The Lumiares." in later
        assert later.index("The Lumiares.") < later.index("And when is check-in?")

    def test_nothing_is_read_when_the_user_wrote_nothing_new(self, transport, splitter, llm):
        transport.send_text(CONVERSATION, "The washing machine is done.")
        assert run(splitter, transport) is None
        assert llm.read == []

    def test_what_a_pass_has_read_is_not_read_again(self, transport, splitter, llm, clock):
        turn(transport, "Is the car charged?")
        llm.replies = [answer((1, "The car")), answer((1, "The door"))]
        run(splitter, transport)
        assert run(splitter, transport) is None
        clock.now += SOON
        later = turn(transport, "Is the front door locked?")
        unread = transport.transcript.chats.stretch(60).blocks
        assert [block["order"] for block in unread] == [transport.transcript.item(later)["order"]]
        assert run(splitter, transport) == CUT and len(llm.read) == 2


class TestWhatIsTakenFromTheAnswer:
    def test_a_cut_where_the_subject_changes_and_a_title_for_each_chat(self, transport, splitter, llm, clock):
        turn(transport, "What is for dinner?", reply="Pasta.")
        clock.now += 600
        turn(transport, "Is the car charged?", reply="78 %.")
        clock.now += 600
        turn(transport, "And its tyres?", reply="Fine.")
        llm.replies = [answer((1, "Dinner"), (2, "The car"))]
        assert run(splitter, transport) == CUT
        dinner, car = chats_of(transport)
        assert (dinner["title"], car["title"]) == ("Dinner", "The car")
        assert texts(transport, dinner) == ["What is for dinner?"]
        assert texts(transport, car) == ["Is the car charged?", "And its tyres?"]
        assert [item["kind"] for item in items_of(transport, dinner)] == ["user", "assistant"], "a reply stays with its message"

    def test_a_chat_the_clock_started_joins_the_one_in_front_when_it_carries_it_on(self, transport, splitter, llm, clock):
        turn(transport, "Which hotel did we book in Lisbon?")
        llm.replies = [answer((1, "Lisbon trip")), answer((1, "Check-in"), continues=True)]
        run(splitter, transport)
        clock.now += QUIET_SECONDS
        turn(transport, "And when is check-in?")
        assert len(chats_of(transport)) == 2
        assert run(splitter, transport) == CUT
        (only,) = chats_of(transport)
        assert only["title"] == "Lisbon trip"
        assert texts(transport, only) == ["Which hotel did we book in Lisbon?", "And when is check-in?"]

    def test_and_stays_a_chat_of_its_own_when_it_does_not(self, transport, splitter, llm, clock):
        turn(transport, "Which hotel did we book in Lisbon?")
        llm.replies = [answer((1, "Lisbon trip")), answer((1, "The car"), continues=False)]
        run(splitter, transport)
        clock.now += QUIET_SECONDS
        turn(transport, "Is the car charged?")
        run(splitter, transport)
        assert titles(transport) == ["Lisbon trip", "The car"]

    def test_json_among_other_words_is_still_the_answer(self, transport, splitter, llm):
        turn(transport, "Is the car charged?")
        llm.replies = ["Here is the filing:\n```json\n" + answer((1, "The car")) + "\n```"]
        assert run(splitter, transport) == CUT
        assert titles(transport) == ["The car"]

    def test_a_title_longer_than_a_title_may_be_is_cut(self, transport, splitter, llm):
        turn(transport, "Is the car charged?")
        llm.replies = [answer((1, "The car and " * 20))]
        assert run(splitter, transport) == CUT
        (title,) = titles(transport)
        assert title.startswith("The car and") and len(title) <= TITLE_CHARS

    def test_a_chat_begun_while_the_pass_read_drops_the_answer(self, transport, splitter, llm):
        turn(transport, "Is the car charged?")

        def meanwhile():
            transport.new_chat()
            return answer((1, "The car"))
        llm.replies = [meanwhile, answer((1, "The car"))]
        assert run(splitter, transport) == STALE
        assert titles(transport) == ["Is the car charged?", ""]
        assert run(splitter, transport) == CUT, "the stretch is read again by the next run"
        assert titles(transport) == ["The car", ""]


class TestAnswersThatAreRefusedWhole:
    """The cuts of the clock and the button and the first-line titles then stand."""

    @pytest.fixture
    def two_messages(self, transport, clock):
        turn(transport, "What is for dinner?")
        clock.now += QUIET_SECONDS
        turn(transport, "Is the car charged?")
        return chats_of(transport)

    @pytest.mark.parametrize("reply", [
        "These look like two chats to me.",
        "{not json}",
        json.dumps({"continues": False}),
        json.dumps({"continues": False, "chats": "1: Dinner"}),
        json.dumps({"continues": False, "chats": ["Dinner"]}),
        answer((1, "Dinner"), (5, "The car")),
        answer((0, "Dinner")),
        answer((2, "The car")),
        answer((2, "The car"), (1, "Dinner")),
        answer(("1", "Dinner")),
        answer((True, "Dinner")),
        answer((1, "Dinner\nand what to drink with it")),
        answer((1, "   ")),
        answer((1, None)),
        "",
    ], ids=["no JSON", "broken JSON", "no chats", "the chats as text", "a chat as text", "a message it was not given",
            "message zero", "not from the first message", "out of order", "a number as text", "true for a number",
            "a title of two lines", "a title of spaces", "no title", "nothing"])
    def test_an_answer_that_is_not_what_was_asked_for(self, transport, splitter, llm, two_messages, reply):
        llm.replies = [reply]
        assert run(splitter, transport) == REFUSED
        assert chats_of(transport) == two_messages
        assert transport.transcript.chats.waiting() is not None, "a later run reads the stretch again"

    def test_an_answer_that_leaves_out_a_chat_the_user_started_by_hand(self, transport, splitter, llm):
        turn(transport, "What is for dinner?")
        transport.new_chat()
        turn(transport, "And for dessert?")
        before = chats_of(transport)
        llm.replies = [answer((1, "Dinner")), answer((1, "Dinner"), (2, "Dessert"))]
        assert run(splitter, transport) == REFUSED
        assert chats_of(transport) == before
        assert run(splitter, transport) == CUT
        assert titles(transport) == ["Dinner", "Dessert"]


class TestTheModel:
    def test_a_model_that_gives_no_answer_leaves_the_chats_and_the_stretch(self, transport, splitter, llm):
        turn(transport, "Is the car charged?")
        before = chats_of(transport)
        llm.replies = [ConnectionError("the backend is down"), answer((1, "The car"))]
        assert run(splitter, transport) == FAILED
        assert chats_of(transport) == before
        assert run(splitter, transport) == CUT

    def test_it_is_the_smart_tiers_and_made_once(self, transport, monkeypatch):
        """The model the chat itself runs on: no tier or config key of the pass's own."""
        asked, made = [], []
        llm = ScriptedLLM(answer((1, "The car")), answer((1, "The door")))
        llm.missing_api_key = lambda: None
        llm.initialize = lambda: made.append("initialized")
        monkeypatch.setattr(llm_package, "parse_llm_config", lambda tier: asked.append(tier) or ("ScriptedLLM", None))
        monkeypatch.setattr(llm_package, "create_llm", lambda name, model=None: llm)
        splitter = ChatSplitter()
        turn(transport, "Is the car charged?")
        assert run(splitter, transport) == CUT
        turn(transport, "Is the front door locked?")
        assert run(splitter, transport) == CUT
        assert asked == ["smart"] and made == ["initialized"]

    def test_without_the_models_key_the_pass_is_off_and_asks_again_next_time(self, transport, monkeypatch):
        class Keyless(ScriptedLLM):
            missing = "api_keys.anthropic"

            def missing_api_key(self):
                return self.missing

            def initialize(self):
                pass

        llm = Keyless(answer((1, "The car")))
        monkeypatch.setattr(llm_package, "parse_llm_config", lambda tier: ("ClaudeLLM", None))
        monkeypatch.setattr(llm_package, "create_llm", lambda name, model=None: llm)
        splitter = ChatSplitter()
        turn(transport, "Is the car charged?")
        before = chats_of(transport)
        assert run(splitter, transport) == OFF
        assert chats_of(transport) == before and llm.read == []
        llm.missing = None      # the key was set since
        assert run(splitter, transport) == CUT

    def test_how_a_pass_went_is_told_with_what_it_read_and_began(self, transport, splitter, llm, monkeypatch, clock):
        told = []

        class Recorder:
            @staticmethod
            def get_instance():
                return Recorder

            @staticmethod
            def app_chats_pass(outcome, blocks, chats):
                told.append((outcome, blocks, chats))

        monkeypatch.setattr(splitter_module, "Telemetry", Recorder)
        turn(transport, "What is for dinner?")
        turn(transport, "Is the car charged?")
        llm.replies = [answer((1, "Dinner"), (2, "The car")), "no idea"]
        run(splitter, transport)
        run(splitter, transport)       # nothing to read: nothing told
        turn(transport, "And its tyres?")
        run(splitter, transport)
        assert told == [(CUT, 2, 1), (REFUSED, 1, 0)]
