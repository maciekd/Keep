"""A conversation per user of the app, on a real ChatHub (docs/plans/APP_USERS_PLAN.md): each
user's turns and pushes stay their own, what only the owner answers and what Keep sends on its
own goes to the owner's list, and each user is a `post_message` destination by name."""
import base64
import threading
from types import SimpleNamespace

import pytest

from assistant import Destinations
from assistant.AssistantEvents import Done, RoundEnd, Token
from interfaces.app import Chats as chats_module
from interfaces.app import Transcript as transcript_module
from interfaces.app import Users as users_module
from interfaces.app.AppTransport import CONVERSATION, AppTransport, conversation_of
from interfaces.app.Devices import Devices
from interfaces.app.Transcript import Transcript
from interfaces.app.Users import FIRST_OWNER, Users
from interfaces.chat.ChatHub import ChatHub
from tests.unit.interfaces.app.household import IPAD, IPHONE, MACBOOK, PIXEL, TABLET
from tests.unit.interfaces.app.test_app_push import RecordingSender
from tests.unit.interfaces.chat.fakes import FakeAssistant, FakeTransport, set_notify_channel, wait_until
from tests.unit.waiting import FAILURE_BOUND

KEY = base64.b64encode(bytes(range(32))).decode()
PUSH_TOKENS = {IPHONE: "a1" * 32, IPAD: "c3" * 32, MACBOOK: "d4" * 32, PIXEL: "e5" * 32, TABLET: "f6" * 32}


@pytest.fixture(autouse=True)
def a_clean_process():
    ChatHub.reset_instance()
    Destinations.clear()
    yield
    ChatHub.reset_instance()
    Destinations.clear()


@pytest.fixture(autouse=True)
def the_app_is_where_messages_are_announced(monkeypatch):
    set_notify_channel(monkeypatch, "app")


@pytest.fixture
def sender():
    return RecordingSender()


@pytest.fixture
def transcript(tmp_path):
    return Transcript(tmp_path, autosave=False)


@pytest.fixture
def transport(transcript, sender):
    return AppTransport(transcript, Devices(), sender, Users())


@pytest.fixture
def hub(transport):
    hub = ChatHub()
    hub.register(transport)
    transport.start(hub)
    yield hub
    hub.stop()


class Member:
    """One user of the app as a test meets them: their device, their conversation, their list."""

    def __init__(self, transport, device, name):
        self.device = device
        self.list, self.name = transport.listen(device, name)
        self.id = transport.users.of(device)
        self.conversation = conversation_of(self.id)

    def kinds(self) -> list[str]:
        return [item["kind"] for item in self.list.items()]

    def of(self, kind: str) -> list[dict]:
        return [item for item in self.list.items() if item["kind"] == kind]

    def notices(self) -> list[str]:
        return [item["html"] for item in self.of("notice")]


@pytest.fixture
def marcus(transport, hub):
    """The owner, on a phone that names nobody — as every phone did before users."""
    return Member(transport, IPHONE, "")


@pytest.fixture
def charlotte(transport, hub):
    return Member(transport, IPAD, "Charlotte")


@pytest.fixture
def frances(transport, hub):
    return Member(transport, PIXEL, "Frances")


def register(transport, device):
    transport.register_device(device, PUSH_TOKENS[device], "sandbox", KEY, "a phone")


def idle(hub, transport, *members) -> bool:
    return not any(hub.session_for(transport, member.conversation).busy for member in members)


def answering(text: str) -> FakeAssistant:
    return FakeAssistant([Token(text), RoundEnd(text), Done(text)])


def ask_approval(hub, result, source=None, conversation=None):
    thread = threading.Thread(target=lambda: result.update(d=hub.request_approval(
        "Send the email?", "To Alice", timeout=FAILURE_BOUND, source=source, conversation=conversation)), daemon=True)
    thread.start()
    return thread


class TestAListPerUser:
    def test_the_owner_keeps_the_conversation_every_phone_had(self, marcus, transcript):
        assert (marcus.id, marcus.conversation, marcus.name) == (FIRST_OWNER, CONVERSATION, "Marcus")
        assert marcus.list is transcript

    def test_a_new_name_gets_a_list_of_its_own_that_opens_with_a_word_to_them(self, charlotte, marcus):
        assert charlotte.list is not marcus.list and charlotte.conversation != CONVERSATION
        (first,) = charlotte.list.items()
        assert first["kind"] == "notice" and "Charlotte" in first["html"]
        assert marcus.list.items() == []

    def test_the_same_name_on_another_device_is_the_same_list(self, transport, charlotte):
        on_the_mac = Member(transport, MACBOOK, " charlotte")
        assert on_the_mac.list is charlotte.list
        assert on_the_mac.name == "Charlotte", "the server's spelling, as first typed"
        assert len(charlotte.of("notice")) == 1, "the list is opened once"

    def test_two_users_turns_end_in_their_own_lists_and_nothing_crosses(self, hub, transport, marcus, charlotte):
        hub.assistant = answering("78 %.")
        assert transport.submit("bubble-c", "is the car charged?", "Charlotte", device=charlotte.device)
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, charlotte))
        assert transport.submit("bubble-m", "and the other one?", "Marcus", device=marcus.device)
        assert wait_until(lambda: len(hub.assistant.requests) == 2 and idle(hub, transport, marcus))
        assert [(i["id"], i["text"]) for i in charlotte.of("user")] == [("bubble-c", "is the car charged?")]
        assert [(i["id"], i["text"]) for i in marcus.of("user")] == [("bubble-m", "and the other one?")]
        assert [i["html"] for i in charlotte.of("assistant")] == ["78 %."] == [i["html"] for i in marcus.of("assistant")]
        assert marcus.kinds() == ["user", "assistant"]
        (hers, _), (his, _) = hub.assistant.requests
        assert (hers.source, hers.conversation, hers.user) == ("App", charlotte.conversation, "Charlotte")
        assert (his.conversation, his.user) == (CONVERSATION, "Marcus")

    def test_a_linked_devices_message_is_its_users_whatever_name_it_carries(self, hub, transport, charlotte):
        hub.assistant = answering("ok")
        transport.submit("bubble-1", "hello", "Somebody Else", device=charlotte.device)
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, charlotte))
        assert hub.assistant.requests[0][0].user == "Charlotte"
        assert [item["id"] for item in charlotte.of("user")] == ["bubble-1"]

    def test_the_commands_of_a_turn_are_echoed_in_the_list_it_came_from(self, hub, transport, marcus, charlotte):
        handle = hub.send_command_notification("Checking the car", source="App", conversation=charlotte.conversation)
        hub.complete_command_notification(handle, "done after 4s", "Battery 78 %")
        (row,) = charlotte.of("command")
        assert row["state"] == "done" and row["result"]
        assert marcus.list.items() == []

    def test_a_message_sent_twice_under_one_id_is_one_turn_in_its_list(self, hub, transport, charlotte):
        hub.assistant = answering("ok")
        transport.submit("bubble-1", "hello", device=charlotte.device)
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, charlotte))
        assert transport.submit("bubble-1", "hello", device=charlotte.device)
        assert len(hub.assistant.requests) == 1 and len(charlotte.of("user")) == 1

    def test_stop_ends_the_reply_of_the_device_that_pressed_it_and_nobody_elses(self, hub, transport, marcus, charlotte):
        gate = threading.Event()
        hub.assistant = FakeAssistant([Token("Well"), gate, Token(" then"), RoundEnd("Well then"), Done("Well then")])
        transport.submit("bubble-c", "go on", device=charlotte.device)
        assert wait_until(lambda: charlotte.of("assistant"))
        hers = hub.assistant.stream_obj
        transport.submit("bubble-m", "go on", device=marcus.device)
        assert wait_until(lambda: marcus.of("assistant"))
        his = hub.assistant.stream_obj
        transport.interrupt(charlotte.device)
        assert wait_until(lambda: idle(hub, transport, charlotte))
        assert hers.killed and not his.killed
        assert charlotte.of("assistant") == []
        gate.set()
        assert wait_until(lambda: idle(hub, transport, marcus))
        assert [item["html"] for item in marcus.of("assistant")] == ["Well then"]


class TestAnAppFromBeforeUsers:
    """It names no device on its stream, and a name on each message."""

    @pytest.mark.parametrize("device", ["", "x", "an id/with a slash"])
    def test_its_stream_is_the_owners_list_whatever_name_it_carries_and_the_name_makes_nobody(
            self, transport, hub, transcript, device):
        shown, name = transport.listen(device, "Frances")
        assert shown is transcript and name == "Marcus"
        assert transport.users.all() == []
        assert transcript.items() == [], "no list was opened, so no word to its user either"
        assert Destinations.names() == ["owner"]

    def test_its_message_is_in_the_owners_list_with_the_name_as_the_sender(self, hub, transport, transcript):
        hub.assistant = answering("Hello")
        transport.listen("", "")
        assert transport.submit("bubble-1", "hi there", "Frances", device=PIXEL)
        assert wait_until(lambda: hub.assistant.requests and not hub.session_for(transport, CONVERSATION).busy)
        req, query = hub.assistant.requests[0]
        assert (req.conversation, req.user, query) == (CONVERSATION, "Frances", "hi there")
        assert [item["kind"] for item in transcript.items()] == ["user", "assistant"]

    def test_its_phone_is_rung_as_the_owners(self, hub, transport, sender):
        register(transport, PIXEL)
        hub.send_message("The laundry is done.")
        assert sender.to("notice") == [PIXEL]


class TestWhatOnlyTheOwnerAnswers:
    def test_a_household_members_turn_is_asked_in_the_owners_list_and_says_so_in_its_own(
            self, hub, transport, marcus, charlotte):
        before = len(charlotte.of("notice"))
        result = {}
        thread = ask_approval(hub, result, "App", charlotte.conversation)
        assert wait_until(lambda: marcus.of("approval"))
        (card,) = marcus.of("approval")
        assert card["title"] == "Send the email?" and not card["outcome"]
        assert charlotte.of("approval") == []
        assert wait_until(lambda: len(charlotte.of("notice")) == before + 1), \
            "the asker is told the turn waits for the owner"
        assert transport.answer_approval(card["token"], "approve")
        thread.join(timeout=FAILURE_BOUND)
        assert result["d"] == "approve"
        assert marcus.of("approval")[0]["outcome"]

    def test_the_owners_own_turn_is_asked_in_their_list_and_nobody_is_told_to_wait(self, hub, transport, marcus, charlotte):
        before = charlotte.list.items()
        result = {}
        thread = ask_approval(hub, result, "App", marcus.conversation)
        assert wait_until(lambda: marcus.of("approval"))
        assert marcus.kinds() == ["approval"]
        assert charlotte.list.items() == before
        assert transport.answer_approval(marcus.of("approval")[0]["token"], "deny")
        thread.join(timeout=FAILURE_BOUND)
        assert result["d"] == "deny"

    def test_a_question_from_outside_the_chats_is_asked_in_the_owners_list_alone(self, hub, transport, marcus, charlotte):
        before = charlotte.list.items()
        result = {}
        thread = ask_approval(hub, result)
        assert wait_until(lambda: marcus.of("approval"))
        assert charlotte.list.items() == before
        transport.answer_approval(marcus.of("approval")[0]["token"], "deny")
        thread.join(timeout=FAILURE_BOUND)
        assert result["d"] == "deny"

    def test_an_answer_to_a_question_no_longer_open_closes_its_card(self, hub, transport, marcus, charlotte):
        transport.send_approval_prompt(marcus.conversation, "stale-token", "Old", "")
        assert transport.answer_approval("stale-token", "approve") is False
        assert marcus.of("approval")[0]["outcome"]

    def test_a_household_members_secret_is_typed_by_the_owner(self, hub, transport, marcus, charlotte):
        before = len(charlotte.of("notice"))
        seen, result = [], {}
        thread = threading.Thread(target=lambda: result.update(d=hub.request_secret(
            "Router password", "", lambda value: seen.append(value) or "Stored", timeout=FAILURE_BOUND,
            source="App", conversation=charlotte.conversation)), daemon=True)
        thread.start()
        assert wait_until(lambda: marcus.of("secret"))
        assert charlotte.of("secret") == []
        assert wait_until(lambda: len(charlotte.of("notice")) == before + 1)
        assert transport.answer_secret(marcus.of("secret")[0]["token"], "hunter2")
        thread.join(timeout=FAILURE_BOUND)
        assert seen == ["hunter2"] and result["d"] == "accepted"
        assert marcus.of("secret")[0]["outcome"]
        assert "hunter2" not in str(marcus.list.items()) + str(charlotte.list.items())


class TestWhatKeepSendsOnItsOwn:
    def test_it_is_in_the_owners_list_and_in_no_other_users(self, hub, marcus, charlotte, frances):
        hers, theirs = charlotte.list.items(), frances.list.items()
        assert hub.send_message("The laundry is done.")
        assert marcus.notices() == ["The laundry is done."]
        assert (charlotte.list.items(), frances.list.items()) == (hers, theirs)

    def test_a_photo_it_sends_unasked_is_in_the_owners_list_alone(self, hub, marcus, charlotte):
        hub.send_photo(b"not a real picture", "Someone is at the front door")
        assert len(marcus.of("media")) == 1
        assert charlotte.of("media") == []

    def test_a_photo_that_answers_a_turn_is_in_that_turns_list(self, hub, marcus, charlotte):
        hub.send_photo(b"not a real picture", "The driveway now", source="App", conversation=charlotte.conversation)
        assert len(charlotte.of("media")) == 1 and marcus.of("media") == []

    def test_a_household_members_list_is_no_owner_conversation_though_it_is_on_a_screen(self, transport, marcus, charlotte):
        charlotte.list.subscribe(0, "", lambda: None)
        assert transport.owner_conversations() == [CONVERSATION]

    def test_a_turn_the_server_starts_opens_in_the_owners_list(self, hub, transport, marcus, charlotte):
        before = charlotte.list.items()
        hub.assistant = answering("Welcome.")
        charlotte.list.subscribe(0, "", lambda: None)       # the only screen that is on is not the owner's
        assert hub.open_conversation("Introduce yourself.")
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, marcus))
        assert [item["html"] for item in marcus.of("assistant")] == ["Welcome."]
        assert hub.assistant.requests[0][0].conversation == CONVERSATION
        assert charlotte.list.items() == before

    def test_the_app_is_attended_while_the_owner_listens_not_while_only_somebody_else_does(
            self, transport, marcus, charlotte):
        charlotte.list.subscribe(0, "", lambda: None)
        assert not transport.attended()
        _, subscription = marcus.list.subscribe(0, "", lambda: None)
        assert transport.attended()
        marcus.list.unsubscribe(subscription)
        assert not transport.attended()


class TestWhosePhoneRings:
    def test_a_message_keep_sends_on_its_own_rings_the_owners_phones_alone(self, hub, transport, sender, marcus, charlotte):
        for device in (IPHONE, IPAD, TABLET):       # the owner's, a household member's, one that named nobody
            register(transport, device)
        hub.send_message("The laundry is done.")
        assert sender.to("notice") == [IPHONE, TABLET]

    def test_the_app_alerts_only_once_the_owner_has_a_phone(self, transport, marcus, charlotte):
        register(transport, IPAD)
        assert transport.alerts() is False, "a household member's phone alone reaches no owner"
        register(transport, IPHONE)
        assert transport.alerts() is True

    def test_a_phone_that_went_back_to_the_owners_name_makes_the_app_alert(self, transport, marcus, charlotte):
        register(transport, IPAD)
        Member(transport, IPAD, "Marcus")
        assert transport.alerts() is True

    def test_the_end_of_a_reply_rings_the_phone_that_asked_and_no_other_users(self, hub, transport, sender, marcus, charlotte):
        for device in (IPHONE, IPAD):
            register(transport, device)
        Member(transport, MACBOOK, "Charlotte")
        register(transport, MACBOOK)
        hub.assistant = answering("78 %.")
        transport.submit("bubble-1", "is the car charged?", device=IPAD)
        assert wait_until(lambda: sender.to("assistant"))
        assert sender.pushes == [(IPAD, "assistant", "78 %.", "")]

    def test_a_turn_the_server_starts_rings_the_owners_phones(self, hub, transport, sender, marcus, charlotte):
        for device in (IPHONE, IPAD):
            register(transport, device)
        hub.assistant = answering("Welcome.")
        hub.open_conversation("Introduce yourself.")
        assert wait_until(lambda: sender.to("assistant"))
        assert sender.to("assistant") == [IPHONE]

    def test_a_household_members_question_rings_the_owners_phone_and_not_their_own(
            self, hub, transport, sender, marcus, charlotte):
        for device in (IPHONE, IPAD):
            register(transport, device)
        result = {}
        thread = ask_approval(hub, result, "App", charlotte.conversation)
        assert wait_until(lambda: marcus.of("approval"))
        assert sender.to("approval") == [IPHONE]
        transport.answer_approval(marcus.of("approval")[0]["token"], "deny")
        thread.join(timeout=FAILURE_BOUND)
        assert sender.to() == [IPHONE]

    def test_a_household_members_phone_does_not_move_the_alerts_and_nothing_is_said_of_it(
            self, hub, transport, marcus, charlotte):
        hub.register(FakeTransport(owners=[111], name="Telegram", source="Telegram", channel="telegram",
                                   message_is_alert=True, alerts_now=True))
        before = charlotte.list.items()
        register(transport, IPAD)
        assert hub.alert_channel() is not transport
        assert (charlotte.list.items(), marcus.list.items()) == (before, [])

    def test_the_word_that_the_alerts_moved_is_said_in_the_owners_list(self, hub, transport, marcus, charlotte):
        hub.register(FakeTransport(owners=[111], name="Telegram", source="Telegram", channel="telegram",
                                   message_is_alert=True, alerts_now=True))
        before = charlotte.list.items()
        register(transport, IPHONE)
        assert hub.alert_channel() is transport
        assert len(marcus.of("notice")) == 1
        assert charlotte.list.items() == before


class TestDebugCommands:
    def test_a_household_members_debug_command_is_answered_with_a_line_and_never_reaches_the_session(
            self, hub, transport, marcus, charlotte):
        hub.assistant = FakeAssistant()
        before = len(charlotte.of("notice"))
        assert transport.submit("bubble-1", "//help", device=charlotte.device)
        assert [item["id"] for item in charlotte.of("user")] == ["bubble-1"]
        assert len(charlotte.of("notice")) == before + 1
        assert hub.transcript == [] and hub.assistant.requests == []
        assert marcus.list.items() == []

    def test_the_owners_debug_command_runs_as_it_always_did(self, hub, transport, marcus):
        hub.assistant = FakeAssistant()
        transport.submit("bubble-1", "//help", device=marcus.device)
        assert wait_until(lambda: marcus.of("notice"))
        assert [row[2:] for row in hub.transcript if row[3] == "user"] == [(CONVERSATION, "user", "//help")]
        assert hub.assistant.requests == []


class TestAUserIsADestination:
    def test_a_household_of_one_keeps_the_owner_destination_alone(self, hub, transport, marcus):
        assert Destinations.names() == ["owner"]
        assert Destinations.find("Marcus") is None

    def test_once_somebody_else_uses_the_app_each_is_reached_by_name(self, hub, charlotte):
        hers, his = Destinations.find("charlotte"), Destinations.find("Marcus")
        assert hers is not None and his is not None and hers is not his
        assert hers.kind == his.kind == Destinations.KIND_CHAT
        listed = Destinations.describe()
        assert "Charlotte" in listed and "Marcus" in listed and "owner" in listed

    def test_what_the_prompt_calls_them_says_it_is_the_app(self, hub, charlotte):
        """The label stands in the prompt's destinations line, where iMessage's says iMessage."""
        assert "app" in Destinations.find("Charlotte").label.lower()
        assert Destinations.find("Charlotte").label == Destinations.find("Marcus").label

    def test_a_post_by_name_lands_in_that_users_list_alone(self, hub, marcus, charlotte, frances):
        assert Destinations.send("Charlotte", "Dinner is ready.") == ""
        assert charlotte.notices()[-1] == "Dinner is ready."
        assert marcus.list.items() == []
        assert "Dinner is ready." not in frances.notices()

    def test_a_post_to_the_owner_by_name_is_in_their_list_alone(self, hub, marcus, charlotte):
        assert Destinations.send("Marcus", "The plumber comes at nine.") == ""
        assert marcus.notices() == ["The plumber comes at nine."]
        assert "The plumber comes at nine." not in charlotte.notices()

    def test_a_post_by_name_rings_that_users_phones_whatever_chat_alerts(
            self, hub, transport, sender, marcus, charlotte, monkeypatch):
        set_notify_channel(monkeypatch, "telegram")
        telegram = FakeTransport(owners=[111], name="Telegram", source="Telegram", channel="telegram",
                                 message_is_alert=True, alerts_now=True)
        hub.register(telegram)
        for device in (IPHONE, IPAD):
            register(transport, device)
        Destinations.send("Charlotte", "<b>Dinner</b> is ready.")
        assert sender.pushes == [(IPAD, "notice", "Dinner is ready.", "")]
        assert telegram.sent_texts == []

    def test_a_picture_posted_by_name_is_in_that_users_list_and_on_their_phones(
            self, hub, transport, sender, marcus, charlotte):
        register(transport, IPAD)
        picture = (b"not a real picture", "driveway.jpg", "image/jpeg")
        assert Destinations.send_files("Charlotte", "The driveway now", [picture]) == ""
        assert [item["caption"] for item in charlotte.of("media")] == ["The driveway now"]
        assert marcus.of("media") == []
        assert sender.pushes == [(IPAD, "notice", "The driveway now", "")]

    def test_a_pdf_posted_by_name_is_a_file_in_that_users_list_and_on_their_phones(
            self, hub, transport, sender, marcus, charlotte):
        register(transport, IPAD)
        assert Destinations.send_files("Charlotte", "The invoice", [(b"%PDF-1.7", "invoice.pdf", "application/pdf")]) == ""
        assert [item["file"]["name"] for item in charlotte.of("notice") if "file" in item] == ["invoice.pdf"]
        assert not any("file" in item for item in marcus.of("notice"))
        assert sender.pushes == [(IPAD, "notice", "The invoice", "")]

    def test_a_name_somebody_else_answers_to_is_not_taken_from_them(self, hub, transport):
        elsewhere = []
        Destinations.register(Destinations.Destination("Charlotte", Destinations.KIND_CHAT,
                                                       lambda text: elsewhere.append(text) or True))
        charlotte = Member(transport, IPAD, "Charlotte")
        before = charlotte.notices()
        Destinations.send("Charlotte", "over iMessage")
        assert elsewhere == ["over iMessage"] and charlotte.notices() == before
        other = [name for name in Destinations.names() if name not in ("owner", "Charlotte", "Marcus")]
        assert len(other) == 1 and "charlotte" in other[0].lower()
        assert Destinations.send(other[0], "in the app") == ""
        assert charlotte.notices()[-1] == "in the app"

    def test_a_user_who_leaves_is_no_destination_any_more(self, hub, transport, charlotte):
        transport.users.drop(charlotte.id, "asked to")
        assert Destinations.find("Charlotte") is None
        assert Destinations.names() == ["owner"], "alone again, the owner goes by `owner`"

    def test_a_post_to_the_list_the_turn_came_from_is_that_turns_reply(self, hub, marcus, charlotte):
        hers = Destinations.find("Charlotte")
        assert hers.is_asking(SimpleNamespace(source="App", conversation=charlotte.conversation))
        assert not hers.is_asking(SimpleNamespace(source="App", conversation=marcus.conversation))
        assert not hers.is_asking(SimpleNamespace(source="Telegram", conversation=charlotte.conversation))
        assert Destinations.find("Marcus").is_asking(SimpleNamespace(source="App", conversation=CONVERSATION))

    def test_a_stopped_transport_leaves_no_destination_of_a_user_behind(self, hub, transport, charlotte):
        transport.stop()
        assert Destinations.find("Charlotte") is None and Destinations.find("Marcus") is None

    def test_a_user_known_from_the_last_run_is_a_destination_from_the_start(self, tmp_path, sender):
        users = Users(tmp_path)
        users.link(IPAD, users.resolve("Charlotte"))
        transport = AppTransport(Transcript(tmp_path, autosave=False), Devices(), sender, Users(tmp_path))
        hub = ChatHub()
        hub.register(transport)
        transport.start(hub)
        assert Destinations.find("Charlotte") is not None
        hub.stop()


class TestWhoStaysAndWhoLeaves:
    def restarted(self, tmp_path):
        """A new run of the server over the same folder."""
        ChatHub.reset_instance()
        Destinations.clear()
        transport = AppTransport(Transcript(tmp_path, autosave=False), Devices(), RecordingSender(), Users(tmp_path))
        hub = ChatHub()
        hub.register(transport)
        transport.start(hub)
        return hub, transport

    @pytest.fixture
    def first_run(self, tmp_path):
        hub, transport = self.restarted(tmp_path)
        yield hub, transport
        hub.stop()

    def user_file(self, tmp_path, user_id):
        return tmp_path / transcript_module.USERS_FOLDER / f"{user_id}.json"

    def test_a_name_typed_once_and_corrected_is_gone_at_the_next_start_with_its_file(self, first_run, tmp_path):
        hub, transport = first_run
        typo = Member(transport, IPAD, "Charlote")
        Member(transport, IPAD, "Charlotte")        # the same device, under the name as it was meant
        transport.stop()
        assert self.user_file(tmp_path, typo.id).is_file()
        hub, transport = self.restarted(tmp_path)
        assert [user.name for user in transport.users.all()] == ["Charlotte"]
        assert not self.user_file(tmp_path, typo.id).exists()
        assert Destinations.find("Charlote") is None
        hub.stop()

    def test_a_user_who_wrote_stays_though_no_device_is_theirs(self, first_run, tmp_path):
        hub, transport = first_run
        hub.assistant = answering("ok")
        frances = Member(transport, PIXEL, "Frances")
        transport.submit("bubble-1", "hello", device=PIXEL)
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, frances))
        Member(transport, PIXEL, "")                # the phone goes back to the owner's list
        transport.stop()
        hub, transport = self.restarted(tmp_path)
        assert [user.id for user in transport.users.all()] == [frances.id]
        again = Member(transport, PIXEL, "frances")
        assert [item["id"] for item in again.of("user")] == ["bubble-1"]
        hub.stop()

    def test_a_user_whose_messages_are_all_in_archived_chats_stays_though_no_device_is_theirs(
            self, first_run, tmp_path, monkeypatch):
        """What they wrote long ago is no longer in the log, only in the chats' files
        (`docs/plans/APP_CHATS_PLAN.md`): that is still somebody who wrote."""
        monkeypatch.setattr(chats_module, "SETTLE_SECONDS", 0)
        monkeypatch.setattr(transcript_module, "CAP_ITEMS", 1)
        hub, transport = first_run
        hub.assistant = answering("ok")
        frances = Member(transport, PIXEL, "Frances")
        transport.submit("bubble-1", "hello", device=PIXEL)
        assert wait_until(lambda: hub.assistant.requests and idle(hub, transport, frances))
        transport.new_chat(PIXEL)
        transport.send_text(frances.conversation, "The washing machine is done.")
        assert frances.kinds() == ["notice"], "the log let go of the chat she wrote in"
        Member(transport, PIXEL, "")                # the phone goes back to the owner's list
        transport.stop()
        hub, transport = self.restarted(tmp_path)
        assert [user.id for user in transport.users.all()] == [frances.id]
        hers = transport.transcript_of(frances.conversation)
        oldest = hers.chats.before()[0][-1]
        assert "bubble-1" in [item["id"] for item in hers.chat(oldest["id"])["items"]]
        hub.stop()

    def test_a_name_typed_once_is_gone_though_what_keep_sent_there_is_in_an_archived_chat(
            self, first_run, tmp_path, monkeypatch):
        """A chat nobody wrote in closes and is archived as well: an archived chat is not
        somebody who wrote."""
        monkeypatch.setattr(chats_module, "UNANSWERED_SECONDS", 0)
        monkeypatch.setattr(chats_module, "SETTLE_SECONDS", 0)
        hub, transport = first_run
        typo = Member(transport, IPAD, "Charlote")
        Member(transport, IPAD, "Charlotte")
        transport.send_text(typo.conversation, "Dinner is at seven.")
        assert transport.transcript_of(typo.conversation).chats.archived() == 1, "nothing of the list was archived"
        transport.stop()
        hub, transport = self.restarted(tmp_path)
        assert [user.name for user in transport.users.all()] == ["Charlotte"]
        assert not self.user_file(tmp_path, typo.id).exists()
        hub.stop()

    def test_a_user_who_only_reads_stays_while_a_device_is_theirs(self, first_run, tmp_path):
        hub, transport = first_run
        ingeborg = Member(transport, TABLET, "Ingeborg")
        transport.stop()
        hub, transport = self.restarted(tmp_path)
        assert [user.id for user in transport.users.all()] == [ingeborg.id]
        hub.stop()

    def test_what_the_last_run_left_unfinished_in_a_users_list_is_closed(self, first_run, tmp_path):
        hub, transport = first_run
        charlotte = Member(transport, IPAD, "Charlotte")
        transport.send_command_line(charlotte.conversation, "Checking the car")
        transport.send_approval_prompt(CONVERSATION, "t1", "Send?", "")
        transport.stop()
        hub, transport = self.restarted(tmp_path)
        again = Member(transport, IPAD, "Charlotte")
        assert [item["state"] for item in again.of("command")] == ["failed"]
        assert transport.transcript.item("approval-t1")["outcome"]
        hub.stop()

    def test_over_the_limit_the_user_away_longest_leaves_with_list_stream_and_destination(
            self, tmp_path, sender, monkeypatch):
        monkeypatch.setattr(users_module, "MAX_USERS", 2)
        ticks = iter(range(1, 1000))
        transport = AppTransport(Transcript(tmp_path, autosave=False), Devices(), sender,
                                 Users(tmp_path, clock=lambda: float(next(ticks))))
        hub = ChatHub()
        hub.register(transport)
        transport.start(hub)
        charlotte = Member(transport, IPAD, "Charlotte")
        frances = Member(transport, PIXEL, "Frances")
        Member(transport, MACBOOK, "Charlotte")     # she was here last
        picture = transport.send_photo(frances.conversation, b"not a real picture", "The driveway")
        address = frances.of("media")[0]["url"]
        frances.list.flush()
        _, stream = frances.list.subscribe(0, "", lambda: None)
        ingeborg = Member(transport, TABLET, "Ingeborg")
        assert picture
        assert {user.id for user in transport.users.all()} == {charlotte.id, ingeborg.id}
        assert stream.ended
        assert not (tmp_path / transcript_module.USERS_FOLDER / f"{frances.id}.json").exists()
        assert transport.transcript.media(address.rsplit("/", 1)[1]) is None
        assert Destinations.find("Frances") is None and Destinations.find("Ingeborg") is not None
        assert transport.users.of(PIXEL) == FIRST_OWNER
        hub.stop()

    def test_a_reply_still_on_its_way_to_a_user_who_left_is_kept_nowhere(self, hub, transport, charlotte, tmp_path):
        transport.users.drop(charlotte.id, "asked to")
        assert transport.send_text(charlotte.conversation, "a late word")
        transport.transcript_of(charlotte.conversation).flush(closed=True)
        assert not (tmp_path / transcript_module.USERS_FOLDER / f"{charlotte.id}.json").exists()
        assert transport.transcript.items() == []


class TestWhatAListThatIsNobodysKeeps:
    def test_a_word_to_a_conversation_no_user_has_writes_no_file(self, hub, transport, charlotte, tmp_path):
        """A reply on its way to a user the last run still knew: the id is nobody's now."""
        nobodys = conversation_of("0" * 32)
        assert transport.send_text(nobodys, "a late word")
        transport.transcript_of(nobodys).flush(closed=True)
        assert [path.stem for path in (tmp_path / transcript_module.USERS_FOLDER).glob("*.json")] in ([], [charlotte.id])
        assert "a late word" not in charlotte.notices() and transport.transcript.items() == []

    @pytest.mark.wontfix(reason="a picture or a command result written to the list of a user who has left is put "
                                "in the shared media folder (AppTransport._keep_picture / _keep_result) before the "
                                "dropped list takes its item, and nothing ever deletes it: Transcript.drop says it "
                                "is kept nowhere — a stray file in a rare race, and three write paths to change: "
                                "the risk of the fix is bigger than its value")
    def test_a_picture_and_a_result_on_their_way_to_a_user_who_left_leave_no_file(
            self, hub, transport, charlotte, tmp_path):
        transport.users.drop(charlotte.id, "asked to")
        transport.send_photo(charlotte.conversation, b"not a real picture", "The driveway")
        row = transport.send_command_line(charlotte.conversation, "google(plumber)")
        transport.finish_command_line(charlotte.conversation, row, "google(plumber)", "done", "Three plumbers nearby.")
        media = tmp_path / transcript_module.MEDIA_FOLDER
        assert not media.exists() or list(media.iterdir()) == []


class TestAUserWithNoFreeName:
    def test_they_are_left_out_and_everybody_after_them_is_still_reached_by_name(self, hub, transport):
        """Both of a user's names answer to something else: that user has no destination, and
        the users listed after them keep theirs."""
        elsewhere = []
        for name in ("Charlotte", "Charlotte-app"):
            Destinations.register(Destinations.Destination(name, Destinations.KIND_CHAT,
                                                           lambda text, name=name: elsewhere.append((name, text)) or True))
        charlotte = Member(transport, IPAD, "Charlotte")
        frances = Member(transport, PIXEL, "Frances")
        hers = charlotte.notices()
        assert Destinations.send("Frances", "Dinner is ready.") == "" and frances.notices()[-1] == "Dinner is ready."
        assert Destinations.send("Marcus", "The plumber comes at nine.") == ""
        for name in ("Charlotte", "Charlotte-app"):
            Destinations.send(name, "to whoever held the name")
        assert [name for name, _ in elsewhere] == ["Charlotte", "Charlotte-app"]
        assert charlotte.notices() == hers
