"""The ChatGPT plan's sign-in as a chat runs it: what the chat is told, who may replace a sign-in, and what the note at the end says."""
import pytest

from assistant import Backups
from assistant.commands import ChatGPTSignIn
from assistant.commands.DebugCommands import DebugCommands
from common import ChatGPTLogin

FAR = 4_000_000_000.0
READ_THE_LIMITS_AGAIN = ChatGPTSignIn._take_requests_again     # the real one: the fixture stands in for it
CODE = ChatGPTLogin.DeviceCode("KEEP-4711", "device-1", 5.0, FAR)
NEWER = ChatGPTLogin.DeviceCode("KEEP-4712", "device-2", 5.0, FAR)


class SignIn:
    """The sign-in with OpenAI, the chats and the waiting threads stood in for."""

    def __init__(self):
        self.codes = [CODE, NEWER]      # what OpenAI hands out, in order
        self.signed_in = False
        self.token_works = True
        self.in_use = False
        self.notes = []                 # what the chats were told
        self.waits = []                 # (code, was the install signed in) a thread was started for
        self.limits_read = 0

    def begin(self):
        code = self.codes.pop(0)
        if isinstance(code, Exception):
            raise code
        return code

    def access_token(self):
        if not self.token_works:
            self.signed_in = False      # as ChatGPTLogin does with a login its refresh finds dead
            raise ChatGPTLogin.NotSignedIn("no longer valid")
        return "token"


@pytest.fixture
def sign_in(monkeypatch):
    state = SignIn()
    monkeypatch.setattr(ChatGPTLogin, "begin", state.begin)
    monkeypatch.setattr(ChatGPTLogin, "signed_in", lambda: state.signed_in)
    monkeypatch.setattr(ChatGPTLogin, "access_token", state.access_token)
    monkeypatch.setattr(ChatGPTLogin, "plan", lambda: "team")
    monkeypatch.setattr(ChatGPTSignIn, "system_note", lambda source, text: state.notes.append(text))
    monkeypatch.setattr(ChatGPTSignIn, "_in_use", lambda: state.in_use)
    monkeypatch.setattr(ChatGPTSignIn, "_take_requests_again", lambda: setattr(state, "limits_read", state.limits_read + 1))
    monkeypatch.setattr(ChatGPTSignIn, "_pending", None)

    class Thread:
        def __init__(self, target, args, **kwargs):
            self.args = args

        def start(self):
            state.waits.append(self.args)
    monkeypatch.setattr(ChatGPTSignIn.threading, "Thread", Thread)
    return state


def typed(sign_in, monkeypatch):
    """The owner types the code: the wait ends signed in."""
    def wait(code, stop=None):
        sign_in.signed_in = True
        return True
    monkeypatch.setattr(ChatGPTLogin, "wait", wait)


def expires(monkeypatch):
    def wait(code, stop=None):
        raise ChatGPTLogin.LoginError("the code expired before it was entered")
    monkeypatch.setattr(ChatGPTLogin, "wait", wait)


class TestTheModelsCommand:
    def test_an_install_without_a_sign_in_gets_a_code_and_the_address_in_the_reply(self, sign_in):
        text = ChatGPTSignIn.ask(from_chat=True)
        assert "KEEP-4711" in text and ChatGPTLogin.VERIFY_URL in text
        assert sign_in.waits == [(CODE, False)]

    def test_the_code_goes_out_in_the_reply_alone_never_in_a_note(self, sign_in):
        """A note's opening is written to the log; a reply is the chat's."""
        ChatGPTSignIn.ask(from_chat=True)
        assert sign_in.notes == []

    def test_a_working_sign_in_is_not_replaced_on_the_models_word(self, sign_in):
        sign_in.signed_in = True
        text = ChatGPTSignIn.ask(from_chat=True)
        assert sign_in.waits == [] and sign_in.codes == [CODE, NEWER]
        assert "Team" in text and "//chatgpt_login" in text

    def test_a_sign_in_that_no_longer_refreshes_is_none(self, sign_in):
        sign_in.signed_in, sign_in.token_works = True, False
        assert "KEEP-4711" in ChatGPTSignIn.ask(from_chat=True)

    def test_a_request_nobody_reads_starts_no_sign_in(self, sign_in):
        text = ChatGPTSignIn.ask(from_chat=False)
        assert sign_in.waits == [] and sign_in.notes == [] and "//chatgpt_login" in text


class TestTheOwnersCommand:
    def test_it_needs_no_model_and_replaces_a_working_sign_in(self, sign_in):
        sign_in.signed_in = True
        text = DebugCommands().handle("//chatgpt_login")
        assert "KEEP-4711" in text and sign_in.waits == [(CODE, True)]

    def test_a_sign_in_that_cannot_start_says_why_and_waits_for_nothing(self, sign_in):
        sign_in.codes = [ChatGPTLogin.LoginError("OpenAI refused to start a sign-in (HTTP 429)")]
        text = ChatGPTSignIn.start()
        assert "HTTP 429" in text and sign_in.waits == []


class TestTheEnd:
    def test_a_typed_code_ends_in_a_note_naming_the_plan_and_what_is_still_to_do(self, sign_in, monkeypatch):
        ChatGPTSignIn.start()
        typed(sign_in, monkeypatch)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert len(sign_in.notes) == 1 and sign_in.limits_read == 0
        assert "Team" in sign_in.notes[0] and "cloud_backend" in sign_in.notes[0]

    def test_on_the_plan_route_the_limits_are_read_again_after_the_sign_in(self, sign_in, monkeypatch):
        sign_in.in_use = True
        ChatGPTSignIn.start()
        typed(sign_in, monkeypatch)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert sign_in.limits_read == 1 and "cloud_backend" not in sign_in.notes[0]

    def test_an_expired_code_ends_in_a_note_asking_for_a_new_one(self, sign_in, monkeypatch):
        ChatGPTSignIn.start()
        expires(monkeypatch)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert len(sign_in.notes) == 1 and "expired" in sign_in.notes[0]

    def test_a_second_start_replaces_the_first_whose_waiter_ends_without_a_word(self, sign_in, monkeypatch):
        ChatGPTSignIn.start()
        ChatGPTSignIn.start()
        asked = {}

        def wait(code, stop=None):
            asked[code.user_code] = stop()
            if stop():
                return False
            sign_in.signed_in = True
            return True
        monkeypatch.setattr(ChatGPTLogin, "wait", wait)
        first, second = sign_in.waits
        ChatGPTSignIn.finish(*first)
        assert asked == {"KEEP-4711": True} and sign_in.notes == []
        ChatGPTSignIn.finish(*second)
        assert asked["KEEP-4712"] is False and len(sign_in.notes) == 1 and "signed in" in sign_in.notes[0]

    def test_a_code_that_expires_after_the_install_was_signed_in_another_way_says_nothing(self, sign_in, monkeypatch):
        ChatGPTSignIn.start()
        sign_in.signed_in = True        # the installer, or a waiter of another process
        expires(monkeypatch)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert sign_in.notes == []

    def test_a_code_that_expires_while_the_old_sign_in_stands_is_still_reported(self, sign_in, monkeypatch):
        sign_in.signed_in = True
        ChatGPTSignIn.start()
        expires(monkeypatch)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert len(sign_in.notes) == 1 and "expired" in sign_in.notes[0]


def test_a_wipe_takes_the_sign_in_with_it():
    assert ChatGPTLogin.TOKEN_PATH in [path for path, _ in Backups.STATE]


class TestWhatCannotBeToldForSure:
    def test_a_sign_in_that_cannot_be_checked_right_now_is_not_replaced_on_the_models_word(self, sign_in, monkeypatch):
        """OpenAI out of reach says nothing about the login: a code handed out now would replace a good one."""
        def unreachable():
            raise ChatGPTLogin.LoginError("OpenAI's sign-in could not be reached")
        sign_in.signed_in = True
        monkeypatch.setattr(ChatGPTLogin, "access_token", unreachable)
        ChatGPTSignIn.ask(from_chat=True)
        assert sign_in.waits == [] and sign_in.codes == [CODE, NEWER]

    def test_a_wait_that_breaks_still_tells_the_chat_and_leaves_room_for_a_new_code(self, sign_in, monkeypatch):
        def broken(code, stop=None):
            raise KeyError("authorization_code")
        ChatGPTSignIn.start()
        monkeypatch.setattr(ChatGPTLogin, "wait", broken)
        ChatGPTSignIn.finish(*sign_in.waits[0])
        assert len(sign_in.notes) == 1 and "did not complete" in sign_in.notes[0]
        assert ChatGPTSignIn._pending is None


class TestRequestsAfterTheSignIn:
    def test_what_the_old_login_was_refused_is_forgotten_and_the_limits_are_the_new_plans(self, monkeypatch):
        from assistant.llm.ChatGPTPlanLLM import ChatGPTPlanLLM
        from assistant.llm.OpenAIResponsesLLM import Outage
        from assistant.PlanUsage import CHATGPT_PLAN, PlanUsage
        outage = Outage()
        outage.refuse("ChatGPT Plus's weekly limit is reached", until=FAR)
        monkeypatch.setattr(ChatGPTPlanLLM, "_outage", outage)
        monkeypatch.setattr(ChatGPTPlanLLM, "_not_included", {"gpt-6-luna": ("the plan does not include gpt-6-luna", FAR)})
        answer = {"plan_type": "pro", "rate_limit": {"primary_window": {"used_percent": 3}}}
        usage = PlanUsage(route=lambda: CHATGPT_PLAN, fetchers={CHATGPT_PLAN: lambda: answer})
        monkeypatch.setattr(PlanUsage, "shared", classmethod(lambda cls: usage))
        luna, astra = ChatGPTPlanLLM("gpt-6-luna"), ChatGPTPlanLLM("gpt-6.3-astra")
        assert luna.unavailable() and astra.unavailable()

        READ_THE_LIMITS_AGAIN()

        assert luna.unavailable() is None and astra.unavailable() is None
        assert usage.reading().plan == "ChatGPT Pro"
