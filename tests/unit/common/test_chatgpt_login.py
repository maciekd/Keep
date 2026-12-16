"""The ChatGPT plan's sign-in: the device code, the tokens on disk and their refresh — over a faked HTTP layer."""
import base64
import fcntl
import json
import threading

import pytest
import requests

from common import ChatGPTLogin
from tests.unit.waiting import FAILURE_BOUND

NOW = 1_800_000_000.0


def jwt(expires: float = NOW + 86400, plan: str = "plus", account: str = "acct-marcus") -> str:
    """An access token in OpenAI's shape: only the claims matter, nothing checks the signature."""
    claims = {"exp": expires, ChatGPTLogin.AUTH_CLAIM: {"chatgpt_plan_type": plan, "chatgpt_account_id": account}}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"header.{body}.signature"


class Answer:
    def __init__(self, status: int = 200, body=None):
        self.status_code = status
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class Wire:
    """`requests.post` / `requests.get` of the module: the calls made, answered from a queue."""

    def __init__(self):
        self.calls = []
        self.answers = []

    def post(self, url, **kwargs):
        return self._answer("POST", url, kwargs)

    def get(self, url, **kwargs):
        return self._answer("GET", url, kwargs)

    def _answer(self, method, url, kwargs):
        self.calls.append((method, url, kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def wire(monkeypatch, tmp_path):
    wire = Wire()
    monkeypatch.setattr(ChatGPTLogin.requests, "post", wire.post)
    monkeypatch.setattr(ChatGPTLogin.requests, "get", wire.get)
    monkeypatch.setattr(ChatGPTLogin, "TOKEN_PATH", tmp_path / "oauth" / "chatgpt.json")
    monkeypatch.setattr(ChatGPTLogin, "user_agent", lambda: "Keep/test")
    monkeypatch.setattr(ChatGPTLogin, "_refresh_retry_at", 0.0)
    return wire


def signed_in(access: str, refresh: str = "refresh-1") -> None:
    ChatGPTLogin.TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    ChatGPTLogin.TOKEN_PATH.write_text(json.dumps({"access_token": access, "refresh_token": refresh}))


CODE = ChatGPTLogin.DeviceCode("KEEP-4711", "device-1", 5.0, NOW + 900)


class TestDeviceCode:
    def test_begin_hands_out_the_code_and_where_to_type_it(self, wire):
        wire.answers = [Answer(200, {"user_code": "KEEP-4711", "device_auth_id": "device-1", "interval": "7"})]
        code = ChatGPTLogin.begin()
        assert (code.user_code, code.device_auth_id, code.interval) == ("KEEP-4711", "device-1", 7.0)
        assert "KEEP-4711" in code.instructions and ChatGPTLogin.VERIFY_URL in code.instructions

    def test_a_refused_start_is_a_login_error_with_the_servers_words(self, wire):
        wire.answers = [Answer(429, {"error": {"message": "slow down"}})]
        with pytest.raises(ChatGPTLogin.LoginError, match="slow down"):
            ChatGPTLogin.begin()

    def test_a_poll_before_the_code_is_typed_is_pending(self, wire):
        wire.answers = [Answer(403)]
        assert ChatGPTLogin.poll(CODE) is False
        assert not ChatGPTLogin.signed_in()

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_a_poll_openai_is_too_busy_for_is_asked_again_not_the_end_of_the_sign_in(self, wire, status):
        wire.answers = [Answer(status, {"error": {"message": "busy"}})]
        assert ChatGPTLogin.poll(CODE) is False

    def test_a_typed_code_is_exchanged_and_the_tokens_kept_owner_only(self, wire):
        access = jwt(plan="team")
        wire.answers = [Answer(200, {"authorization_code": "grant-1", "code_verifier": "verifier-1"}),
                        Answer(200, {"access_token": access, "refresh_token": "refresh-1"})]
        assert ChatGPTLogin.poll(CODE) is True
        exchange = wire.calls[1][2]["data"]
        assert (exchange["code"], exchange["code_verifier"], exchange["grant_type"]) == ("grant-1", "verifier-1",
                                                                                         "authorization_code")
        assert ChatGPTLogin.signed_in() and ChatGPTLogin.plan() == "team"
        assert ChatGPTLogin.TOKEN_PATH.stat().st_mode & 0o777 == 0o600

    def test_a_refused_exchange_names_neither_the_grant_nor_the_verifier(self, wire):
        wire.answers = [Answer(200, {"authorization_code": "grant-1", "code_verifier": "verifier-1"}),
                        Answer(400, {"error": "invalid_grant", "error_description": "the grant was used"})]
        with pytest.raises(ChatGPTLogin.LoginError) as refused:
            ChatGPTLogin.poll(CODE)
        assert "grant-1" not in str(refused.value) and "verifier-1" not in str(refused.value)
        assert not ChatGPTLogin.signed_in()

    def test_wait_polls_until_the_code_is_typed(self, wire):
        wire.answers = [Answer(403), Answer(404),
                        Answer(200, {"authorization_code": "grant-1", "code_verifier": "verifier-1"}),
                        Answer(200, {"access_token": jwt(), "refresh_token": "refresh-1"})]
        slept = []
        ChatGPTLogin.wait(CODE, sleep=slept.append, clock=lambda: NOW)
        assert slept == [5.0, 5.0, 5.0] and ChatGPTLogin.signed_in()

    def test_a_wait_that_is_called_off_stops_asking(self, wire):
        wire.answers = [Answer(403)]
        asked = iter([False, True])
        assert ChatGPTLogin.wait(CODE, sleep=lambda _: None, clock=lambda: NOW, stop=lambda: next(asked)) is False
        assert len(wire.calls) == 1

    def test_wait_gives_up_when_the_code_expires(self, wire):
        clock = iter([NOW, NOW + 600, NOW + 901])
        wire.answers = [Answer(403), Answer(403)]
        with pytest.raises(ChatGPTLogin.LoginError, match="expired"):
            ChatGPTLogin.wait(CODE, sleep=lambda _: None, clock=lambda: next(clock))


class TestTokens:
    def test_a_token_with_time_left_is_handed_out_without_a_request(self, wire):
        access = jwt(expires=NOW + 3600)
        signed_in(access)
        assert ChatGPTLogin.access_token(now=NOW) == access
        assert wire.calls == []

    def test_a_token_about_to_expire_is_refreshed_and_the_new_pair_kept(self, wire):
        signed_in(jwt(expires=NOW + 60), "refresh-1")
        fresh = jwt(expires=NOW + 86400)
        wire.answers = [Answer(200, {"access_token": fresh, "refresh_token": "refresh-2"})]
        assert ChatGPTLogin.access_token(now=NOW) == fresh
        sent = wire.calls[0][2]["data"]
        assert (sent["grant_type"], sent["refresh_token"]) == ("refresh_token", "refresh-1")
        assert json.loads(ChatGPTLogin.TOKEN_PATH.read_text()) == {"access_token": fresh, "refresh_token": "refresh-2"}

    def test_a_refresh_that_names_no_new_refresh_token_keeps_the_old_one(self, wire):
        signed_in(jwt(expires=NOW + 60), "refresh-1")
        wire.answers = [Answer(200, {"access_token": jwt()})]
        ChatGPTLogin.access_token(now=NOW)
        assert json.loads(ChatGPTLogin.TOKEN_PATH.read_text())["refresh_token"] == "refresh-1"

    @pytest.mark.parametrize("answer", [Answer(401, {"error": {"code": "refresh_token_reused"}}),
                                        Answer(400, {"error": "invalid_grant"})])
    def test_a_refresh_token_openai_no_longer_takes_ends_the_login(self, wire, answer):
        signed_in(jwt(expires=NOW + 60))
        wire.answers = [answer]
        with pytest.raises(ChatGPTLogin.NotSignedIn):
            ChatGPTLogin.access_token(now=NOW)
        assert not ChatGPTLogin.signed_in()

    @pytest.mark.parametrize("failure", [requests.ConnectionError("down"), Answer(503), Answer(400, {"error": "server_busy"})])
    def test_a_refresh_that_fails_while_the_token_still_works_hands_out_that_token(self, wire, failure):
        """Inside the margin the old token is good: a network error is no reason to fail the request —
        or to ask again with every request that follows."""
        access = jwt(expires=NOW + 60)
        signed_in(access)
        wire.answers = [failure]
        assert ChatGPTLogin.access_token(now=NOW) == access
        assert ChatGPTLogin.access_token(now=NOW + 1) == access
        assert len(wire.calls) == 1 and ChatGPTLogin.signed_in()

    def test_a_failed_refresh_is_tried_again_once_the_pause_is_over(self, wire):
        signed_in(jwt(expires=NOW + 200))
        fresh = jwt(expires=NOW + 86400)
        wire.answers = [Answer(503), Answer(200, {"access_token": fresh})]
        ChatGPTLogin.access_token(now=NOW)
        assert ChatGPTLogin.access_token(now=NOW + ChatGPTLogin.REFRESH_RETRY_SECONDS + 1) == fresh

    def test_a_refresh_that_fails_once_the_token_has_expired_fails_the_request(self, wire):
        signed_in(jwt(expires=NOW - 1))
        wire.answers = [Answer(503)]
        with pytest.raises(ChatGPTLogin.LoginError):
            ChatGPTLogin.access_token(now=NOW)
        assert ChatGPTLogin.signed_in()

    def test_a_refused_token_somebody_else_replaced_already_costs_no_second_refresh(self, wire):
        """Two requests are refused with the same token: the second finds the first one's new token in the file."""
        fresh = jwt(expires=NOW + 86400, plan="pro")
        signed_in(fresh, "refresh-2")
        assert ChatGPTLogin.access_token(force_refresh=True, now=NOW, refused=jwt(expires=NOW + 3600)) == fresh
        assert wire.calls == []

    def test_a_thread_that_finds_a_refresh_under_way_goes_on_with_the_token_it_has(self, wire):
        access = jwt(expires=NOW + 60)
        signed_in(access)
        held, release = threading.Event(), threading.Event()

        def refreshing():
            with ChatGPTLogin._lock:
                held.set()
                release.wait(FAILURE_BOUND)
        other = threading.Thread(target=refreshing)
        other.start()
        try:
            assert held.wait(FAILURE_BOUND)
            assert ChatGPTLogin.access_token(now=NOW) == access
            assert wire.calls == []
        finally:
            release.set()
            other.join()

    def test_the_tokens_are_read_and_written_under_a_lock_another_process_respects(self, wire, monkeypatch):
        signed_in(jwt(expires=NOW + 60))
        seen = []

        def refresh(url, **kwargs):
            with open(ChatGPTLogin.TOKEN_PATH.with_name(ChatGPTLogin.TOKEN_PATH.name + ".lock"), "a") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    seen.append("free")
                except BlockingIOError:
                    seen.append("held")
            return Answer(200, {"access_token": jwt(expires=NOW + 86400)})
        monkeypatch.setattr(ChatGPTLogin.requests, "post", refresh)
        ChatGPTLogin.access_token(now=NOW)
        assert seen == ["held"]

    def test_a_refused_token_can_be_refreshed_before_it_expires(self, wire):
        signed_in(jwt(expires=NOW + 3600))
        fresh = jwt(expires=NOW + 86400, plan="pro")
        wire.answers = [Answer(200, {"access_token": fresh, "refresh_token": "refresh-2"})]
        assert ChatGPTLogin.access_token(force_refresh=True, now=NOW) == fresh

    def test_no_login_is_not_signed_in(self, wire):
        with pytest.raises(ChatGPTLogin.NotSignedIn):
            ChatGPTLogin.access_token()
        assert ChatGPTLogin.plan() is None and ChatGPTLogin.account_id() is None

    def test_the_headers_carry_the_account_of_the_tokens_claims(self, wire):
        signed_in(jwt(expires=NOW * 2, account="acct-marcus"))
        headers = ChatGPTLogin.headers()
        assert headers["ChatGPT-Account-ID"] == "acct-marcus" and headers["originator"] == "keep"
        assert headers["Authorization"].startswith("Bearer header.")

    def test_log_out_forgets_the_login(self, wire):
        signed_in(jwt())
        assert ChatGPTLogin.log_out() is True
        assert not ChatGPTLogin.signed_in() and ChatGPTLogin.log_out() is False

    def test_something_that_is_no_token_has_no_claims(self):
        assert ChatGPTLogin.claims("not-a-token") == {} and ChatGPTLogin.claims("a.b.c") == {}


class TestAsking:
    def test_usage_leaves_out_who_the_account_is(self, wire):
        signed_in(jwt(expires=NOW * 2))
        wire.answers = [Answer(200, {"plan_type": "plus", "email": "m@mlab.test", "user_id": "user-1",
                                     "account_id": "acct-marcus", "rate_limit": {"primary_window": {"used_percent": 12}}})]
        assert ChatGPTLogin.usage() == {"plan_type": "plus", "rate_limit": {"primary_window": {"used_percent": 12}}}

    def test_a_refused_token_is_refreshed_once_for_the_question(self, wire):
        signed_in(jwt(expires=NOW * 2))
        wire.answers = [Answer(401), Answer(200, {"access_token": jwt(expires=NOW * 2, plan="pro")}),
                        Answer(200, {"plan_type": "pro"})]
        assert ChatGPTLogin.usage() == {"plan_type": "pro"}
        assert [method for method, _, _ in wire.calls] == ["GET", "POST", "GET"]
        first, _, second = (call[2].get("headers", {}).get("Authorization") for call in wire.calls)
        assert first != second

    def test_nothing_is_asked_without_a_login(self, wire):
        assert ChatGPTLogin.usage() is None and ChatGPTLogin.models() == []
        assert wire.calls == []

    def test_an_address_that_does_not_answer_gives_none(self, wire):
        signed_in(jwt(expires=NOW * 2))
        wire.answers = [requests.ConnectionError("down")]
        assert ChatGPTLogin.usage() is None

    def test_the_models_are_the_slugs_of_the_list(self, wire):
        signed_in(jwt(expires=NOW * 2))
        wire.answers = [Answer(200, {"models": [{"slug": "gpt-6.3-astra"}, {"id": "gpt-6-luna"}, "junk"]})]
        assert ChatGPTLogin.models() == ["gpt-6.3-astra", "gpt-6-luna"]


class TestWhatDoesNotGetThrough:
    def test_a_start_that_cannot_reach_openai_is_a_login_error(self, wire):
        wire.answers = [requests.ConnectionError("down")]
        with pytest.raises(ChatGPTLogin.LoginError):
            ChatGPTLogin.begin()

    def test_a_poll_that_does_not_get_through_is_asked_again_not_the_end_of_the_sign_in(self, wire):
        """The owner is typing the code meanwhile: a network blip of the server's must not cost it."""
        wire.answers = [requests.ConnectionError("down"),
                        Answer(200, {"authorization_code": "grant-1", "code_verifier": "verifier-1"}),
                        Answer(200, {"access_token": jwt(), "refresh_token": "refresh-1"})]
        assert ChatGPTLogin.wait(CODE, sleep=lambda _: None, clock=lambda: NOW) is True
        assert ChatGPTLogin.signed_in()

    def test_a_poll_openai_refuses_for_good_ends_the_wait_with_its_words(self, wire):
        wire.answers = [Answer(400, {"error_description": "the code was denied"}), Answer(403)]
        with pytest.raises(ChatGPTLogin.LoginError, match="the code was denied"):
            ChatGPTLogin.wait(CODE, sleep=lambda _: None, clock=lambda: NOW)
        assert len(wire.calls) == 1

    def test_an_exchange_that_cannot_reach_openai_is_a_login_error_and_keeps_nothing(self, wire):
        wire.answers = [Answer(200, {"authorization_code": "grant-1", "code_verifier": "verifier-1"}),
                        requests.ConnectionError("down")]
        with pytest.raises(ChatGPTLogin.LoginError):
            ChatGPTLogin.poll(CODE)
        assert not ChatGPTLogin.signed_in()

    def test_a_token_without_a_refresh_token_is_used_until_it_expires_and_then_is_no_login(self, wire):
        """Nothing to refresh with: no request is made either way."""
        access = jwt(expires=NOW + 60)
        signed_in(access, refresh="")
        assert ChatGPTLogin.access_token(now=NOW) == access
        with pytest.raises(ChatGPTLogin.NotSignedIn):
            ChatGPTLogin.access_token(now=NOW + 61)
        assert wire.calls == []

    @pytest.mark.parametrize("answer", [Answer(500, {"error": {"message": "busy"}}), Answer(200), Answer(200, ["junk"])],
                             ids=["a server error", "no JSON", "JSON that is no object"])
    def test_a_usage_answer_that_cannot_be_read_is_none(self, wire, answer):
        signed_in(jwt(expires=NOW * 2))
        wire.answers = [answer]
        assert ChatGPTLogin.usage() is None


class Stream(Answer):
    """An answer read as an event stream, the way `requests.post(stream=True)` hands it over."""

    def __init__(self, status: int = 200, body=None, lines=()):
        super().__init__(status, body)
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_lines(self):
        return iter(self._lines)


def data(**event) -> bytes:
    return b"data: " + json.dumps(event).encode()


class TestProof:
    """`prove`: what the installer asks before it writes `cloud_backend: chatgpt_plan`."""

    @pytest.fixture(autouse=True)
    def login(self, wire):
        self.access = jwt(expires=NOW * 2)
        signed_in(self.access)

    def test_a_completed_answer_is_the_proof_asked_of_the_codex_address_on_the_login(self, wire):
        wire.answers = [Stream(lines=[b"event: response.created", b"", b"data: not json",
                                      data(type="response.output_text.delta", delta="OK"), "data: " + json.dumps(
                                          {"type": "response.completed"})])]
        assert ChatGPTLogin.prove("gpt-6-luna") is None
        _, url, sent = wire.calls[0]
        assert url.startswith(ChatGPTLogin.CODEX_BASE)
        assert sent["headers"]["Authorization"] == f"Bearer {self.access}" and sent["json"]["model"] == "gpt-6-luna"

    def test_a_refused_request_fails_with_the_servers_words(self, wire):
        wire.answers = [Stream(400, {"detail": "The model is not supported on this plan"})]
        with pytest.raises(ChatGPTLogin.LoginError, match="not supported on this plan"):
            ChatGPTLogin.prove()

    @pytest.mark.parametrize("failure", [{"type": "response.failed", "response": {"error": {"message": "out of capacity"}}},
                                         {"type": "error", "message": "out of capacity"}],
                             ids=["a failed response", "an error event"])
    def test_a_failure_inside_the_stream_fails_with_its_message(self, wire, failure):
        wire.answers = [Stream(lines=[data(**failure), data(type="response.completed")])]
        with pytest.raises(ChatGPTLogin.LoginError, match="out of capacity"):
            ChatGPTLogin.prove()

    def test_a_stream_that_ends_without_its_final_event_is_no_proof(self, wire):
        wire.answers = [Stream(lines=[data(type="response.output_text.delta", delta="OK")])]
        with pytest.raises(ChatGPTLogin.LoginError):
            ChatGPTLogin.prove()

    def test_an_address_out_of_reach_is_a_login_error(self, wire):
        wire.answers = [requests.ConnectionError("down")]
        with pytest.raises(ChatGPTLogin.LoginError):
            ChatGPTLogin.prove()
