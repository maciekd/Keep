"""The Responses wire on an API key and on a ChatGPT plan's login — over a faked HTTP client."""
import base64
import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from assistant import PlanUsage as plan_usage_module
from assistant.PlanUsage import CHATGPT_PLAN, FIVE_HOUR, PlanUsage
from assistant.llm import ChatGPTPlanLLM as plan_module
from assistant.llm import OpenAIResponsesLLM as wire_module
from assistant.llm.AbstractLLM import AbstractLLM, LLMRefusalError, LLMUnavailable, Thinking, take_thinking
from assistant.llm.ChatGPTPlanLLM import ChatGPTPlanLLM
from assistant.llm.OpenAIResponsesLLM import OpenAIResponsesLLM, Outage
from common import ChatGPTLogin
from common.RequestKilledException import RequestKilledException

MARK = AbstractLLM.CACHE_BREAKPOINT_MARKER
NOW = 1_800_000_000.0


def event(kind: str, **fields) -> str:
    return "data: " + json.dumps({"type": kind, **fields})


def completed(input_tokens=1000, cached=0, written=0, long_lived=0, output=20, kind="response.completed", **response):
    usage = {"input_tokens": input_tokens, "output_tokens": output,
             "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written,
                                      "cache_write_tokens_details": {"ttl_12h_tokens": long_lived}}}
    return event(kind, response={"usage": usage, **response})


def reply(*texts: str, **usage) -> list[str]:
    return [event("response.output_text.delta", delta=text) for text in texts] + [completed(**usage)]


class Response:
    """An answer of the address: a status, headers and either an error body or the lines of an
    event stream, which arrive as bytes cut at arbitrary places — as they do off a socket."""

    def __init__(self, status=200, lines=(), body=None, headers=None, error=None, chunk=7):
        self.status_code, self._lines, self._body, self._error = status, list(lines), body, error
        self.headers = httpx.Headers(headers or {})
        self.text = json.dumps(body) if body is not None else ""
        self._chunk = chunk

    def read(self):
        return b""

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body

    def iter_bytes(self):
        raw = "".join(line + "\n\n" for line in self._lines).encode()
        for start in range(0, len(raw), self._chunk):
            yield raw[start:start + self._chunk]
        if self._error:
            raise self._error


class Client:
    """The httpx client of a backend: the requests it was asked for, answered from a queue."""

    def __init__(self, *responses: Response):
        self.responses = list(responses)
        self.requests = []

    @contextmanager
    def stream(self, method, url, json=None, headers=None):
        self.requests.append({"url": url, "body": json, "headers": headers})
        yield self.responses.pop(0)


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    """No test reads or writes this install's cache id, remembers another's refusal, waits out a
    retry or reads the real clock: the wire's clock stands at NOW."""
    monkeypatch.setattr(wire_module, "INSTALL_ID_PATH", tmp_path / "openai_cache_id")
    monkeypatch.setattr(wire_module, "_install_id", None)
    monkeypatch.setattr(OpenAIResponsesLLM, "_outage", Outage())
    monkeypatch.setattr(ChatGPTPlanLLM, "_outage", Outage())
    monkeypatch.setattr(ChatGPTPlanLLM, "_not_included", {})
    monkeypatch.setattr(wire_module, "time", SimpleNamespace(time=lambda: NOW, sleep=lambda _: None))
    monkeypatch.setattr(wire_module.config, "get_api_key", lambda name: "sk-fictional")


@pytest.fixture
def usage(monkeypatch):
    """The plan's limits, on the ChatGPT route and with no vendor to ask."""
    usage = PlanUsage(route=lambda: CHATGPT_PLAN, fetchers={})
    monkeypatch.setattr(plan_usage_module.PlanUsage, "shared", classmethod(lambda cls: usage))
    return usage


@pytest.fixture
def login(monkeypatch):
    """A ChatGPT sign-in: the headers a request would carry, and whether a refresh was forced."""
    forced = []

    def headers(force_refresh=False, refused=None):
        forced.append((force_refresh, refused) if force_refresh else False)
        return {"Authorization": "Bearer fictional", "ChatGPT-Account-ID": "acct-marcus", "originator": "keep"}
    monkeypatch.setattr(ChatGPTLogin, "headers", headers)
    monkeypatch.setattr(ChatGPTLogin, "signed_in", lambda: True)
    return forced


def backend(cls, *responses: Response, model="gpt-6.3-astra"):
    llm = cls(model)
    llm.initialize()
    llm.client = Client(*responses)
    return llm


CHAT = [{"role": "system", "content": f"You are Keep.{MARK}The house.{MARK}It is 14:02."},
        {"role": "user", "content": "Is the garage closed?"},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "And the front door?"}]


class TestRequest:
    def test_the_system_prompt_goes_first_as_developer_messages_split_at_its_last_marker(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("Locked.")))
        llm.create_completion(CHAT)
        items = llm.client.requests[0]["body"]["input"]
        assert [item["role"] for item in items] == ["developer", "developer", "user", "assistant", "user"]
        stable, volatile = items[0]["content"][0]["text"], items[1]["content"][0]["text"]
        assert stable == "You are Keep.The house." and volatile == "It is 14:02."
        assert MARK not in json.dumps(llm.client.requests[0]["body"])

    def test_a_turn_is_typed_by_who_said_it(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("Locked.")))
        llm.create_completion(CHAT)
        kinds = [item["content"][0]["type"] for item in llm.client.requests[0]["body"]["input"]]
        assert kinds == ["input_text", "input_text", "input_text", "output_text", "input_text"]

    def test_a_picture_of_a_turn_is_sent_as_a_data_url_and_an_empty_turn_left_out(self):
        picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("A door.")))
        llm.create_completion([{"role": "user", "content": [picture, {"type": "text", "text": "What is this?"}]},
                               {"role": "assistant", "content": "  "},
                               {"role": "user", "content": "Well?"}])
        items = llm.client.requests[0]["body"]["input"]
        assert len(items) == 2
        assert items[0]["content"][0] == {"type": "input_image", "image_url": "data:image/png;base64,QUJD"}

    def test_nothing_is_stored_and_the_cache_key_holds_still_between_requests(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("One.")), Response(lines=reply("Two.")))
        llm.create_completion(CHAT)
        llm.create_completion(CHAT + [{"role": "assistant", "content": "Locked."}, {"role": "user", "content": "Thanks"}])
        first, second = (request["body"] for request in llm.client.requests)
        assert first["store"] is False and first["stream"] is True
        assert first["prompt_cache_key"] == second["prompt_cache_key"]
        assert second["input"][:len(first["input"])] == first["input"]

    def test_two_models_have_two_cache_keys(self):
        astra, luna = OpenAIResponsesLLM("gpt-6.3-astra"), OpenAIResponsesLLM("gpt-6-luna")
        assert astra._cache_key() != luna._cache_key()

    def test_more_thinking_asks_for_more_effort_than_a_turn(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("a")), Response(lines=reply("b")))
        llm.create_completion(CHAT)
        llm.create_completion(CHAT, thinking=Thinking.FULL)
        turn, full = (request["body"]["reasoning"]["effort"] for request in llm.client.requests)
        order = ["low", "medium", "high"]
        assert order.index(full) > order.index(turn)

    def test_an_api_key_request_goes_to_openai_with_the_key(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("a")))
        llm.create_completion(CHAT)
        request = llm.client.requests[0]
        assert request["url"].startswith("https://api.openai.com/") and request["headers"]["Authorization"] == "Bearer sk-fictional"
        assert "session_id" not in request["headers"]

    def test_a_plan_request_goes_to_the_codex_address_under_one_session(self, login, usage):
        llm = backend(ChatGPTPlanLLM, Response(lines=reply("a")), Response(lines=reply("b")))
        llm.create_completion(CHAT)
        llm.create_completion(CHAT)
        first, second = (request["headers"] for request in llm.client.requests)
        assert llm.client.requests[0]["url"].startswith("https://chatgpt.com/backend-api/codex/")
        assert first["ChatGPT-Account-ID"] == "acct-marcus"
        assert first["session_id"] == first["x-client-request-id"] == second["session_id"]

    def test_images_of_an_image_call_join_the_last_user_turn(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("A red square.")))
        llm.create_completion_with_images([{"role": "system", "content": "Describe."}, {"role": "user", "content": "What?"}],
                                          [b"\x89PNG-bytes"])
        turn = llm.client.requests[0]["body"]["input"][-1]["content"]
        assert [part["type"] for part in turn] == ["input_image", "input_text"]
        assert turn[0]["image_url"] == "data:image/png;base64," + base64.b64encode(b"\x89PNG-bytes").decode()


class TestAnswer:
    def test_a_streaming_call_yields_the_text_as_it_comes(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("Lock", "ed.")))
        assert list(llm.create_streaming_completion(CHAT)) == ["Lock", "ed."]
        assert llm.last_stop_reason == "end_turn"

    def test_the_thinking_summary_is_handed_over_beside_a_blocking_reply(self):
        lines = [event("response.reasoning_summary_text.delta", delta="Checking the door sensor.")] + reply("Locked.")
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        assert llm.create_completion(CHAT) == "Locked."
        assert take_thinking() == "Checking the door sensor."

    def test_cached_and_written_tokens_are_counted_apart_and_priced(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("ok", input_tokens=10_000, cached=6_000, written=3_000,
                                                               long_lived=1_000, output=500)))
        llm.create_completion(CHAT)
        used = llm.last_usage
        assert (used.input_tokens, used.cache_read, used.cache_write_5m, used.cache_write_1h, used.output_tokens) == \
               (1_000, 6_000, 2_000, 1_000, 500)
        input_price, cached_price, output_price = OpenAIResponsesLLM.PRICES["gpt-6.3-astra"]
        expected = (1_000 * input_price + 6_000 * cached_price + 2_000 * input_price * 1.25
                    + 1_000 * input_price * 2.5 + 500 * output_price) / 1e6
        assert used.cost_usd == pytest.approx(expected) and used.plan is False

    def test_a_model_without_a_price_has_no_cost(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("ok")), model="gpt-7-nova")
        llm.create_completion(CHAT)
        assert llm.last_usage.cost_usd is None and llm.last_usage.output_tokens == 20

    def test_a_plan_request_is_marked_as_billed_to_nobody(self, login, usage):
        llm = backend(ChatGPTPlanLLM, Response(lines=reply("ok", input_tokens=500, cached=400)))
        llm.create_completion(CHAT)
        assert llm.last_usage.plan is True and llm.last_usage.cache_read == 400

    def test_a_reply_cut_for_length_reports_max_tokens(self):
        lines = [event("response.output_text.delta", delta="Half a"),
                 completed(kind="response.incomplete", incomplete_details={"reason": "max_output_tokens"})]
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        assert llm.create_completion(CHAT) == "Half a"
        assert llm.last_stop_reason == "max_tokens"

    def test_a_refusal_without_text_is_a_refusal_error(self):
        lines = [event("response.refusal.delta", delta="I can't help with that."), completed()]
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        with pytest.raises(LLMRefusalError):
            llm.create_completion(CHAT)

    def test_a_failure_of_the_request_inside_the_stream_carries_the_servers_words_and_is_not_asked_again(self):
        lines = [event("response.failed", response={"error": {"code": "invalid_prompt", "message": "The prompt is not allowed"}})]
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        with pytest.raises(Exception, match="The prompt is not allowed"):
            llm.create_completion(CHAT)
        assert len(llm.client.requests) == 1

    def test_a_reply_with_a_unicode_line_separator_arrives_whole(self):
        """U+2028 is legal raw inside a JSON string, and a line break to a reader that splits lines by Unicode."""
        text = "First line\u2028second line\u0085third"
        raw = "data: " + json.dumps({"type": "response.output_text.delta", "delta": text}, ensure_ascii=False)
        llm = backend(OpenAIResponsesLLM, Response(lines=[raw, completed(input_tokens=1000, cached=900)]))
        assert llm.create_completion(CHAT) == text
        assert llm.last_stop_reason == "end_turn" and llm.last_usage.cache_read == 900

    def test_carriage_returns_end_a_line_as_line_feeds_do(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=[line + "\r" for line in reply("Locked.")]))
        assert llm.create_completion(CHAT) == "Locked."


class TestFailures:
    def test_a_server_error_before_any_output_is_asked_again(self):
        llm = backend(OpenAIResponsesLLM, Response(status=503, body={"error": {"message": "busy"}}),
                      Response(lines=reply("Locked.")))
        assert llm.create_completion(CHAT) == "Locked."
        assert len(llm.client.requests) == 2

    def test_a_stream_that_ends_without_its_final_event_is_asked_again_before_any_text(self):
        cut = Response(lines=[event("response.created"), event("response.reasoning_summary_text.delta", delta="Half a thou")])
        llm = backend(OpenAIResponsesLLM, cut, Response(lines=reply("Locked.")))
        assert llm.create_completion(CHAT) == "Locked."
        assert take_thinking() == "" and len(llm.client.requests) == 2

    def test_a_stream_that_ends_without_its_final_event_after_text_is_a_dropped_connection(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=[event("response.output_text.delta", delta="Half a rep")]))
        with pytest.raises(httpx.TransportError):
            llm.create_completion(CHAT)
        assert len(llm.client.requests) == 1

    def test_a_server_error_inside_the_stream_is_asked_again_before_any_text(self):
        failed = Response(lines=[event("response.created"),
                                 event("response.failed", response={"error": {"code": "server_error", "message": "The model crashed"}})])
        llm = backend(OpenAIResponsesLLM, failed, Response(lines=reply("Locked.")))
        assert llm.create_completion(CHAT) == "Locked."

    def test_a_server_error_inside_the_stream_after_text_carries_the_servers_words(self):
        failed = Response(lines=[event("response.output_text.delta", delta="Lock"),
                                 event("response.failed", response={"error": {"code": "server_error", "message": "The model crashed"}})])
        llm = backend(OpenAIResponsesLLM, failed)
        with pytest.raises(Exception, match="The model crashed"):
            llm.create_completion(CHAT)
        assert len(llm.client.requests) == 1

    @pytest.mark.parametrize("shape", [
        lambda code: {"type": "error", "code": code, "message": "no"},                    # the error event itself
        lambda code: {"type": "error", "error": {"type": code, "message": "no"}},         # nested, named by its type
        lambda code: {"type": "response.failed", "response": {"error": {"code": code, "message": "no"}}},
    ])
    def test_a_limit_named_inside_the_stream_is_a_refusal_whatever_field_names_it(self, shape):
        llm = backend(OpenAIResponsesLLM, Response(lines=["data: " + json.dumps(shape("insufficient_quota"))]))
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.out_of_credits()
        llm = backend(OpenAIResponsesLLM, Response(lines=["data: " + json.dumps(shape("rate_limit_exceeded"))]))
        OpenAIResponsesLLM._outage.clear()
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.unavailable() and not llm.out_of_credits()

    def test_a_request_cancelled_while_it_waits_to_be_asked_again_is_not_sent_again(self, monkeypatch):
        llm = backend(OpenAIResponsesLLM, Response(status=503, body={"error": {"message": "busy"}}),
                      Response(lines=reply("Locked.")))
        monkeypatch.setattr(wire_module, "time", SimpleNamespace(time=lambda: NOW, sleep=lambda _: llm.cancel()))
        with pytest.raises(RequestKilledException):
            llm.create_completion(CHAT)
        assert len(llm.client.requests) == 1

    def test_a_bad_request_is_not_asked_again_and_says_why(self):
        llm = backend(OpenAIResponsesLLM, Response(status=400, body={"error": {"message": "Unknown model"}}))
        with pytest.raises(Exception, match="Unknown model") as failed:
            llm.create_completion(CHAT)
        assert failed.value.status_code == 400 and len(llm.client.requests) == 1

    def test_a_key_out_of_credits_is_unavailable_and_stops_the_background_work(self):
        refused = Response(status=429, body={"error": {"type": "insufficient_quota", "message": "You exceeded your quota"}})
        llm = backend(OpenAIResponsesLLM, refused)
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.out_of_credits() and llm.unavailable()
        with pytest.raises(LLMUnavailable):
            llm.create_completion_with_images(CHAT, [b"jpeg"], background=True)
        assert len(llm.client.requests) == 1

    def test_a_rate_limit_holds_background_work_but_not_a_users_request(self):
        llm = backend(OpenAIResponsesLLM, Response(status=429, body={"error": {"type": "rate_limit_exceeded"}}),
                      Response(lines=reply("Locked.")))
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.unavailable() and not llm.out_of_credits()
        assert llm.create_completion(CHAT) == "Locked."
        assert llm.unavailable() is None

    def test_a_cancelled_call_ends_as_a_killed_request(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=[event("response.output_text.delta", delta="Once upon")],
                                                   error=httpx.ReadError("hung up")))
        stream = llm.create_streaming_completion(CHAT)
        assert next(stream) == "Once upon"
        llm.cancel()
        with pytest.raises(RequestKilledException):
            next(stream)

    def test_a_dropped_connection_after_output_is_not_asked_again(self):
        llm = backend(OpenAIResponsesLLM, Response(lines=[event("response.output_text.delta", delta="Once upon")],
                                                   error=httpx.ReadError("dropped")))
        with pytest.raises(httpx.ReadError):
            list(llm.create_streaming_completion(CHAT))
        assert len(llm.client.requests) == 1


class TestPlan:
    LIMITS = {"x-codex-plan-type": "plus", "x-codex-primary-used-percent": "62", "x-codex-primary-window-minutes": "300",
              "x-codex-primary-reset-at": str(int(NOW + 3600)), "x-codex-secondary-used-percent": "31",
              "x-codex-secondary-window-minutes": "10080", "x-codex-secondary-reset-at": str(int(NOW + 86400))}

    def test_the_limits_in_an_answers_headers_reach_the_plan_usage(self, login, usage):
        llm = backend(ChatGPTPlanLLM, Response(lines=reply("ok"), headers=self.LIMITS))
        llm.create_completion(CHAT)
        reading = usage.reading()
        assert reading.plan == "ChatGPT Plus" and reading.window(FIVE_HOUR).percent == 62

    def test_a_token_the_address_refuses_is_refreshed_once(self, login, usage):
        llm = backend(ChatGPTPlanLLM, Response(status=401, body={"error": {"message": "expired"}}),
                      Response(lines=reply("Locked.")))
        assert llm.create_completion(CHAT) == "Locked."
        assert login == [False, (True, "fictional")]

    def test_a_refused_token_is_refreshed_for_one_attempt_not_for_every_retry_after_it(self, login, usage):
        llm = backend(ChatGPTPlanLLM, Response(status=401, body={"error": {"message": "expired"}}),
                      Response(status=503, body={"error": {"message": "busy"}}),
                      Response(status=503, body={"error": {"message": "busy"}}), Response(lines=reply("Locked.")))
        assert llm.create_completion(CHAT) == "Locked."
        assert login == [False, (True, "fictional"), False, False]

    def test_a_model_the_plan_does_not_include_is_refused_alone_and_fills_no_window(self, login, usage):
        refused = Response(status=429, headers={**self.LIMITS, "x-codex-primary-used-percent": "12"},
                           body={"error": {"type": "usage_not_included", "message": "not in your plan"}})
        luna = backend(ChatGPTPlanLLM, refused, model="gpt-6-luna")
        with pytest.raises(LLMUnavailable, match="gpt-6-luna"):
            luna.create_completion_with_images(CHAT, [b"jpeg"], background=True)
        assert luna.unavailable() and not usage.reading().window(FIVE_HOUR).full
        with pytest.raises(LLMUnavailable, match="gpt-6-luna"):
            luna.create_completion(CHAT)
        assert len(luna.client.requests) == 1
        astra = backend(ChatGPTPlanLLM, Response(lines=reply("Locked.")))
        assert astra.unavailable() is None and astra.create_completion(CHAT) == "Locked."

    def test_a_reached_limit_is_unavailable_until_the_reset_the_refusal_names(self, login, usage):
        reset = NOW + 1800
        refused = Response(status=429, headers={**self.LIMITS, "x-codex-primary-used-percent": "100"},
                           body={"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached",
                                           "resets_at": reset}})
        llm = backend(ChatGPTPlanLLM, refused)
        with pytest.raises(LLMUnavailable, match="5-hour"):
            llm.create_completion(CHAT)
        outage = ChatGPTPlanLLM._outage
        assert outage.until == reset and not llm.out_of_credits()
        assert outage.active(background=False, now=NOW + 10)        # a second request within the minute is told at once
        assert outage.active(background=False, now=reset + 1) is None

    def test_a_refused_users_request_is_tried_again_after_a_minute(self):
        outage = Outage()
        outage.refuse("the limit is reached", until=NOW + 3600, now=NOW)
        assert outage.active(background=False, now=NOW + 30)
        assert outage.active(background=False, now=NOW + Outage.RECHECK_SECONDS + 1) is None
        assert outage.active(background=True, now=NOW + Outage.RECHECK_SECONDS + 1)

    def test_background_work_is_not_sent_while_a_window_is_nearly_full(self, login, usage):
        usage.note_codex_headers({**self.LIMITS, "x-codex-primary-used-percent": "91",
                                  "x-codex-primary-reset-at": "99999999999"})
        llm = backend(ChatGPTPlanLLM, Response(lines=reply("A red square.")))
        with pytest.raises(LLMUnavailable, match="background work waits"):
            llm.create_completion_with_images(CHAT, [b"jpeg"], background=True)
        assert llm.client.requests == []
        assert llm.create_completion_with_images(CHAT, [b"jpeg"]) == "A red square."

    def test_a_server_without_a_sign_in_starts_and_the_request_says_how_to_sign_in(self, monkeypatch, usage):
        monkeypatch.setattr(ChatGPTLogin, "signed_in", lambda: False)

        def not_signed_in(force_refresh=False, refused=None):
            raise ChatGPTLogin.NotSignedIn("not signed in")
        monkeypatch.setattr(ChatGPTLogin, "headers", not_signed_in)
        llm = ChatGPTPlanLLM()
        llm.initialize()
        llm.client = Client()
        with pytest.raises(LLMUnavailable, match="chatgpt_login"):   # not possible yet, so a backlog keeps its item
            llm.create_completion(CHAT)
        assert llm.missing_api_key() is None and llm.client.requests == []


class TestWhatTheStreamCarriesBesideTheReply:
    def test_lines_that_are_no_event_cost_nothing_of_the_reply(self):
        lines = [": keep-alive", "data: {cut off", "data: 42", *reply("Locked.")]
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        assert llm.create_completion(CHAT) == "Locked." and len(llm.client.requests) == 1

    def test_the_parts_of_a_thinking_summary_are_paragraphs(self):
        lines = [event("response.reasoning_summary_part.added"),
                 event("response.reasoning_summary_text.delta", delta="The sensor says closed."),
                 event("response.reasoning_summary_part.added"),
                 event("response.reasoning_summary_text.delta", delta="The lock agrees."), *reply("Locked.")]
        llm = backend(OpenAIResponsesLLM, Response(lines=lines))
        llm.create_completion(CHAT)
        assert take_thinking() == "The sensor says closed.\n\nThe lock agrees."

    def test_a_cache_id_that_cannot_be_kept_still_holds_for_the_run(self, monkeypatch, tmp_path):
        """A cache folder that cannot be written costs the cache across restarts, never a request."""
        (tmp_path / "a_file").write_text("in the way")
        monkeypatch.setattr(wire_module, "INSTALL_ID_PATH", tmp_path / "a_file" / "openai_cache_id")
        llm = backend(OpenAIResponsesLLM, Response(lines=reply("Locked.")), Response(lines=reply("Locked.")))
        llm.create_completion(CHAT)
        llm.create_completion(CHAT)
        first, second = (request["body"]["prompt_cache_key"] for request in llm.client.requests)
        assert first == second


class TestKeyProbe:
    def test_a_probe_goes_out_though_the_key_is_refused_and_ends_the_outage_once_it_is_answered(self):
        refused = {"error": {"type": "insufficient_quota", "message": "You exceeded your quota"}}
        llm = backend(OpenAIResponsesLLM, Response(status=429, body=refused), Response(status=429, body=refused),
                      Response(lines=reply("OK")))
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.probe() is False and llm.unavailable()
        assert llm.probe() is True and llm.unavailable() is None
        assert len(llm.client.requests) == 3


@pytest.fixture
def at_now(monkeypatch):
    """The plan backend and the plan's limits read the wire's clock."""
    clock = SimpleNamespace(time=lambda: NOW, sleep=lambda _: None)
    monkeypatch.setattr(plan_module, "time", clock)
    monkeypatch.setattr(plan_usage_module, "time", clock)


@pytest.fixture
def usage_address(monkeypatch):
    """The plan's limits with a usage address to ask: what it answers is the test's to set."""
    answers = {}
    usage = PlanUsage(route=lambda: CHATGPT_PLAN, fetchers={CHATGPT_PLAN: lambda: answers.get("usage")})
    monkeypatch.setattr(plan_usage_module.PlanUsage, "shared", classmethod(lambda cls: usage))
    return answers


def limit_reached(**detail) -> dict:
    return {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached", **detail}}


class TestPlanLimitThatNamesNoMoment:
    def test_a_refusal_that_counts_its_reset_down_is_unavailable_for_that_long(self, login, usage, at_now):
        llm = backend(ChatGPTPlanLLM, Response(status=429, body=limit_reached(resets_in_seconds=1200)))
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert ChatGPTPlanLLM._outage.until == NOW + 1200

    def test_a_refusal_that_names_no_reset_holds_until_the_full_windows_own(self, login, usage, at_now):
        headers = {**TestPlan.LIMITS, "x-codex-primary-used-percent": "100"}
        llm = backend(ChatGPTPlanLLM, Response(status=429, headers=headers, body=limit_reached()))
        with pytest.raises(LLMUnavailable, match="5-hour"):
            llm.create_completion(CHAT)
        assert ChatGPTPlanLLM._outage.until == int(NOW + 3600)

    def test_a_refusal_with_no_reset_and_no_window_read_is_asked_again_within_the_hour(self, login, usage, at_now):
        llm = backend(ChatGPTPlanLLM, Response(status=429, body=limit_reached()))
        with pytest.raises(LLMUnavailable, match="usage limit has been reached"):
            llm.create_completion(CHAT)
        assert NOW < ChatGPTPlanLLM._outage.until <= NOW + 3600
        assert not llm.out_of_credits(), "a plan's limit lifts by itself: it is no account to top up"


class TestPlanProbe:
    FULL = {**TestPlan.LIMITS, "x-codex-primary-used-percent": "100"}

    def refused(self) -> ChatGPTPlanLLM:
        llm = backend(ChatGPTPlanLLM, Response(status=429, headers=self.FULL, body=limit_reached()))
        with pytest.raises(LLMUnavailable):
            llm.create_completion(CHAT)
        assert llm.unavailable()
        return llm

    @staticmethod
    def answer(percent: int, allowed: bool) -> dict:
        return {"plan_type": "plus", "rate_limit": {"allowed": allowed, "primary_window": {
            "used_percent": percent, "limit_window_seconds": 18000, "reset_at": NOW + 18000}}}

    def test_room_at_the_usage_address_ends_the_refusal_without_a_request_to_the_model(self, login, usage_address, at_now):
        llm = self.refused()
        usage_address["usage"] = self.answer(4, allowed=True)
        assert llm.probe() is True and llm.unavailable() is None
        assert len(llm.client.requests) == 1

    def test_a_window_still_full_keeps_the_refusal(self, login, usage_address, at_now):
        llm = self.refused()
        usage_address["usage"] = self.answer(100, allowed=False)
        assert llm.probe() is False and llm.unavailable()

    def test_a_usage_address_that_does_not_answer_keeps_the_refusal(self, login, usage_address, at_now):
        llm = self.refused()
        assert llm.probe() is False and llm.unavailable()


class TestPlanSignInTrouble:
    def test_a_sign_in_that_cannot_be_refreshed_is_unavailable_with_the_reason(self, monkeypatch, usage):
        def unreachable(force_refresh=False, refused=None):
            raise ChatGPTLogin.LoginError("OpenAI's sign-in could not be reached")
        monkeypatch.setattr(ChatGPTLogin, "signed_in", lambda: True)
        monkeypatch.setattr(ChatGPTLogin, "headers", unreachable)
        llm = backend(ChatGPTPlanLLM)
        with pytest.raises(LLMUnavailable, match="could not be reached"):
            llm.create_completion(CHAT)
        assert llm.client.requests == []
