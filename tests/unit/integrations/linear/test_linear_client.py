from unittest.mock import Mock, patch

import pytest
import requests

from integrations.linear import LinearClient as module
from integrations.linear.LinearClient import LinearClient, LinearError

KEY = "lin_api_fictional0000"


def answering(status: int, payload):
    json = Mock(return_value=payload) if payload is not None else Mock(side_effect=ValueError("no json"))
    return patch.object(module.requests, "post", return_value=Mock(status_code=status, json=json))


def refusal(code: str, message: str = "Something went wrong", presentable: str = "") -> dict:
    extensions = {"code": code, **({"userPresentableMessage": presentable} if presentable else {})}
    return {"errors": [{"message": message, "extensions": extensions}]}


def test_the_key_travels_bare_in_the_authorization_header_as_linear_expects_of_a_personal_key():
    with answering(200, {"data": {"viewer": {"id": "u"}}}) as post:
        data = LinearClient(f" {KEY} ").run("query Viewer { viewer { id } }", {"first": 5})
    (url,), sent = post.call_args
    assert data == {"viewer": {"id": "u"}}
    assert sent["headers"]["Authorization"] == KEY and KEY not in url
    assert sent["json"] == {"query": "query Viewer { viewer { id } }", "variables": {"first": 5}}


def test_without_a_key_nothing_is_sent():
    with answering(200, {"data": {}}) as post, pytest.raises(LinearError, match="linear.api_key"):
        LinearClient("").run("query Viewer { viewer { id } }")
    post.assert_not_called()


@pytest.mark.parametrize("status, payload", [
    (401, refusal("AUTHENTICATION_ERROR", "Authentication required, not authenticated")),
    (401, {"data": None}),
])
def test_a_refused_key_names_the_config_key_and_never_the_key(status, payload):
    with answering(status, payload), pytest.raises(LinearError) as raised:
        LinearClient(KEY).run("query Viewer { viewer { id } }")
    assert "linear.api_key" in str(raised.value) and KEY not in str(raised.value)


def test_a_spent_rate_limit_is_told_apart_from_a_refused_request():
    with answering(400, refusal("RATELIMITED", "Rate limit exceeded")), pytest.raises(LinearError, match="rate limit"):
        LinearClient(KEY).run("query Viewer { viewer { id } }")


def test_linears_sentence_for_a_person_is_what_the_llm_reads():
    payload = refusal("INVALID_INPUT", "Entity not found: Issue", "Could not find referenced Issue.")
    with answering(200, payload), pytest.raises(LinearError, match="Could not find referenced Issue"):
        LinearClient(KEY).run("query Issue { issue(id: \"ENG-1\") { id } }")


def test_an_error_without_a_presentable_sentence_falls_back_to_its_message():
    with answering(400, refusal("GRAPHQL_VALIDATION_FAILED", 'Cannot query field "nope" on type "User".')), \
            pytest.raises(LinearError, match="Cannot query field"):
        LinearClient(KEY).run("query Viewer { viewer { nope } }")


def test_an_answer_that_is_not_json_reports_its_status():
    with answering(502, None), pytest.raises(LinearError, match="502"):
        LinearClient(KEY).run("query Viewer { viewer { id } }")


@pytest.mark.parametrize("failure", [requests.Timeout(), requests.ConnectionError()])
def test_an_outage_is_a_linear_error_not_a_crash(failure):
    with patch.object(module.requests, "post", side_effect=failure), pytest.raises(LinearError):
        LinearClient(KEY).run("query Viewer { viewer { id } }")
