from unittest.mock import MagicMock, Mock, patch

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


SIGNED = "https://storage.example/signed/abc?signature=s3cr3t"
STORED = "https://uploads.linear.app/org-1/asset-9/picture"


def storing(status: int = 200):
    return patch.object(module.requests, "put", return_value=Mock(status_code=status, ok=status < 400))


def stored(chunks, status: int = 200, content_type: str = "image/png; charset=binary"):
    response = MagicMock(status_code=status, ok=status < 400, headers={"Content-Type": content_type})
    response.__enter__.return_value = response
    response.iter_content.return_value = chunks
    return patch.object(module.requests, "get", return_value=response)


def test_an_upload_carries_the_headers_linear_named_and_never_the_key():
    with storing() as put:
        LinearClient(KEY).upload(SIGNED, b"the bytes", "image/png", {"x-goog-meta-owner": "org-1"})
    (url,), sent = put.call_args
    assert url == SIGNED and sent["data"] == b"the bytes"
    assert sent["headers"]["Content-Type"] == "image/png" and sent["headers"]["x-goog-meta-owner"] == "org-1"
    assert KEY not in str(sent)


def test_a_refused_upload_is_a_linear_error_that_does_not_quote_the_signed_address():
    with storing(403), pytest.raises(LinearError) as raised:
        LinearClient(KEY).upload(SIGNED, b"the bytes", "image/png", {})
    assert "403" in str(raised.value) and "s3cr3t" not in str(raised.value)


def test_a_stored_file_is_read_with_the_key_and_its_type_without_parameters():
    with stored([b"\x89PNG", b" and the rest"]) as get:
        data, content_type = LinearClient(KEY).asset(STORED, 1024)
    (url,), sent = get.call_args
    assert url == STORED and sent["headers"]["Authorization"] == KEY
    assert data == b"\x89PNG and the rest" and content_type == "image/png"


@pytest.mark.parametrize("address", [
    "https://example.com/a.png",
    "http://uploads.linear.app/org/a.png",
    "https://uploads.linear.app.evil.example/org/a.png",
    "https://uploads.linear.app@evil.example/org/a.png",
    "https://uploads.linear.app:8443/org/a.png",
    "https://uploads.linear.app:notaport/org/a.png",
    "file#7",
    "",
])
def test_the_key_goes_to_no_address_but_linears_storage(address):
    with stored([b"x"]) as get, pytest.raises(LinearError):
        LinearClient(KEY).asset(address, 1024)
    get.assert_not_called()


def test_a_stored_file_over_the_limit_is_given_up():
    with stored([b"x" * 600, b"x" * 600, b"x" * 600]), pytest.raises(LinearError):
        LinearClient(KEY).asset(STORED, 1024)


def test_a_file_linear_does_not_hand_over_is_a_linear_error():
    with stored([], status=404), pytest.raises(LinearError, match="404"):
        LinearClient(KEY).asset(STORED, 1024)


@pytest.mark.parametrize("failure", [requests.Timeout(), requests.ConnectionError()])
def test_an_outage_of_the_storage_is_a_linear_error_not_a_crash(failure):
    with patch.object(module.requests, "get", side_effect=failure), pytest.raises(LinearError):
        LinearClient(KEY).asset(STORED, 1024)
    with patch.object(module.requests, "put", side_effect=failure), pytest.raises(LinearError):
        LinearClient(KEY).upload(SIGNED, b"x", "image/png", {})


def test_a_request_the_keys_permissions_do_not_allow_is_told_apart_from_a_refused_key():
    """A read-only key filing an issue: the key is fine, so the answer must not send the user to config.yaml."""
    payload = refusal("FORBIDDEN", "forbidden", "You don't have permission to create issues in this team.")
    with answering(200, payload), pytest.raises(LinearError) as raised:
        LinearClient(KEY).run("mutation CreateIssue { issueCreate { success } }")
    assert "permission to create issues" in str(raised.value) and "linear.api_key" not in str(raised.value)


def test_an_answer_with_neither_data_nor_errors_is_a_linear_error():
    with answering(502, {"message": "Bad gateway"}), pytest.raises(LinearError, match="502"):
        LinearClient(KEY).run("query Viewer { viewer { id } }")


def test_without_a_key_no_stored_file_is_asked_for():
    with stored([b"x"]) as get, pytest.raises(LinearError, match="linear.api_key"):
        LinearClient("").asset(STORED, 1024)
    get.assert_not_called()
