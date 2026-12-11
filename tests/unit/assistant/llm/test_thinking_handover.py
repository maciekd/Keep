"""What a backend hands over of its thinking beside a blocking reply (`AbstractLLM.note_thinking`
/ `take_thinking`), which the autonomous check's record shows: from the real backends, where
`test_check_is_recorded` notes it by hand."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from assistant.llm.AbstractLLM import note_thinking, take_thinking
from tests.unit.assistant.llm.test_claude_llm import _make_llm
from tests.unit.assistant.llm.test_ds4_llm import _config, _llm_with_stream

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def nothing_thought_yet():
    take_thinking()
    yield
    take_thinking()


def claude_reply(*blocks) -> str:
    """A whole reply of Claude's made of `blocks` — (type, text) each — as `_complete_once` reads it."""
    llm = _make_llm()
    response = MagicMock(stop_reason='end_turn')
    response.usage.cache_creation_input_tokens = 0
    response.usage.cache_read_input_tokens = 0
    response.usage.input_tokens = 10
    response.content = [MagicMock(type=kind, thinking=text, text=text) for kind, text in blocks]
    llm.client.messages.create = Mock(return_value=response)
    return llm._complete_once({})


def local_reply(content: str, reasoning) -> str:
    llm, create = _llm_with_stream([])
    message = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=None)
    create.return_value = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=message)], usage=None)
    p1, p2 = _config({})
    with p1, p2:
        return llm.create_completion([{'role': 'user', 'content': 'hi'}])


class TestClaude:
    def test_the_summaries_of_a_whole_reply_are_handed_over_and_are_no_part_of_it(self):
        reply = claude_reply(("thinking", "The parcel is still at the depot. "), ("thinking", "No push is due."), ("text", "NO"))
        assert reply == "NO"
        assert take_thinking() == "The parcel is still at the depot.\n\nNo push is due."

    def test_a_reply_without_thinking_leaves_nothing_of_the_reply_before_it(self):
        claude_reply(("thinking", "The parcel is still at the depot."), ("text", "NO"))
        claude_reply(("text", "NO"))
        assert take_thinking() == ""

    def test_a_thinking_block_whose_summary_did_not_come_hands_nothing_over(self):
        claude_reply(("thinking", ""), ("text", "NO"))
        assert take_thinking() == ""


class TestALocalServer:
    def test_the_reasoning_of_a_completion_is_handed_over(self):
        assert local_reply("NO", "\nNothing changed since the last check.\n") == "NO"
        assert take_thinking() == "Nothing changed since the last check."

    def test_a_completion_without_reasoning_leaves_nothing_of_the_one_before(self):
        local_reply("NO", "Nothing changed since the last check.")
        local_reply("NO", None)
        assert take_thinking() == ""


class TestTheHandOver:
    def test_it_is_taken_once(self):
        note_thinking("All quiet.")
        assert (take_thinking(), take_thinking()) == ("All quiet.", "")

    def test_a_reply_on_another_thread_is_that_threads(self):
        """A user's turn that thinks while a check runs must not put its thinking in the check's record."""
        note_thinking("The check's own thought.")
        elsewhere = []

        def a_users_turn():
            elsewhere.append(take_thinking())
            note_thinking("What the user asked about.")
        thread = threading.Thread(target=a_users_turn)
        thread.start()
        thread.join()
        assert elsewhere == [""]
        assert take_thinking() == "The check's own thought."
