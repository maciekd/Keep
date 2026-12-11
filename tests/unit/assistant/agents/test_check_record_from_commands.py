"""A check's record fed by a real command processor and its `Commands` — the echo's own
wording, a `post_message`'s text, and a result that comes back from a lane thread — where
`test_check_is_recorded` hands the record its commands by hand."""
import pytest

from assistant.agents import CheckRecord as records
from assistant.commands.CommandProcessor import CommandProcessor
from tests.unit.assistant.activity_fakes import own_timeline
from tests.unit.waiting import FAILURE_BOUND

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def timeline(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)


@pytest.fixture
def processor(monkeypatch):
    monkeypatch.setattr("assistant.commands.CommandProcessor.LOCAL_DEVELOPMENT_MODE", False)
    processor = CommandProcessor(test_suite_mode=False)
    processor.echo_record = records.CheckRecord.begin(records.PERIODIC)
    yield processor
    processor.kill()


def ran(processor, name: str, params: list[str], result=None) -> dict:
    """The record's entry of a command the check ran inline, which handed `result` back."""
    processor.commands.run = lambda command, arguments: result
    processor.invoke_command(name, params, None)
    processor.command_queue.join()
    return records.find(processor.echo_record.id)["rounds"][-1]["commands"][-1]


def test_a_command_is_recorded_under_the_words_a_chat_would_show_for_it(processor):
    command = ran(processor, "turn_on", ["kitchen"])
    assert command["name"] == "turn_on" and "kitchen" in command["text"] and "turn_on(" not in command["text"]
    assert (command["state"], command["said"], command["result"]) == (records.STATE_DONE, "", "")


def test_what_a_post_message_says_is_recorded_whole_and_the_check_ends_as_one_that_wrote(processor):
    command = ran(processor, "post_message", ["owner", "The parcel came", "it is by the door"])
    assert command["said"] == "The parcel came, it is by the door"
    processor.echo_record.finish()
    assert records.find(processor.echo_record.id)["outcome"] == records.MESSAGED


def test_a_post_message_that_was_refused_leaves_a_check_that_wrote_to_nobody(processor):
    command = ran(processor, "post_message", ["the-shed", "Anyone there?"], result="No destination 'the-shed'.")
    assert command["state"] == records.STATE_FAILED
    assert records.file(processor.echo_record.id, command["result"])[0] == b"No destination 'the-shed'."
    processor.echo_record.finish()
    assert records.find(processor.echo_record.id)["outcome"] == records.WORKED


def test_a_result_that_comes_back_from_a_lane_thread_is_the_commands_file(processor):
    commands = processor.commands
    commands.run = lambda command, arguments: commands.background_command(lambda query: f"2 mails about {query}", "the parcel")
    processor.invoke_command("search_email", ["the parcel"], None)
    processor.command_queue.join()
    assert commands.wait_for_background(FAILURE_BOUND)
    (command,) = records.find(processor.echo_record.id)["rounds"][-1]["commands"]
    assert command["state"] == records.STATE_DONE
    assert records.file(processor.echo_record.id, command["result"])[0] == b"2 mails about the parcel"


def test_a_lane_command_that_raises_is_recorded_as_failed_with_what_the_model_was_told(processor):
    commands = processor.commands

    def unreachable(query):
        raise ConnectionError("the mail server is away")
    commands.run = lambda command, arguments: commands.background_command(unreachable, "the parcel")
    processor.invoke_command("search_email", ["the parcel"], None)
    processor.command_queue.join()
    assert commands.wait_for_background(FAILURE_BOUND)
    (command,) = records.find(processor.echo_record.id)["rounds"][-1]["commands"]
    assert command["state"] == records.STATE_FAILED
    assert b"the mail server is away" in records.file(processor.echo_record.id, command["result"])[0]
