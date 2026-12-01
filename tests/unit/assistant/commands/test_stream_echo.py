"""A spoken request's commands as lines on its text stream (`/stream_text`), which the Keep
app's voice mode draws."""
from unittest.mock import Mock, patch

import pytest

from assistant.commands.CommandEcho import StreamEcho
from assistant.commands.CommandProcessor import CommandProcessor
from assistant.commands.Commands import Commands
from interfaces.app.AppTransport import KIND_COMMAND, STATE_DONE, STATE_FAILED, STATE_RUNNING
from interfaces.app.Transcript import Transcript


def _voice_dialog(request_id="req-1"):
    dm = Mock()
    dm.is_killed = False
    dm.request_id = request_id
    dm.web_request_handler.wait_so_that_response_timing_is_natural.return_value = True
    dm.web_request_handler.ctx = Mock(source="VoiceToVoice", guest=False)
    return dm


def _lines(dm):
    return [call.args for call in dm.web_request_handler.publish_text_event.call_args_list]


@pytest.fixture
def processor(monkeypatch):
    monkeypatch.setattr("assistant.commands.CommandProcessor.LOCAL_DEVELOPMENT_MODE", False)
    p = CommandProcessor(test_suite_mode=False)
    yield p
    p.kill()


def _run(processor, dm, result=None):
    processor.commands.run = lambda command, params: result
    processor.invoke_command("turn_on", ["kitchen"], dm)
    processor.command_queue.join()


def test_the_line_is_a_contract_with_the_apps_chat_item(tmp_path):
    """The app decodes `item` as the ChatItem of its chat, so the fields and the states are
    the ones the app chat gives a running command."""
    transcript = Transcript(tmp_path)
    chat_item = transcript.item(transcript.upsert("c1", KIND_COMMAND, text="Reading the log",
                                                  state=STATE_RUNNING, detail=""))
    sent = []
    echo = StreamEcho("Reading the log", sent.append)
    echo.complete("done after 4s, received 345 chars")

    running, done = sent
    assert running["type"] == done["type"] == "command"
    assert set(running["item"]) == set(chat_item)
    assert {name: type(value) for name, value in running["item"].items()} == \
           {name: type(value) for name, value in chat_item.items()}
    assert running["item"]["kind"] == KIND_COMMAND
    assert (running["item"]["state"], done["item"]["state"]) == (STATE_RUNNING, STATE_DONE)
    assert done["item"]["detail"] == "done after 4s, received 345 chars"


def test_a_spoken_request_gets_a_running_and_an_ended_line_under_one_id(processor):
    dm = _voice_dialog()

    _run(processor, dm)

    (first_id, running), (second_id, ended) = _lines(dm)
    assert first_id == second_id == "req-1"
    assert running["item"]["text"] == ended["item"]["text"] == "Turning on kitchen"
    assert running["item"]["id"] == ended["item"]["id"]
    assert (running["item"]["state"], ended["item"]["state"]) == (STATE_RUNNING, STATE_DONE)


def test_a_command_that_hands_back_an_error_ends_as_failed(processor):
    dm = _voice_dialog()

    _run(processor, dm, result="the bridge did not answer")

    assert _lines(dm)[-1][1]["item"]["state"] == STATE_FAILED


def test_the_chat_is_not_told_about_a_spoken_requests_command(processor):
    dm = _voice_dialog()
    chat = Mock()

    with patch("assistant.Notifier._notifier", chat):
        _run(processor, dm)

    chat.send_command_notification.assert_not_called()
    chat.complete_command_notification.assert_not_called()


def test_a_request_without_a_text_stream_gets_no_line(processor):
    dm = _voice_dialog(request_id=None)

    _run(processor, dm)

    assert _lines(dm) == []


def test_a_request_killed_while_its_command_ran_gets_no_ending(processor):
    dm = _voice_dialog()

    def killed_meanwhile(command, params):
        dm.is_killed = True

    processor.commands.run = killed_meanwhile
    processor.invoke_command("turn_on", ["kitchen"], dm)
    processor.command_queue.join()

    assert [line["item"]["state"] for _, line in _lines(dm)] == [STATE_RUNNING]


def test_a_command_whose_line_cannot_be_worded_runs_without_one(processor):
    dm = _voice_dialog()
    ran = []
    processor.commands.run = lambda command, params: ran.append(command)

    with patch.object(processor.commands, "echo_text", side_effect=KeyError("no such lamp")):
        processor.invoke_command("turn_on", ["kitchen"], dm)
        processor.command_queue.join()

    assert ran == ["turn_on"] and _lines(dm) == []


def test_a_background_command_that_ends_after_the_kill_writes_nothing_to_the_closed_stream(processor):
    """A lookup runs on a lane thread and outlives the request that asked for it."""
    dm = _voice_dialog()
    echo = processor._echo_command("turn_on", ["kitchen"], "kitchen", dm)
    dm.is_killed = True

    Commands._complete_echo(echo, "done after 2s, received 1.2k chars", "the page")

    assert [line["item"]["state"] for _, line in _lines(dm)] == [STATE_RUNNING]


def test_a_background_command_ends_its_line_with_what_it_received():
    sent = []
    echo = StreamEcho("Reading example.com", sent.append)
    chat = Mock()

    with patch("assistant.commands.Commands.notifier", return_value=chat):
        Commands._complete_echo(echo, "done after 2s, received 1.2k chars", "the page")

    assert sent[-1]["item"] == {**sent[0]["item"], "state": STATE_DONE,
                                "detail": "done after 2s, received 1.2k chars"}
    chat.complete_command_notification.assert_not_called()
