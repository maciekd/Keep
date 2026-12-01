"""The scripted server behind the landing page's recording (docs/chatgif/serve.py): the real app
is pointed at it, so what it sends has to be what a real reply sends, in a real reply's order —
and nothing of it may reach a phone as a notification."""
import asyncio
import importlib.util
import io

import pytest
from PIL import Image

from common.Paths import REPO_DIR
from interfaces.app.Transcript import Transcript

CHATGIF = REPO_DIR / "docs" / "chatgif"

SCENARIO = """
transition: 4
messages:
  - from: user
    text: Is the car charged?
    image: car.jpg
  - from: assistant
    thinking: 0.5
    thought: The car's state is in the cars toolkit. Read the charge and the schedule.
    commands:
      - Checking the car
      - text: Reading the charging history
        result: Mon 18.2 kWh
    image: car.jpg
    text: "**78 %** & rising — *before you leave*, by `06:40`."
  - from: user
    text: Thanks!
  - from: assistant
    text: Any time.
  - transition
  - from: user
    text: Is the front door locked?
  - from: assistant
    text: Locked since 22:10.
  - transition: 1
"""


@pytest.fixture(scope="module")
def serve():
    spec = importlib.util.spec_from_file_location("chatgif_serve", CHATGIF / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scenario(serve, tmp_path):
    picture = io.BytesIO()
    Image.new("RGB", (40, 30), "navy").save(picture, "JPEG")
    (tmp_path / "car.jpg").write_bytes(picture.getvalue())
    (tmp_path / "scenario.yaml").write_text(SCENARIO, encoding="utf-8")
    return serve.Scenario(tmp_path / "scenario.yaml")


@pytest.fixture
def waits():
    return []


@pytest.fixture
def transport(serve, scenario, tmp_path, waits):
    return serve.ScriptedTransport(Transcript(tmp_path / "chat", autosave=False), scenario, sleep=waits.append)


@pytest.fixture
def said(transport):
    """Every finished reply, also of a conversation the chat no longer shows."""
    finished = []
    upsert = transport.transcript.upsert

    def watch(item_id, kind, **fields):
        if kind == "assistant" and fields.get("final"):
            finished.append(fields["html"])
        return upsert(item_id, kind, **fields)

    transport.transcript.upsert = watch
    return finished


def say(transport, text, item_id=""):
    """A message as an app sends it, answered on the spot instead of by the transport's thread."""
    assert transport.submit(item_id, text)
    transport.answer(text)


def kinds(transport):
    return [item["kind"] for item in transport.transcript.items()]


def reply(transport):
    return [item for item in transport.transcript.items() if item["kind"] == "assistant"][-1]


def test_a_turn_arrives_in_the_order_of_a_real_reply(transport):
    say(transport, "Is the car charged?")

    assert kinds(transport) == ["user", "thinking", "command", "command", "media", "assistant"]
    items = transport.transcript.items()
    assert items[1]["done"] and items[1]["text"].endswith("the schedule.")
    assert [item["state"] for item in items[2:4]] == ["done", "done"]
    assert items[5]["final"]


def test_the_scenario_s_markup_reaches_the_app_in_the_chat_s_dialect(transport):
    say(transport, "Is the car charged?")

    assert reply(transport)["html"] == "<b>78 %</b> &amp; rising — <i>before you leave</i>, by <code>06:40</code>."


def test_a_reply_streams_in_growing_and_never_with_a_tag_left_open(serve, transport, waits):
    shown = []

    def watch(seconds):
        drafts = [item["html"] for item in transport.transcript.items() if item["kind"] == "assistant"]
        if drafts and drafts[-1] not in shown:
            shown.append(drafts[-1])

    transport._sleep = watch
    transport.scenario.pace["stream_cps"] = 100.0
    say(transport, "Is the car charged?")

    final = reply(transport)["html"]
    assert len(shown) > 2
    assert all(later.startswith(earlier) for earlier, later in zip(shown, shown[1:]))
    assert final.startswith(shown[-1])
    for html in shown:
        assert all(html.count(f"<{tag}>") == html.count(f"</{tag}>") for tag in ("b", "i", "code"))


def test_only_a_command_with_a_result_has_one_to_open(transport):
    say(transport, "Is the car charged?")

    plain, with_result = [item for item in transport.transcript.items() if item["kind"] == "command"]
    assert plain["result"] == ""
    data, _ = transport.transcript.media(with_result["result"].rsplit("/", 1)[-1])
    assert data.decode() == "Mon 18.2 kWh"


def test_no_working_line_is_left_when_the_reply_is_over(transport):
    say(transport, "Is the car charged?")

    backlog, _ = transport.transcript.subscribe(0, "", lambda: None)
    assert not any("working" in line for line in backlog)


def test_the_next_message_gets_the_next_turn_whatever_it_says(transport, said):
    say(transport, "Is the car charged?")
    say(transport, "cheers")

    assert said[-1] == "Any time."


def test_a_transition_holds_the_conversation_and_then_empties_the_chat(transport, waits):
    say(transport, "Is the car charged?")
    assert transport.transcript.items()

    say(transport, "Thanks!")

    assert transport.transcript.items() == []
    assert waits[-1] == 4

    say(transport, "Is the front door locked?")
    assert waits[-1] == 1       # the hold this transition names itself


def test_after_the_last_turn_the_script_starts_over(transport):
    for text in ("Is the car charged?", "Thanks!", "Is the front door locked?", "Is the car charged?"):
        say(transport, text)

    assert kinds(transport)[-2:] == ["media", "assistant"]


def test_restart_empties_the_chat_and_goes_to_the_conversation_it_names(transport, said):
    say(transport, "Is the car charged?")
    say(transport, "//restart 2")
    assert transport.transcript.items() == []

    say(transport, "anything")

    assert said[-1] == "Locked since 22:10."


def test_a_message_sent_twice_is_one_turn(transport):
    say(transport, "Is the car charged?", item_id="m1")

    assert transport.submit("m1", "Is the car charged?")
    assert transport._asked.qsize() == 1


def test_a_phone_that_registers_is_never_sent_a_notification(transport):
    transport.register_device("d1", "aa" * 32, "production", "a2V5", "Marcus's phone")

    assert transport.devices.all() == []
    assert not transport.alerts()


def test_the_stop_button_ends_the_waits_of_the_reply_in_flight(serve, scenario, tmp_path):
    transport = serve.ScriptedTransport(Transcript(tmp_path / "chat", autosave=False), scenario)
    transport.submit("", "Is the car charged?")
    transport.interrupt()
    transport._stopped.clear = lambda: None     # the stop arrives the moment the reply starts

    transport.answer("Is the car charged?")     # with a wait left in it this would take the scenario's seconds

    assert reply(transport)["final"]


def test_health_is_what_the_app_s_settings_take_for_a_server(serve, transport):
    """A contract with the app: its settings panel shows "connected" for `status: ok`."""
    async def ask():
        response = await serve.build_app(transport).test_client().get("/health")
        return response.status_code, await response.get_json()

    status, body = asyncio.run(ask())
    assert status == 200 and body["status"] == "ok"


def test_the_checked_in_scenarios_play(serve):
    for path in (CHATGIF / "scenarios").glob("*.yaml"):
        scenario = serve.Scenario(path)
        pictures = [turn.picture for turn in scenario.turns if turn.picture]
        pictures += [scenario.folder / reply["image"] for turn in scenario.turns for reply in turn.replies
                     if reply.get("image")]
        assert all(picture.is_file() for picture in pictures), path
