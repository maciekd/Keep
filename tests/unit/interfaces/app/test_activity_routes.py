"""`GET /app/activity`, `GET /app/activity/<row>` and a check's files on a real Quart app: the
app's Recent activity (`assistant.ActivityView`), its fields a contract with the apps, and the
owner's alone — a device that is another user's is told so and learns nothing."""
import asyncio
import threading

import pytest
from quart import Quart

from assistant import ActivityView as view_module
from assistant.ActivityView import ActivityView
from assistant.agents import CheckRecord as records
from interfaces.app import routes
from interfaces.app.AppTransport import AppTransport
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.assistant.activity_fakes import KINDS, check, message, own_timeline, row

pytestmark = pytest.mark.unit

OWNERS_PHONE, CHARLOTTES_PHONE = "marcus-phone-0001", "charlotte-phone-0002"
ROW_FIELDS = {"id", "kind", "source", "title", "text", "at", "from", "count", "state"}


@pytest.fixture(autouse=True)
def reset_singleton():
    ChatHub.reset_instance()
    yield
    ChatHub.reset_instance()


@pytest.fixture
def transport(tmp_path):
    transport = AppTransport(Transcript(tmp_path / "chat", autosave=False))
    hub = ChatHub()
    hub.register(transport)
    transport.start(hub)
    yield transport
    hub.stop()


@pytest.fixture
def household(transport):
    transport.listen(OWNERS_PHONE, "Marcus")
    transport.listen(CHARLOTTES_PHONE, "Charlotte")


@pytest.fixture
def view(tmp_path, monkeypatch):
    """A view over a timeline of the test's own: a message, the home's events, a check that worked."""
    own_timeline(tmp_path, monkeypatch)
    monkeypatch.setattr(view_module, "mask_for_display", lambda text: text)
    message(30, "Alice", "Marcus", "Are you home?")
    row(20, "Indigo", "Charlotte got home.")
    return ActivityView(kinds=lambda: KINDS)


@pytest.fixture
def worked(view):
    return check(10, records.WATCH, ["festival-tickets"], [
        ("The tickets are on sale. Telling Marcus.", [("open_url", "Reading tickets.example", None, "On sale from 10:00."),
                                                      ("post_message", "Writing to owner", "Tickets are on sale.", None)])])


class AskedView:
    """A view that says what it was asked and on which thread."""

    def __init__(self):
        self.asked = []
        self.threads = []

    def snapshot(self):
        self.asked.append("snapshot")
        self.threads.append(threading.get_ident())
        return {"rows": [], "more": False}

    def page(self, before, limit, kind):
        self.asked.append((before, limit, kind))
        return {"rows": [], "next": None}

    def detail(self, row_id, route):
        self.asked.append(row_id)
        return None


def get(transport, view, path):
    app = Quart(__name__)
    routes.register(app, transport, dict, activity=view)

    async def run():
        response = await app.test_client().get(path)
        body = await response.get_json() if response.content_type.startswith("application/json") else await response.get_data()
        return response.status_code, body, response.headers, threading.get_ident()
    return asyncio.run(run())


class TestTheRows:
    def test_the_fields_of_the_rows_under_the_cube_are_a_contract_with_the_apps(self, transport, view, worked):
        status, found, headers, _ = get(transport, view, "/app/activity")
        assert status == 200 and "no-store" in headers["Cache-Control"]
        assert set(found) == {"rows", "more"} and found["more"] is False
        assert all(set(one) == ROW_FIELDS for one in found["rows"])
        assert [(one["kind"], one["id"][:2]) for one in found["rows"]] == [("check", "c."), ("home", "s."), ("message", "s.")]

    def test_the_fields_of_the_timeline_are_a_contract_with_the_apps(self, transport, view, worked):
        status, found, _, _ = get(transport, view, "/app/activity?all=true&limit=2")
        assert status == 200 and set(found) == {"rows", "next"}
        assert len(found["rows"]) == 2 and all(set(one) == ROW_FIELDS for one in found["rows"])
        older = get(transport, view, f"/app/activity?all=true&before={found['next']}")[1]
        assert [one["kind"] for one in older["rows"]] == ["message"] and older["next"] is None

    def test_the_timeline_is_asked_for_by_kind(self, transport, view, worked):
        found = get(transport, view, "/app/activity?all=true&kind=home")[1]
        assert [one["title"] for one in found["rows"]] == ["Charlotte got home."]

    def test_the_rows_are_read_off_the_event_loop(self, transport):
        asked = AskedView()
        loop_thread = get(transport, asked, "/app/activity")[3]
        assert asked.threads and asked.threads[0] != loop_thread

    @pytest.mark.parametrize("query", ["before=yesterday", "limit=many"])
    def test_a_cursor_that_is_no_number_is_refused_and_reads_nothing(self, transport, query):
        asked = AskedView()
        assert get(transport, asked, f"/app/activity?all=true&{query}")[0] == 400
        assert asked.asked == []


class TestARowOpened:
    def test_the_fields_of_an_opened_check_are_a_contract_with_the_apps(self, transport, view, worked):
        status, opened, headers, _ = get(transport, view, f"/app/activity/c.{worked.id}")
        assert status == 200 and "no-store" in headers["Cache-Control"]
        assert set(opened) == {"id", "title", "state", "items"}
        by_kind = {}
        for item in opened["items"]:
            assert {"id", "kind", "order", "at"} <= set(item)
            by_kind.setdefault(item["kind"], []).append(item)
        assert set(by_kind) == {"notice", "thinking", "command"}
        assert {"title", "html"} <= set(by_kind["notice"][0])
        assert {"text", "done", "open", "seconds"} <= set(by_kind["thinking"][0])
        assert {"text", "state", "detail", "result", "images"} <= set(by_kind["command"][0])

    def test_a_commands_result_is_fetched_from_where_its_item_says(self, transport, view, worked):
        opened = get(transport, view, f"/app/activity/c.{worked.id}")[1]
        (read, _) = [item for item in opened["items"] if item["kind"] == "command"]
        status, text, headers, _ = get(transport, view, read["result"])
        assert (status, text) == (200, b"On sale from 10:00.") and headers["Content-Type"].startswith("text/plain")

    def test_a_row_of_messages_opens_as_notices(self, transport, view):
        (found,) = get(transport, view, "/app/activity?all=true&kind=message")[1]["rows"]
        opened = get(transport, view, f"/app/activity/{found['id']}")[1]
        assert [(item["kind"], item["html"]) for item in opened["items"]] == [("notice", "Are you home?")]

    def test_a_row_that_is_gone_is_a_404(self, transport, view):
        assert get(transport, view, "/app/activity/c.nosuchcheck")[0] == 404

    @pytest.mark.parametrize("path", ["nosuchcheck/1.txt", "abc/passwd", "abc/1.sh"])
    def test_a_file_no_check_has_is_a_404(self, transport, view, worked, path):
        assert get(transport, view, f"/app/activity/file/{path}")[0] == 404


class TestTheOwnersAlone:
    @pytest.mark.parametrize("path", ["/app/activity", "/app/activity?all=true", "/app/activity/c.abc"])
    def test_another_users_device_is_refused_and_nothing_is_read(self, transport, household, path):
        asked = AskedView()
        join = "&" if "?" in path else "?"
        status, _, headers, _ = get(transport, asked, f"{path}{join}device={CHARLOTTES_PHONE}")
        assert status == 403 and "no-store" in headers["Cache-Control"]
        assert asked.asked == []

    def test_the_owners_device_and_one_that_names_none_are_served(self, transport, household, view):
        assert get(transport, view, f"/app/activity?device={OWNERS_PHONE}")[0] == 200
        assert get(transport, view, "/app/activity")[0] == 200
