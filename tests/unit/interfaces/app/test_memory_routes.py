"""`GET /app/memory` and `GET /app/memory/<box>/<row>` on a real Quart app: the Memory tab's cards
and one row's text (`assistant.MemoryView`), their fields a contract with the apps, and the
owner's alone — a device that is another user's is told so and learns nothing."""
import asyncio
import json
import threading
from datetime import timedelta

import pytest
from quart import Quart

from assistant import MemoryFile
from assistant.MemoryView import ON_TRACK
from assistant.Procedures import Procedures
from interfaces.app import routes
from interfaces.app.AppTransport import AppTransport
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.assistant.memory_fakes import NOW, last_use
from tests.unit.interfaces.app.household import PHONE

OWNERS_PHONE, CHARLOTTES_PHONE = "marcus-phone-0001", "charlotte-phone-0002"


@pytest.fixture(autouse=True)
def reset_singleton():
    ChatHub.reset_instance()
    yield
    ChatHub.reset_instance()


@pytest.fixture
def transport(tmp_path):
    transport = AppTransport(Transcript(tmp_path, autosave=False))
    hub = ChatHub()
    hub.register(transport)
    transport.start(hub)
    yield transport
    hub.stop()


@pytest.fixture
def household(transport):
    """The owner's phone and Charlotte's, each linked as its event stream links it."""
    transport.listen(OWNERS_PHONE, "Marcus")
    transport.listen(CHARLOTTES_PHONE, "Charlotte")


class AskedView:
    """A view that answers with what it is told to, and says what it was asked and on which thread."""

    def __init__(self, cards=None, documents=None):
        self.cards = {"notice": None, "bank": {"rows": []}} if cards is None else cards
        self.documents = documents or {}
        self.asked = []
        self.threads = []

    def snapshot(self):
        self.asked.append("cards")
        self.threads.append(threading.get_ident())
        return self.cards

    def document(self, box, row):
        self.asked.append((box, row))
        self.threads.append(threading.get_ident())
        return self.documents.get((box, row))


def get(transport, memory, path):
    app = Quart(__name__)
    routes.register(app, transport, dict, memory)

    async def run():
        response = await app.test_client().get(path)
        return response.status_code, await response.get_json(), response.headers, threading.get_ident()
    return asyncio.run(run())


@pytest.mark.unit
class TestTheCards:
    def test_the_cards_are_asked_for_at_every_request_and_never_kept_by_the_phone(self, transport):
        view = AskedView()
        status, cards, headers, _ = get(transport, view, "/app/memory")
        assert (status, cards) == (200, view.cards)
        view.cards = {"notice": None, "bank": {"rows": [{"id": "people"}]}}
        assert get(transport, view, "/app/memory")[1] == view.cards, "the cards as they stand now, not as they stood"
        assert "no-store" in headers["Cache-Control"]

    def test_the_cards_are_worked_out_off_the_event_loop(self, transport):
        view = AskedView()
        loop_thread = get(transport, view, "/app/memory")[3]
        assert view.threads and view.threads[0] != loop_thread, "reading the memory's files never holds up a stream"

    def test_the_fields_of_the_cards_are_a_contract_with_the_apps(self, transport, memory):
        last_use(Procedures, loaded={"courier": timedelta(hours=5)})
        status, cards, _, _ = get(transport, memory, "/app/memory")
        assert status == 200
        assert set(cards) == {"notice", "growth", "bank", "procedures", "memos", "watch"}
        assert cards["notice"] is None
        growth = cards["growth"]
        assert set(growth) == {"total", "ceiling", "days", "layers"}
        assert growth["days"] == [NOW.date().isoformat()], "no night on record: the memory as it stands today"
        assert all(set(layer) == {"key", "name", "sizes"} and len(layer["sizes"]) == 1 for layer in growth["layers"])
        assert [layer["key"] for layer in growth["layers"]] == ["bank", "procedures", "memos", "watchlist"]
        assert growth["ceiling"] >= sum(layer["sizes"][0] for layer in growth["layers"]) > 0
        for box in ("bank", "procedures", "memos", "watch"):
            assert set(cards[box]) == {"size", "detail", "facts", "rows", "empty"}
            for fact in cards[box]["facts"]:
                assert set(fact) == {"key", "label", "value", "state", "details"}
                assert all(set(detail) == {"text", "state"} for detail in fact["details"])
        # A section is sized as it is shown: with the mask where the number was.
        people = len("## People" + f"- Mobile: {memory.redactor.mask(PHONE)}" + "- Charlotte plays the cello.")
        rules, notes = len("## Rules" + "Lights off at midnight."), len("Frances is allergic to cats.")
        assert cards["bank"]["size"] == "0.1 KB" and "1 new note" in cards["bank"]["detail"]
        assert [fact["key"] for fact in cards["bank"]["facts"]] == ["size", "sections", "curation", "notes"]
        assert cards["bank"]["rows"] == [
            {"id": "people", "name": "People", "size": str(people), "share": 1.0, "accent": 0, "kind": "section",
             "parts": []},
            {"id": "rules", "name": "Rules", "size": str(rules), "share": rules / people, "accent": 1, "kind": "section",
             "parts": []},
            {"id": "notes", "name": "New notes", "size": str(notes), "share": notes / people, "accent": -1, "kind": "notes",
             "parts": []}]
        assert [fact["key"] for fact in cards["procedures"]["facts"]] == ["size", "sections", "used", "unused"]
        assert cards["procedures"]["rows"] == [
            {"id": "courier", "name": "courier", "share": 1.0, "accent": 0, "kind": "section", "parts": [],
             "size": str(len("## courier" + "When: rebooking a delivery" + "call the courier")),
             "when": "rebooking a delivery", "used": "5h", "used_state": "today"}]
        assert "1 procedure" in cards["procedures"]["detail"] and "1 memo" in cards["memos"]["detail"]
        assert set(cards["memos"]["rows"][0]) == set(cards["procedures"]["rows"][0])
        assert [fact["key"] for fact in cards["watch"]["facts"]] == ["size", "next_check", "last_check", "watching"]
        (row,) = cards["watch"]["rows"]
        assert "3h" in row.pop("reason") and "3h" in cards["watch"]["detail"]
        assert row == {"id": "festival-tickets", "name": "festival-tickets", "state": "on_track", "status": ON_TRACK.label,
                       "next": "in 3h", "next_state": "", "progress": 0.5, "last": "3h ago", "every": "6h",
                       "due": "Mar 13 · in 3d", "due_state": "ahead"}

    def test_the_fields_of_a_sections_part_are_a_contract_with_the_apps(self, transport, memory):
        MemoryFile.write("# People\n## Charlotte\n- plays the cello\n\n# Rules\nLights off at midnight.\n", MemoryFile.MEMORY_FILE)
        people, rules = get(transport, memory, "/app/memory")[1]["bank"]["rows"]
        part = len("## Charlotte" + "- plays the cello")
        assert people["parts"] == [{"id": "people.charlotte", "name": "Charlotte", "size": str(part),
                                    "share": part / len("# People" + "## Charlotte" + "- plays the cello"),
                                    "accent": 0, "kind": "part", "parts": []}]
        assert rules["parts"] == []
        status, document, _, _ = get(transport, memory, "/app/memory/bank/people.charlotte")
        assert status == 200 and (document["title"], document["kind"], document["accent"]) == ("Charlotte", "part", 0)

    def test_the_heads_up_of_the_first_curation_is_a_contract_with_the_apps(self, transport, memory, monkeypatch):
        from assistant import FirstRun
        monkeypatch.setattr(FirstRun.Pipeline, "curation", FirstRun.CurationProgress.begin(10, 3, now=0.0))
        notice = get(transport, memory, "/app/memory")[1]["notice"]
        assert set(notice) == {"label", "text"}


@pytest.mark.unit
class TestOneRowsText:
    def test_the_fields_of_a_rows_text_are_a_contract_with_the_apps(self, transport, memory):
        status, document, headers, _ = get(transport, memory, "/app/memory/bank/people")
        mask = memory.redactor.mask(PHONE)
        assert status == 200 and "no-store" in headers["Cache-Control"]
        chars = len("## People" + f"- Mobile: {mask}" + "- Charlotte plays the cello.")
        detail = document.pop("detail")
        assert str(chars) in detail and "2 entries" in detail
        assert document == {
            "title": "People", "accent": 0, "kind": "section", "state": "", "facts": [],
            "blocks": [
                {"kind": "bullet", "accent": 0, "indent": 0,
                 "spans": [{"text": "Mobile:", "key": True}, {"text": " "}, {"text": mask, "secret": True}]},
                {"kind": "bullet", "accent": 0, "indent": 0, "spans": [{"text": "Charlotte plays the cello."}]}],
            "text": f"## People\n- Mobile: {mask}\n- Charlotte plays the cello.\n"}

    def test_the_fields_of_a_table_and_a_fence_are_a_contract_with_the_apps(self, transport, memory):
        blocks = get(transport, memory, "/app/memory/memos/wine-list")[1]["blocks"]
        table, fence = [block for block in blocks if block["kind"] in ("table", "code")]
        assert table == {"kind": "table", "accent": 0, "header": [[{"text": "Wine"}], [{"text": "Year"}]],
                         "rows": [[[{"text": "Barolo"}], [{"text": "2019"}]]]}
        assert fence == {"kind": "code", "accent": 0, "lines": [[{"text": "serve at 16 degrees"}]]}
        assert {"kind": "blank"} in blocks

    def test_the_fields_of_a_watch_items_text_are_a_contract_with_the_apps(self, transport, memory):
        status, document, _, _ = get(transport, memory, "/app/memory/watch/festival-tickets")
        assert status == 200
        assert (document["title"], document["detail"], document["state"]) == ("festival-tickets", ON_TRACK.label, "on_track")
        assert all(set(fact) == {"label", "value", "state", "progress"} for fact in document["facts"])
        assert [(fact["label"], fact["progress"]) for fact in document["facts"]] == [
            ("Status", None), ("Next check", 0.5), ("Last check", None), ("Cadence", None), ("Due", None),
            ("Updated", None), ("Created", None)]
        assert document["blocks"] == [
            {"kind": "numbered", "accent": 0, "indent": 0, "marker": "1.",
             "spans": [{"text": "ask "}, {"text": "Alice", "bold": True}]},
            {"kind": "bullet", "accent": 0, "indent": 0, "task": "open", "spans": [{"text": "pay"}]}]
        assert document["text"] == "1. ask **Alice**\n- [ ] pay\n"

    def test_the_notes_row_opens_by_its_own_id(self, transport, memory):
        status, document, _, _ = get(transport, memory, "/app/memory/bank/notes")
        assert (status, document["kind"], document["accent"]) == (200, "notes", -1)

    def test_a_rows_text_is_read_off_the_event_loop(self, transport):
        view = AskedView(documents={("bank", "people"): {"title": "People", "blocks": []}})
        status, document, _, loop_thread = get(transport, view, "/app/memory/bank/people")
        assert (status, document["title"]) == (200, "People")
        assert view.asked == [("bank", "people")] and view.threads[0] != loop_thread

    def test_a_row_that_is_no_longer_there_is_a_404(self, transport, memory):
        assert get(transport, memory, "/app/memory/procedures/courier")[0] == 200
        Procedures.delete("courier")
        status, answer, _, _ = get(transport, memory, "/app/memory/procedures/courier")
        assert status == 404 and "error" in answer

    @pytest.mark.parametrize("path", ["/app/memory/vault/people", "/app/memory/bank/holidays", "/app/memory/watch/parcel"])
    def test_an_unknown_card_or_row_is_a_404(self, transport, memory, path):
        assert get(transport, memory, path)[0] == 404


@pytest.mark.unit
class TestTheOwnersAlone:
    PATHS = ("/app/memory", "/app/memory/bank/people", "/app/memory/watch/festival-tickets")

    @pytest.mark.parametrize("path", PATHS)
    def test_a_device_of_another_user_is_refused_and_learns_nothing_of_the_memory(self, transport, household, memory, path):
        status, answer, headers, _ = get(transport, memory, f"{path}?device={CHARLOTTES_PHONE}")
        assert status == 403 and "no-store" in headers["Cache-Control"]
        assert set(answer) == {"error"}, "the one line the app shows, and nothing else"
        assert "Marcus" in answer["error"], "it says whose the memory is"
        served = json.dumps(answer, ensure_ascii=False)
        assert not any(word in served for word in ("People", "cello", "festival", "courier", "0605"))

    @pytest.mark.parametrize("path", ["/app/memory", "/app/memory/bank/people"])
    def test_the_memory_is_not_even_read_for_a_device_that_is_refused(self, transport, household, path):
        view = AskedView(documents={("bank", "people"): {"title": "People", "blocks": []}})
        assert get(transport, view, f"{path}?device={CHARLOTTES_PHONE}")[0] == 403
        assert view.asked == []

    @pytest.mark.parametrize("path", PATHS)
    def test_the_owners_device_is_served(self, transport, household, memory, path):
        assert get(transport, memory, f"{path}?device={OWNERS_PHONE}")[0] == 200

    @pytest.mark.parametrize("path", PATHS)
    def test_a_request_that_names_no_device_is_the_owners(self, transport, household, memory, path):
        """An app from before users names none, and is the owner's in everything."""
        assert get(transport, memory, path)[0] == 200

    def test_a_device_never_linked_to_anybody_is_the_owners(self, transport, household, memory):
        assert get(transport, memory, "/app/memory?device=ingeborgs-tablet-0003")[0] == 200

    def test_a_device_follows_the_user_it_was_last_linked_to(self, transport, household, memory):
        transport.listen(CHARLOTTES_PHONE, "Marcus")
        assert get(transport, memory, f"/app/memory?device={CHARLOTTES_PHONE}")[0] == 200
        transport.listen(OWNERS_PHONE, "Frances")
        assert get(transport, memory, f"/app/memory?device={OWNERS_PHONE}")[0] == 403
