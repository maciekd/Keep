"""`GET /app/memory` and `GET /app/memory/<box>/<row>` on a real Quart app: the Memory tab's cards
and one row's text (`assistant.MemoryView`), their fields a contract with the apps, and the
owner's alone — a device that is another user's is told so and learns nothing."""
import asyncio
import json
import threading
from datetime import timedelta

import pytest
from quart import Quart

from assistant import MemoryFile, WatchList
from assistant import MemoryView as view_module
from assistant.Memos import Memos
from assistant.MemoryView import ON_TRACK, MemoryView
from assistant.Procedures import Procedures
from common.vault.Redactor import Redactor
from common.vault.Vault import Vault
from interfaces.app import routes
from interfaces.app.AppTransport import AppTransport
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.assistant.memory_fakes import NOW, item

OWNERS_PHONE, CHARLOTTES_PHONE = "marcus-phone-0001", "charlotte-phone-0002"
PHONE = "+46701740605"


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


@pytest.fixture
def memory(tmp_path, monkeypatch):
    """A view over a memory folder of the test's own, with something in each part and a vaulted number."""
    monkeypatch.setattr(MemoryFile, "MEMORY_FILE", str(tmp_path / "memory" / "bank.md"))
    monkeypatch.setattr(view_module, "MEMORY_LOG_DIR", tmp_path / "log" / "memory")
    for cls, folder in ((Procedures, "procedures"), (Memos, "memos")):
        monkeypatch.setattr(cls, "DIR", tmp_path / "memory" / folder)
        monkeypatch.setattr(cls, "LOG_DIR", tmp_path / "log" / "memory" / folder)
        monkeypatch.setattr(cls, "USED_FILE", tmp_path / "cache" / f"{folder}_used.json")
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", tmp_path / "memory" / "watchlist")
    monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log" / "memory" / "watchlist")
    MemoryFile.write(f"## People\n- Mobile: {PHONE}\n- Charlotte plays the cello.\n\n## Rules\nLights off at midnight.\n",
                     MemoryFile.MEMORY_FILE)
    MemoryFile.append("Frances is allergic to cats.", MemoryFile.MEMORY_FILE)
    Procedures.save("courier", "rebooking a delivery", "call the courier")
    Memos.save("wine-list", "choosing wine", "| Wine | Year |\n|---|---|\n| Barolo | 2019 |\n\n```\nserve at 16 degrees\n```")
    WatchList.WATCHLIST_DIR.mkdir(parents=True)
    entry = item("festival-tickets", every="6h", checked=timedelta(hours=3), due_in=3, note="1. ask **Alice**\n- [ ] pay")
    (WatchList.WATCHLIST_DIR / "festival-tickets.md").write_text(entry.text())
    vault = Vault(tmp_path / "vault.bin", "test")
    vault.add("phone", "Marcus's mobile", PHONE, id="marcus-mobile")
    view = MemoryView(Redactor(vault))
    # The routes ask without a moment: the view's clock is the tests' own.
    monkeypatch.setattr(view_module, "datetime", type("Clock", (view_module.datetime,), {"now": classmethod(lambda cls: NOW)}))
    return view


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
        status, cards, _, _ = get(transport, memory, "/app/memory")
        assert status == 200
        assert set(cards) == {"notice", "bank", "procedures", "memos", "watch"}
        assert cards["notice"] is None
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
            {"id": "people", "name": "People", "size": str(people), "share": 1.0, "accent": 0, "kind": "section"},
            {"id": "rules", "name": "Rules", "size": str(rules), "share": rules / people, "accent": 1, "kind": "section"},
            {"id": "notes", "name": "New notes", "size": str(notes), "share": notes / people, "accent": -1, "kind": "notes"}]
        assert [fact["key"] for fact in cards["procedures"]["facts"]] == ["size", "sections", "used", "unused"]
        assert cards["procedures"]["rows"] == [
            {"id": "courier", "name": "courier", "share": 1.0, "accent": 0, "kind": "section",
             "size": str(len("## courier" + "When: rebooking a delivery" + "call the courier")),
             "when": "rebooking a delivery", "used": "never", "used_state": "never"}]
        assert "1 procedure" in cards["procedures"]["detail"] and "1 memo" in cards["memos"]["detail"]
        assert set(cards["memos"]["rows"][0]) == set(cards["procedures"]["rows"][0])
        assert [fact["key"] for fact in cards["watch"]["facts"]] == ["size", "next_check", "last_check", "watching"]
        (row,) = cards["watch"]["rows"]
        assert "3h" in row.pop("reason") and "3h" in cards["watch"]["detail"]
        assert row == {"id": "festival-tickets", "name": "festival-tickets", "state": "on_track", "status": ON_TRACK.label,
                       "next": "in 3h", "next_state": "", "progress": 0.5, "last": "3h ago", "every": "6h",
                       "due": "Mar 13 · in 3d", "due_state": "ahead"}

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
