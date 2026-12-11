"""The activity timeline at its edges (`assistant/ActivityView`): the rows as the feeds really
word them, the kinds read off the integrations, a page boundary inside one second, and the ids a
row is opened by."""
from types import SimpleNamespace

import pytest

from assistant import ActivityView as view_module
from assistant.ActivityView import EVENT, HOME, MESSAGE, SYSTEM, ActivityView, feed_kinds, row_event
from assistant.agents import CheckRecord as records
from assistant.integration.IntegrationMonitor import IntegrationMonitor
from assistant.tools.ImageAnalyzer import ImageAnalyzer
from common.FloxyDatabase import FloxyDatabase
from integrations.imessage.IMessageIntegration import IMessageIntegration
from integrations.whatsapp import WhatsAppMessages
from tests.unit.assistant.activity_fakes import KINDS, NOW, check, message, own_timeline, row

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def timeline(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)


@pytest.fixture
def view():
    return ActivityView(kinds=lambda: KINDS)


def event_of(content: str, source: str = "iMessage"):
    return row_event({"id": 1, "source": source, "content": content, "timestamp": NOW}, KINDS)


def every_page(view, limit: int, kind: str = "") -> list[dict]:
    rows, before = [], None
    for _ in range(50):
        page = view.page(before=before, limit=limit, kind=kind)
        rows += page["rows"]
        before = page["next"]
        if before is None:
            return rows
    raise AssertionError("the pages never end")


class TestTheRowsTheFeedsWrite:
    """The tests of the view word a message row by hand; these take the feeds' own wording."""

    def test_an_imessage_the_owner_sent_is_one_exchange_with_the_answer_to_it(self):
        sent = IMessageIntegration._format_sent_content(SimpleNamespace(chat_name=None, recipients=["Alice"]), "on my way")
        answer = event_of("iMessage received:\nFrom Alice to Marcus: see you there")
        mine = event_of(sent)
        assert (mine.kind, mine.title, mine.text) == (MESSAGE, "Marcus → Alice", "on my way")
        assert mine.key == answer.key
        assert mine.between == answer.between == "Marcus ←→ Alice"

    def test_an_imessage_sent_to_nobody_named_is_still_a_message(self):
        sent = IMessageIntegration._format_sent_content(SimpleNamespace(chat_name=None, recipients=[]), "milk: two litres")
        mine = event_of(sent)
        assert (mine.kind, mine.title, mine.text) == (MESSAGE, "Marcus", "milk: two litres")

    def test_a_group_message_is_its_senders_run_and_not_the_owners(self):
        theirs = event_of("iMessage received:\nFrom Alice to The Cabin: who brings the key?")
        mine = event_of(IMessageIntegration._format_sent_content(SimpleNamespace(chat_name="The Cabin", recipients=["Alice", "Bob"]),
                                                                  "I do"))
        assert theirs.title == "Alice → The Cabin" and mine.title == "Marcus → The Cabin"
        assert theirs.key != mine.key

    @pytest.mark.parametrize("from_me, chat, title", [
        (False, "46701740606@s.whatsapp.net", "Alice → Marcus"),
        (True, "46701740606@s.whatsapp.net", "Marcus → Alice"),
    ])
    def test_a_whatsapp_row_reads_as_who_wrote_to_whom(self, from_me, chat, title):
        names = SimpleNamespace(person=lambda jid, push_name="": "Alice", group=lambda jid: "The Cabin")
        incoming = SimpleNamespace(chat=chat, sender=None if from_me else chat, from_me=from_me, push_name="Alice")
        content = WhatsAppMessages.format_entry(incoming, names, "Marcus", SimpleNamespace(text="the ferry: 14:05", media=None))
        found = event_of(content, "WhatsApp")
        assert (found.kind, found.title, found.text, found.source) == (MESSAGE, title, "the ferry: 14:05", "WhatsApp")

    def test_a_photo_the_analyser_described_is_named_by_the_short_description(self):
        described = ImageAnalyzer.format_description({"short_description": "A cat on the porch",
                                                      "detailed_description": "A ginger cat sleeps on the porch."})
        alone = event_of(f"iMessage received:\nFrom Alice to Marcus: {described}")
        with_words = event_of(f"iMessage received:\nFrom Alice to Marcus: {described}\nText message: look at this")
        assert alone.text == "Photo: A cat on the porch"
        assert "look at this" in with_words.text and "ginger" not in with_words.text


class TestTheKindsOfTheFeeds:
    @pytest.fixture
    def feeds(self, monkeypatch):
        registered = [SimpleNamespace(feed_name="Telegram", category="Messages"),
                      SimpleNamespace(feed_name="Indigo", category="Home"),
                      SimpleNamespace(feed_name="Photos", category="Photos & files"),
                      SimpleNamespace(name="WhatsApp", category="Messages")]     # a placeholder: disabled, never built
        monitor = SimpleNamespace(contract_integrations=lambda contract: registered)
        monkeypatch.setattr(IntegrationMonitor, "get_instance", classmethod(lambda cls: monitor))

    def test_a_feeds_rows_are_of_the_kind_its_integrations_category_says(self, feeds):
        assert feed_kinds() == {"Telegram": MESSAGE, "Indigo": HOME, "Photos": EVENT}

    def test_the_process_view_files_a_home_feeds_row_under_the_home_filter(self, feeds):
        row(5, "Indigo", "Charlotte got home.")
        row(4, "server", "The update was installed.")
        view = ActivityView()
        assert [found["kind"] for found in view.page()["rows"]] == [SYSTEM, HOME]
        assert [found["title"] for found in view.page(kind="home")["rows"]] == ["Charlotte got home."]


class TestPagesAtTheirEdges:
    @pytest.mark.xfail(strict=True, reason="page() hands out the moment of its last row as `next` and the next page reads "
                                           "only what is older, so the other rows of that same second are on no page")
    def test_a_page_that_ends_between_two_rows_of_one_second_loses_neither(self, view):
        # Telegram dates its messages in whole seconds.
        database = FloxyDatabase.get_instance()
        for sender in ("Alice", "Bob", "Carol"):
            database.add_history_entry("system", f"Telegram received:\nFrom {sender} to Marcus: hi", NOW - 60, "Telegram")
        titles = [found["title"] for found in every_page(view, limit=2)]
        assert sorted(titles) == ["Alice → Marcus", "Bob → Marcus", "Carol → Marcus"]

    def test_a_page_cut_short_by_the_readings_it_may_cost_says_where_to_go_on(self, view, monkeypatch):
        monkeypatch.setattr(view_module, "READ_ROWS", 2)
        monkeypatch.setattr(view_module, "MAX_READS", 2)
        for minute in range(12):
            message(minute + 1, "Alice", "Marcus", f"message {minute}")
        first = view.page()
        assert first["next"] is not None and first["rows"][0]["count"] < 12
        assert sum(found["count"] for found in every_page(view, limit=40)) == 12

    def test_a_kind_that_is_none_is_every_kind(self, view):
        message(3, "Alice", "Marcus", "hi")
        check(2, rounds=[("All quiet.", [])])
        assert len(view.page(kind="nonsense")["rows"]) == 2


class TestChecksAtTheirEdges:
    def test_a_check_that_has_said_nothing_yet_is_not_one_that_found_nothing(self, view):
        check(5)
        check(1, running=True)
        running, quiet = view.page()["rows"]
        assert running["state"] == "running" and quiet["state"] == ""
        assert running["title"] != quiet["title"]

    def test_a_check_whose_record_cannot_be_read_is_left_out_of_the_timeline(self, view):
        kept = check(5, rounds=[("All quiet.", [])])
        for check_id, record in (("brokenjson01", "{not json"), ("anothershape", "[1, 2]"), ("nothingatall", "null")):
            FloxyDatabase.get_instance().save_check(check_id, NOW - 60, NOW - 50, records.NOTHING, record)
        assert [found["id"] for found in records.recorded()] == [kept.id]
        assert [found["count"] for found in view.page()["rows"]] == [1]
        assert view.detail("c.brokenjson01") is None


class TestARowOpenedByAnIdOfAnotherReach:
    @pytest.mark.xfail(strict=True, reason="_rows_opened titles a message run by run[0] of a run that is empty when the "
                                           "id's reach lies after its row: IndexError (a 500 from the route), not None")
    def test_a_message_row_named_with_a_reach_newer_than_itself_opens_as_nothing(self, view):
        message(5, "Alice", "Marcus", "hi")
        listed = view.page()["rows"][0]["id"]
        newest = listed.split(".")[1]
        assert view.detail(f"s.{newest}.{int((NOW + 3600) * 1000)}") is None
