"""MemoryView: the long-term memory as every screen shows it — the bank's, the procedures', the
memos' and the watch list's rows and facts, one row's text as blocks, a reading kept until its
source changes, and no vaulted value in anything that leaves the module."""
import json
from datetime import datetime, timedelta

import pytest

from assistant import MemoryFile, WatchList
from assistant import MemoryView as view_module
from assistant.Memos import Memos
from assistant.MemoryView import (CHECK_DUE, IDLE_DAYS, ON_TRACK, OPEN, OVERDUE, PAST_DUE, POLLED, STALE, WAITING,
                                  MemoryView, assess, span, wire_blocks)
from assistant.Procedures import Procedures
from common import MarkdownBlocks
from common.vault.Redactor import Redactor
from common.vault.Vault import Vault
from tests.unit.assistant.memory_fakes import NOW, item, last_use

PHONE = "+46701740605"
BANK = ("# The Family\n\n"
        "## People\n- Marcus likes tea.\n- Charlotte plays the cello.\n\n"
        "## Rules\nLights off at midnight.\n")
# A bank whose sections have parts: the people under the family, and a heading under one of them.
FAMILY = ("# The Family\nFour people.\n\n"
          "## Marcus\n- likes tea\n### Work\n- writes software\n\n"
          "## Charlotte\n- plays the cello\n\n"
          "# Rules\nQuiet.\n")


@pytest.fixture(autouse=True)
def stores(tmp_path, monkeypatch):
    """The four parts of the memory in a folder of the test's own."""
    monkeypatch.setattr(MemoryFile, "MEMORY_FILE", str(tmp_path / "memory" / "bank.md"))
    monkeypatch.setattr(view_module, "MEMORY_LOG_DIR", tmp_path / "log" / "memory")
    for cls, folder in ((Procedures, "procedures"), (Memos, "memos")):
        monkeypatch.setattr(cls, "DIR", tmp_path / "memory" / folder)
        monkeypatch.setattr(cls, "LOG_DIR", tmp_path / "log" / "memory" / folder)
        monkeypatch.setattr(cls, "USED_FILE", tmp_path / "cache" / f"{folder}_used.json")
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", tmp_path / "memory" / "watchlist")
    monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log" / "memory" / "watchlist")
    WatchList.WATCHLIST_DIR.mkdir(parents=True)


@pytest.fixture
def vault(tmp_path):
    return Vault(tmp_path / "vault.bin", "test")


@pytest.fixture
def view(vault):
    return MemoryView(Redactor(vault))


def bank(text: str = BANK):
    MemoryFile.write(text, MemoryFile.MEMORY_FILE)


def note(text: str):
    MemoryFile.append(text, MemoryFile.MEMORY_FILE)


def watch(*items: WatchList.Item):
    for entry in items:
        (WatchList.WATCHLIST_DIR / f"{entry.name}.md").write_text(entry.text())


def used(cls, **ago: timedelta):
    last_use(cls, {name.replace("_", "-"): delta for name, delta in ago.items()})


def fact(card: dict, key: str) -> dict:
    return next(f for f in card["facts"] if f["key"] == key)


def every_span(document: dict) -> list[dict]:
    """Every span of a document's blocks, a table's and a fence's included."""
    spans = []
    for block in document["blocks"]:
        spans += block.get("spans", [])
        spans += [s for line in block.get("lines", []) for s in line]
        spans += [s for row in [block.get("header") or []] + block.get("rows", []) for cell in row for s in cell]
    return spans


# --- Where a watch item stands ---

@pytest.mark.unit
class TestAssess:
    @pytest.mark.parametrize("entry,kind", [
        (item(every="6h", checked=timedelta(hours=2)), ON_TRACK),
        (item(every="6h", checked=timedelta(hours=7)), CHECK_DUE),
        (item(every="6h", checked=timedelta(hours=10)), OVERDUE),
        (item(every="6h"), CHECK_DUE),
        (item(every="6h", checked=timedelta(hours=1), due_in=-1), PAST_DUE),
        (item(every="weekly", checked=timedelta(days=1), updated_days_ago=WatchList.STALE_AFTER_DAYS), ON_TRACK),
        (item(updated_days_ago=WatchList.STALE_AFTER_DAYS), STALE),
        (item(every="when it rains", checked=timedelta(hours=1)), POLLED),
        (item(due_in=5), WAITING),
        (item(due_in=150, updated_days_ago=WatchList.STALE_AFTER_DAYS + 10), WAITING),
        (item(due_in=0, checked=timedelta(hours=1)), WAITING),
        (item(due_in=0), PAST_DUE),
        (item(), OPEN),
    ])
    def test_an_item_gets_the_state_its_cadence_and_dates_put_it_in(self, entry, kind):
        assert assess(entry, NOW).kind is kind

    def test_a_due_time_reached_without_a_look_is_past_due_the_same_day(self):
        reached = WatchList.Item("water-meter", "read it", (NOW - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M"),
                                 "2026-03-01", "2026-03-01", "", (NOW - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M"))
        assert assess(reached, NOW).kind is PAST_DUE and "2h" in assess(reached, NOW).reason
        looked = WatchList.Item("water-meter", "read it", reached.due, "2026-03-01", "2026-03-01", "",
                                (NOW - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"))
        assert assess(looked, NOW).kind is WAITING

    def test_the_next_check_is_one_cadence_after_the_last(self):
        entry = assess(item(every="6h", checked=timedelta(hours=2)), NOW)
        assert entry.next_check == NOW + timedelta(hours=4)
        assert entry.fraction == pytest.approx(1 / 3)

    def test_an_item_without_a_cadence_has_no_next_check(self):
        entry = assess(item(due_in=5, checked=timedelta(hours=2)), NOW)
        assert entry.next_check is None and entry.fraction is None and entry.due_days == 5

    def test_the_most_urgent_sorts_first(self):
        entries = [assess(i, NOW) for i in (
            item("on-track-later", every="1d", checked=timedelta(hours=1)),
            item("waiting", due_in=3),
            item("on-track-sooner", every="1d", checked=timedelta(hours=20)),
            item("late", every="6h", checked=timedelta(hours=20)),
            item("past", due_in=-2),
        )]
        assert [e.item.name for e in sorted(entries, key=lambda e: e.urgency)] == \
            ["past", "late", "on-track-sooner", "on-track-later", "waiting"]

    @pytest.mark.parametrize("checked,state", [(timedelta(hours=2), "ok"), (timedelta(hours=7), "due"),
                                               (timedelta(hours=10), "late")])
    def test_the_cadence_is_on_schedule_due_or_missed(self, checked, state):
        assert assess(item(every="6h", checked=checked), NOW).check_state == state

    @pytest.mark.parametrize("due_in,state", [(-1, "passed"), (0, "soon"), (view_module.DUE_SOON_DAYS, "soon"),
                                              (view_module.DUE_SOON_DAYS + 1, "ahead"), (None, "none")])
    def test_a_due_date_warns_from_the_warning_window_in(self, due_in, state):
        assert assess(item(due_in=due_in), NOW).due_state == state


@pytest.mark.unit
class TestSpan:
    @pytest.mark.parametrize("delta,text", [
        (timedelta(seconds=20), "<1m"), (timedelta(minutes=42), "42m"), (timedelta(hours=3), "3h"),
        (timedelta(hours=3, minutes=50), "3h 50m"), (timedelta(days=2, hours=4), "2d 4h"),
        (timedelta(days=12, hours=5), "12d"), (-timedelta(minutes=5), "5m"),
    ])
    def test_a_span_reads_in_its_two_largest_units(self, delta, text):
        assert span(delta) == text


# --- The bank ---

@pytest.mark.unit
class TestBankCard:
    def rows(self, view) -> list[dict]:
        return view.snapshot(NOW)["bank"]["rows"]

    def test_the_sections_are_the_rows_in_the_banks_order_each_with_the_next_accent(self, view):
        bank()
        assert [(row["id"], row["name"], row["kind"], row["accent"]) for row in self.rows(view)] == \
            [("people", "People", "section", 0), ("rules", "Rules", "section", 1)]

    def test_a_row_says_its_size_and_its_share_of_the_largest(self, view):
        bank()
        people, rules = self.rows(view)
        people_chars = len("## People") + len("- Marcus likes tea.") + len("- Charlotte plays the cello.")
        rules_chars = len("## Rules") + len("Lights off at midnight.")
        assert (people["size"], rules["size"]) == (str(people_chars), str(rules_chars))
        assert people["share"] == 1.0 and rules["share"] == pytest.approx(rules_chars / people_chars)

    def test_a_large_section_is_sized_in_thousands(self, view):
        bank("## People\n" + "- Ingeborg waters the plants.\n" * 100 + "## Rules\nQuiet.\n")
        assert self.rows(view)[0]["size"] == "2.9k"

    def test_a_title_alone_above_the_first_section_is_no_row(self, view):
        bank()
        assert "top" not in [row["kind"] for row in self.rows(view)]

    def test_text_above_the_first_section_is_a_row_of_its_own_under_the_banks_title(self, view):
        bank(BANK.replace("# The Family\n", "# The Family\nFour people and a cat.\n"))
        top = self.rows(view)[0]
        assert (top["id"], top["kind"], top["name"]) == ("top", "top", "The Family")
        assert [row["id"] for row in self.rows(view)] == ["top", "people", "rules"]

    def test_a_bank_without_headings_is_one_row(self, view):
        bank("Marcus likes tea.\nCharlotte plays the cello.\n")
        (row,) = self.rows(view)
        assert (row["id"], row["kind"]) == ("top", "top") and row["name"]

    def test_the_notes_since_the_curation_are_the_last_row(self, view):
        bank()
        note("Frances is allergic to cats.")
        notes = self.rows(view)[-1]
        assert (notes["id"], notes["kind"]) == ("notes", "notes")
        assert notes["size"] == str(len("Frances is allergic to cats."))
        assert [row["id"] for row in self.rows(view)] == ["people", "rules", "notes"]

    def test_a_freshly_curated_bank_has_no_notes_row(self, view):
        bank()
        assert "notes" not in [row["kind"] for row in self.rows(view)]

    def test_a_second_section_of_the_same_title_gets_an_id_of_its_own(self, view):
        bank("## People\nMarcus\n\n## Rules\nQuiet.\n\n## People\nCharlotte\n")
        assert [row["id"] for row in self.rows(view)] == ["people", "rules", "people-2"]

    def test_a_section_called_notes_does_not_take_the_notes_rows_id(self, view):
        bank("## Notes\nMarcus\n\n## Rules\nQuiet.\n")
        note("Frances is allergic to cats.")
        ids = [row["id"] for row in self.rows(view)]
        assert ids[-1] == "notes" and len(set(ids)) == 3

    def test_titles_without_a_latin_letter_still_get_ids_apart(self, view):
        bank("## Människor\nMarcus\n\n## 家族\nCharlotte\n\n## 規則\nQuiet.\n")
        ids = [row["id"] for row in self.rows(view)]
        assert all(ids) and len(set(ids)) == 3

    def test_a_sections_sub_headings_are_its_parts_and_no_rows_of_the_card(self, view):
        bank(FAMILY)
        family, rules = self.rows(view)
        assert [(part["id"], part["name"], part["kind"]) for part in family["parts"]] == \
            [("the-family.marcus", "Marcus", "part"), ("the-family.charlotte", "Charlotte", "part")]
        assert rules["parts"] == [] and (rules["id"], rules["accent"]) == ("rules", 1)

    def test_a_part_has_its_sections_accent_and_a_bar_on_the_sections_scale(self, view):
        bank(FAMILY.replace("# Rules\nQuiet.\n", "# Rules\n" + "Quiet at night.\n" * 40))
        family, rules = self.rows(view)
        marcus = family["parts"][0]
        chars = len("## Marcus") + len("- likes tea") + len("### Work") + len("- writes software")
        assert marcus["size"] == str(chars) and marcus["accent"] == family["accent"]
        assert rules["share"] == 1.0 and marcus["share"] == pytest.approx(chars / (len("# Rules") + 40 * len("Quiet at night.")))

    def test_a_heading_under_a_part_is_of_the_part_and_no_part_itself(self, view):
        bank(FAMILY)
        assert "Work" not in [part["name"] for row in self.rows(view) for part in row["parts"]]
        assert "writes software" in view.document("bank", "the-family.marcus", NOW)["text"]

    def test_parts_of_one_name_in_two_sections_get_ids_apart(self, view):
        bank("# Home\n## Notes\none\n## Notes\ntwo\n# Work\n## Notes\nthree\n")
        ids = [part["id"] for row in self.rows(view) for part in row["parts"]]
        assert len(set(ids)) == 3 and not set(ids) & {row["id"] for row in self.rows(view)}
        assert "three" in view.document("bank", ids[2], NOW)["text"]

    def test_a_heading_among_the_notes_is_no_part_of_the_last_section(self, view):
        bank(FAMILY)
        note("## Ingeborg\n- waters the plants")
        rows = self.rows(view)
        assert rows[-1]["kind"] == "notes" and "Ingeborg" not in [part["name"] for row in rows for part in row["parts"]]

    def test_an_install_without_a_bank_has_no_rows_and_says_so(self, view):
        card = view.snapshot(NOW)["bank"]
        assert card["rows"] == [] and card["empty"] and card["size"] == "0.0 KB" and card["detail"] == ""

    def test_the_card_is_sized_as_the_text_it_holds(self, view):
        bank("word " * 1024)
        card = view.snapshot(NOW)["bank"]
        assert card["size"] == "5.0 KB" and fact(card, "size")["value"] == "5.0 KB"
        assert "1024 words" in [detail["text"] for detail in fact(card, "size")["details"]]

    def test_the_sections_fact_counts_the_sections_not_every_heading(self, view):
        bank("## A\n### A1\n- one\n- two\n## B\n1. three\n")
        sections = fact(view.snapshot(NOW)["bank"], "sections")
        assert sections["value"] == "2"
        assert [detail["text"] for detail in sections["details"]] == ["3 headings", "3 entries"]


@pytest.mark.unit
class TestCuration:
    def snapshot_file(self, stamp: str):
        view_module.MEMORY_LOG_DIR.mkdir(parents=True, exist_ok=True)
        (view_module.MEMORY_LOG_DIR / f"{stamp}_memory.md").write_text("## Updated Memory\n" + BANK)

    def test_the_last_curation_is_read_from_the_newest_snapshots_name(self, view):
        bank()
        for stamp in ("20260308_031000", "20260309_030500", "20260309_041500"):
            self.snapshot_file(stamp)
        card = view.snapshot(NOW)["bank"]
        curation = fact(card, "curation")
        assert (curation["value"], curation["state"]) == ("1d 7h ago", "ok")
        assert any("2 nights" in detail["text"] for detail in curation["details"]), "two snapshots of one night are one night"
        assert "1d 7h ago" in card["detail"]

    def test_a_bank_never_curated_says_so_and_is_idle(self, view):
        bank()
        card = view.snapshot(NOW)["bank"]
        assert (fact(card, "curation")["value"], fact(card, "curation")["state"]) == ("never", "idle")

    def test_notes_taken_since_want_attention_and_none_are_idle(self, view):
        bank()
        assert fact(view.snapshot(NOW)["bank"], "notes")["state"] == "idle"
        note("Frances is allergic to cats.")
        note("Dave borrows the trailer on Fridays.")
        card = view.snapshot(NOW)["bank"]
        assert (fact(card, "notes")["value"], fact(card, "notes")["state"]) == ("2 notes", "attention")
        assert "2 new notes" in card["detail"]

    def test_a_note_of_several_lines_is_one_note(self, view):
        bank()
        note("Frances is allergic to cats.\nShe told us in March.")
        assert view.bank().notes == 1


# --- Procedures and memos ---

@pytest.mark.unit
class TestDocsCards:
    def test_every_file_is_a_row_by_name_with_what_it_is_for(self, view):
        Procedures.save("shop-checkout", "paying at shop.example", "open the cart\nclick Pay")
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        rows = view.snapshot(NOW)["procedures"]["rows"]
        assert [(row["id"], row["name"], row["when"], row["accent"]) for row in rows] == \
            [("courier", "courier", "rebooking a delivery", 0), ("shop-checkout", "shop-checkout", "paying at shop.example", 1)]

    def test_the_rows_come_last_used_first_and_those_used_at_one_moment_by_name(self, view):
        for name in ("courier", "printer", "router", "shop", "tyres"):
            Procedures.save(name, "a when", "step one")
        used(Procedures, printer=timedelta(days=3), shop=timedelta(hours=5), courier=timedelta(days=20))
        rows = view.snapshot(NOW)["procedures"]["rows"]
        assert [row["name"] for row in rows] == ["shop", "printer", "courier", "router", "tyres"]
        assert [row["accent"] for row in rows] == [0, 1, 2, 3, 4], "the text is in the rows' order"

    def test_a_load_moves_a_row_to_the_top_and_its_id_still_opens_its_text(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        Procedures.save("shop", "paying at shop.example", "open the cart")
        used(Procedures, courier=timedelta(hours=1))
        before = view.snapshot(NOW)["procedures"]["rows"]
        used(Procedures, courier=timedelta(hours=1), shop=timedelta(minutes=1))
        after = view.snapshot(NOW)["procedures"]["rows"]
        assert [row["name"] for row in before] == ["courier", "shop"]
        assert [row["name"] for row in after] == ["shop", "courier"]
        assert {row["name"]: row["id"] for row in before} == {row["name"]: row["id"] for row in after}
        assert "open the cart" in view.document("procedures", "shop", NOW)["text"]

    def test_a_row_says_when_it_was_last_used_and_how_fresh_that_is(self, view):
        for name in ("courier", "printer", "router", "shop", "tyres"):
            Procedures.save(name, "a when", "step one")
        used(Procedures, courier=timedelta(hours=5), printer=timedelta(days=3), router=timedelta(days=20),
             shop=timedelta(days=IDLE_DAYS + 5))
        rows = {row["name"]: (row["used"], row["used_state"]) for row in view.snapshot(NOW)["procedures"]["rows"]}
        assert rows == {"courier": ("5h", "today"), "printer": ("3d", "week"), "router": ("2w", "month"),
                        "shop": ("5w", "idle"), "tyres": ("1y", "idle")}

    def test_a_memo_written_since_it_was_loaded_shows_the_write_and_moves_to_the_top(self, view):
        """What the nightly curation does to a memo: a write, and no load."""
        for name in ("trip", "wine-list", "workouts"):
            Memos.save(name, "a when", "a line")
        last_use(Memos, loaded={"trip": timedelta(hours=11), "wine-list": timedelta(hours=12)},
                 written={"trip": timedelta(days=1), "wine-list": timedelta(hours=5), "workouts": timedelta(hours=2)})
        rows = view.snapshot(NOW)["memos"]["rows"]
        assert [(row["name"], row["used"]) for row in rows] == [("workouts", "2h"), ("wine-list", "5h"), ("trip", "11h")]
        assert "2h ago" in view.document("memos", "workouts", NOW)["detail"]

    def test_the_unused_fact_counts_what_was_neither_loaded_nor_written_lately(self, view):
        for name in ("courier", "printer", "shop"):
            Procedures.save(name, "a when", "step one")
        used(Procedures, courier=timedelta(days=IDLE_DAYS + 1), shop=timedelta(days=1))
        card = view.snapshot(NOW)["procedures"]
        unused = fact(card, "unused")
        assert (unused["value"], unused["state"]) == ("2 of 3", "attention")
        assert fact(card, "used")["details"][0]["text"] == "shop", "the latest use is named"
        assert "3 procedures" in card["detail"] and "2 unused" in card["detail"]

    def test_nothing_unused_is_as_it_should_be(self, view):
        Procedures.save("shop", "a when", "step one")
        used(Procedures, shop=timedelta(days=IDLE_DAYS - 1))
        card = view.snapshot(NOW)["procedures"]
        assert fact(card, "unused")["state"] == "ok" and "unused" not in card["detail"]

    def test_a_record_of_a_file_that_is_gone_is_not_counted(self, view):
        Procedures.save("shop", "a when", "step one")
        used(Procedures, removed_by_hand=timedelta(minutes=1))
        assert fact(view.snapshot(NOW)["procedures"], "used")["details"][0]["text"] == "shop"

    def test_the_memos_and_the_procedures_are_apart_each_with_its_own_record(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        Memos.save("wine-list", "choosing wine", "Barolo")
        used(Memos)
        used(Procedures, wine_list=timedelta(hours=1))
        cards = view.snapshot(NOW)
        assert [row["name"] for row in cards["procedures"]["rows"]] == ["courier"]
        assert [(row["name"], row["used"]) for row in cards["memos"]["rows"]] == [("wine-list", "1y")]

    def test_a_files_own_headings_are_its_parts_and_no_rows(self, view):
        """One procedure with two parts: its parts would divide the text were they left to."""
        Procedures.save("shop-checkout", "paying at shop.example", "## Card declined\nuse the other\n\n## Refund\nwrite to them")
        card = view.snapshot(NOW)["procedures"]
        assert [row["name"] for row in card["rows"]] == ["shop-checkout"]
        assert fact(card, "sections")["value"] == "1"

    def test_a_store_with_no_files_has_no_rows_and_says_so_in_its_own_words(self, view):
        cards = view.snapshot(NOW)
        for box, store in (("procedures", Procedures), ("memos", Memos)):
            assert cards[box]["rows"] == [] and cards[box]["empty"] == store.EMPTY and cards[box]["detail"] == ""
            assert cards[box]["size"] == "0.0 KB"


# --- The watch list ---

@pytest.mark.unit
class TestWatchCard:
    ITEMS = (item("sofa-delivery", every="1d", checked=timedelta(hours=1)),
             item("passport", due_in=3),
             item("festival-tickets", every="6h", checked=timedelta(hours=20)),
             item("library-books", due_in=-2),
             item("garden-plans"))

    def rows(self, view) -> dict:
        return {row["name"]: row for row in view.snapshot(NOW)["watch"]["rows"]}

    def test_the_rows_are_the_open_items_most_urgent_first(self, view):
        watch(*self.ITEMS)
        assert [row["name"] for row in view.snapshot(NOW)["watch"]["rows"]] == \
            ["library-books", "festival-tickets", "sofa-delivery", "passport", "garden-plans"]

    def test_the_state_of_each_row_is_a_contract_with_the_apps(self, view):
        """The app picks a row's colour by these words."""
        watch(*self.ITEMS, item("router-firmware", every="1d", checked=timedelta(hours=30)),
              item("boiler", updated_days_ago=WatchList.STALE_AFTER_DAYS), item("well-water", every="when it rains"))
        assert {name: row["state"] for name, row in self.rows(view).items()} == {
            "library-books": "past_due", "festival-tickets": "overdue", "router-firmware": "check_due", "boiler": "stale",
            "sofa-delivery": "on_track", "well-water": "polled", "passport": "waiting", "garden-plans": "open"}

    def test_a_polled_row_says_when_its_next_check_falls_and_how_much_of_the_cadence_is_gone(self, view):
        watch(*self.ITEMS)
        rows = self.rows(view)
        late, ahead = rows["festival-tickets"], rows["sofa-delivery"]
        assert (late["next"], late["next_state"]) == ("14h late", "late")
        assert late["progress"] == pytest.approx(20 / 6)
        assert (ahead["next"], ahead["next_state"]) == ("in 23h", "")
        assert ahead["progress"] == pytest.approx(1 / 24)
        assert (ahead["last"], ahead["every"], ahead["status"]) == ("1h ago", "1d", ON_TRACK.label)

    def test_a_row_nobody_polls_has_no_next_check_and_no_progress(self, view):
        watch(*self.ITEMS)
        row = self.rows(view)["passport"]
        assert (row["next"], row["progress"], row["last"], row["every"]) == ("", None, "never", "")

    def test_a_check_never_made_is_due_now(self, view):
        watch(item("router-firmware", every="1d"))
        row = self.rows(view)["router-firmware"]
        assert (row["next"], row["next_state"], row["progress"]) == ("now", "due", 1.0)

    def test_a_row_says_its_due_date_and_how_far_off_it_is(self, view):
        watch(*self.ITEMS, item("dentist", due_in=1))
        rows = self.rows(view)
        assert (rows["passport"]["due"], rows["passport"]["due_state"]) == ("Mar 13 · in 3d", "ahead")
        assert (rows["dentist"]["due"], rows["dentist"]["due_state"]) == ("Mar 11 · tomorrow", "soon")
        assert (rows["library-books"]["due"], rows["library-books"]["due_state"]) == ("Mar 8 · 2d ago", "passed")
        assert (rows["garden-plans"]["due"], rows["garden-plans"]["due_state"]) == ("", "none")

    def test_a_due_time_today_shows_the_hour_and_how_far_off_it_is(self, view):
        at = lambda name, hours: WatchList.Item(name, "order 4711", due=(NOW + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M"),
                                                checked=(NOW - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M"))
        watch(at("parcel", 2), at("water-meter", 26))
        rows = self.rows(view)
        assert rows["parcel"]["due"] == "Mar 10 14:00 · in 2h"
        assert rows["water-meter"]["due"] == "Mar 11 14:00 · tomorrow", "another day keeps the day count, not the hours"

    def test_a_due_nobody_can_read_as_a_date_is_shown_as_written(self, view):
        watch(WatchList.Item("parcel", "order 4711", due="when the shop reopens"))
        assert self.rows(view)["parcel"]["due"] == "when the shop reopens"

    def test_the_next_check_fact_names_the_one_that_falls_first_and_is_late_with_it(self, view):
        watch(*self.ITEMS)
        card = view.snapshot(NOW)["watch"]
        following = fact(card, "next_check")
        assert (following["value"], following["state"]) == ("14h late", "late")
        assert following["details"][0]["text"] == "festival-tickets"
        assert "5 items" in card["detail"] and "14h late" in card["detail"]

    @pytest.mark.parametrize("checked,state", [(timedelta(hours=1), "ok"), (timedelta(hours=25), "attention")])
    def test_the_next_check_fact_is_as_it_should_be_until_a_check_is_due(self, view, checked, state):
        watch(item("sofa-delivery", every="1d", checked=checked))
        assert fact(view.snapshot(NOW)["watch"], "next_check")["state"] == state

    def test_the_watching_fact_sorts_the_items_into_polled_dated_and_open(self, view):
        watch(*self.ITEMS)
        watching = fact(view.snapshot(NOW)["watch"], "watching")
        assert watching["value"] == "5 items"
        assert [detail["text"] for detail in watching["details"]] == ["2 polled", "2 waiting for a date", "1 open"]

    def test_the_size_measures_the_notes_of_every_open_item(self, view):
        watch(item("sofa-delivery", note="Ordered in May.\nThe shop calls a week ahead."), item("passport", note="x" * 2048, due_in=10))
        assert view.snapshot(NOW)["watch"]["size"] == "2.0 KB"

    def test_an_empty_list_has_no_rows_idle_facts_and_says_so(self, view):
        card = view.snapshot(NOW)["watch"]
        assert card["rows"] == [] and card["empty"] == WatchList.EMPTY and card["detail"] == ""
        assert fact(card, "next_check")["state"] == fact(card, "last_check")["state"] == "idle"


# --- One row's text ---

@pytest.mark.unit
class TestDocument:
    def test_a_section_opens_under_its_title_which_is_not_repeated_in_its_text(self, view):
        bank()
        people = view.document("bank", "people", NOW)
        assert people["title"] == "People"
        assert [block["kind"] for block in people["blocks"]] == ["bullet", "bullet"]
        assert [block["spans"][0]["text"] for block in people["blocks"]] == ["Marcus likes tea.", "Charlotte plays the cello."]
        assert people["text"] == "## People\n- Marcus likes tea.\n- Charlotte plays the cello.\n"

    def test_a_section_ends_where_the_next_begins(self, view):
        bank()
        note("Frances is allergic to cats.")
        rules = view.document("bank", "rules", NOW)
        assert [block["spans"][0]["text"] for block in rules["blocks"]] == ["Lights off at midnight."]

    def test_a_part_opens_as_its_own_text_under_its_name_and_says_which_section_it_is_of(self, view):
        bank(FAMILY)
        charlotte = view.document("bank", "the-family.charlotte", NOW)
        assert (charlotte["title"], charlotte["kind"]) == ("Charlotte", "part")
        assert charlotte["text"] == "## Charlotte\n- plays the cello\n"
        assert [block["kind"] for block in charlotte["blocks"]] == ["bullet"]
        assert charlotte["detail"].startswith("The Family") and "1 entry" in charlotte["detail"]

    def test_a_section_still_opens_whole_with_its_parts_in_it(self, view):
        bank(FAMILY)
        family = view.document("bank", "the-family", NOW)
        assert "Four people." in family["text"] and "plays the cello" in family["text"] and "Quiet." not in family["text"]
        assert not family["detail"].startswith("The Family")

    def test_the_document_takes_the_accent_of_the_row_that_was_tapped(self, view):
        bank()
        row = view.snapshot(NOW)["bank"]["rows"][1]
        rules = view.document("bank", row["id"], NOW)
        assert rules["accent"] == row["accent"] == 1
        assert {block["accent"] for block in rules["blocks"]} == {1}

    def test_a_sections_parts_are_headings_in_its_text(self, view):
        bank("## People\n### Children\n- Frances\n## Rules\nQuiet.\n")
        heading = view.document("bank", "people", NOW)["blocks"][0]
        assert (heading["kind"], heading["depth"], heading["spans"][0]["text"]) == ("heading", 1, "Children")

    def test_what_stands_above_the_first_section_opens_without_the_banks_title(self, view):
        bank(BANK.replace("# The Family\n", "# The Family\nFour people and a cat.\n"))
        top = view.document("bank", "top", NOW)
        assert top["title"] == "The Family" and top["kind"] == "top"
        assert [block["spans"][0]["text"] for block in top["blocks"]] == ["Four people and a cat."]

    def test_the_notes_open_as_their_text_without_the_band(self, view):
        bank()
        note("Frances is allergic to cats.")
        notes = view.document("bank", "notes", NOW)
        assert notes["kind"] == "notes" and notes["accent"] == MarkdownBlocks.BAND
        assert [block["kind"] for block in notes["blocks"]] == ["text"]
        assert notes["text"] == "Frances is allergic to cats.\n"

    def test_a_detail_line_says_how_much_there_is(self, view):
        bank()
        assert "2 entries" in view.document("bank", "people", NOW)["detail"]

    def test_a_procedure_opens_under_its_name_with_its_own_headings_as_parts(self, view):
        Procedures.save("shop-checkout", "paying at shop.example", "open the cart\n\n## Card declined\nuse the other card")
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        document = view.document("procedures", "shop-checkout", NOW)
        assert document["title"] == "shop-checkout" and document["accent"] == 1
        texts = [(block["kind"], block["spans"][0]["text"]) for block in document["blocks"] if block["kind"] != "blank"]
        assert texts == [("text", "When: paying at shop.example"), ("text", "open the cart"), ("heading", "Card declined"),
                         ("text", "use the other card")]
        assert next(block for block in document["blocks"] if block["kind"] == "heading")["depth"] == 1
        assert "call the courier" not in json.dumps(document)

    def test_a_procedures_text_to_copy_is_the_file_as_it_was_saved(self, view):
        Procedures.save("shop-checkout", "paying at shop.example", "open the cart\n\n## Card declined\nuse the other card")
        assert view.document("procedures", "shop-checkout", NOW)["text"] == Procedures.read("shop-checkout")

    def test_a_procedure_says_when_it_was_last_used(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        used(Procedures, courier=timedelta(days=3))
        assert "3d" in view.document("procedures", "courier", NOW)["detail"]

    def test_a_memo_opens_from_the_memos(self, view):
        Memos.save("wine-list", "choosing wine", "- Barolo\n- Chablis")
        document = view.document("memos", "wine-list", NOW)
        assert [block["spans"][0]["text"] for block in document["blocks"] if block["kind"] == "bullet"] == ["Barolo", "Chablis"]

    def test_a_watch_item_opens_with_its_facts_in_the_consoles_order_over_its_note(self, view):
        watch(item("festival-tickets", every="6h", checked=timedelta(hours=20), due_in=3, note="Sold out.\n\n- ask **Alice**"))
        document = view.document("watch", "festival-tickets", NOW)
        assert [f["label"] for f in document["facts"]] == ["Status", "Next check", "Last check", "Cadence", "Due", "Updated", "Created"]
        assert document["title"] == "festival-tickets" and document["state"] == "overdue"
        assert [block["kind"] for block in document["blocks"]] == ["text", "blank", "bullet"]
        assert {"text": "Alice", "bold": True} in document["blocks"][-1]["spans"]
        assert document["text"] == "Sold out.\n\n- ask **Alice**\n"

    def test_the_bar_goes_on_the_next_check_and_nowhere_else(self, view):
        watch(item("festival-tickets", every="6h", checked=timedelta(hours=3)))
        facts = {f["label"]: f for f in view.document("watch", "festival-tickets", NOW)["facts"]}
        assert facts["Next check"]["progress"] == pytest.approx(0.5)
        assert [label for label, f in facts.items() if f["progress"] is not None] == ["Next check"]

    def test_a_watch_items_facts_say_how_each_stands(self, view):
        watch(item("festival-tickets", every="6h", checked=timedelta(hours=20), due_in=1), item("garden-plans"))
        late = {f["label"]: f for f in view.document("watch", "festival-tickets", NOW)["facts"]}
        assert (late["Status"]["state"], late["Next check"]["state"], late["Due"]["state"]) == ("overdue", "late", "soon")
        assert "14h late" in late["Next check"]["value"] and late["Cadence"]["value"] == "6h"
        bare = {f["label"]: f for f in view.document("watch", "garden-plans", NOW)["facts"]}
        assert bare["Next check"]["progress"] is None and bare["Next check"]["state"] == "none"
        assert (bare["Cadence"]["value"], bare["Due"]["value"]) == ("", ""), "an empty value stands for nothing there"
        assert (bare["Last check"]["value"], bare["Last check"]["state"]) == ("never", "none")

    @pytest.mark.parametrize("box,row", [("bank", "holidays"), ("procedures", "courier"), ("memos", "wine-list"),
                                         ("watch", "parcel"), ("vault", "people"), ("", "")])
    def test_a_row_or_a_card_that_is_not_there_has_no_document(self, view, box, row):
        bank()
        assert view.document(box, row, NOW) is None

    def test_a_row_deleted_since_the_cards_were_read_has_no_document_any_more(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        row = view.snapshot(NOW)["procedures"]["rows"][0]["id"]
        assert view.document("procedures", row, NOW) is not None
        Procedures.delete("courier")
        assert view.document("procedures", row, NOW) is None

    def test_every_row_of_every_card_has_a_document(self, view):
        bank(BANK.replace("# The Family\n", "# The Family\nFour people and a cat.\n"))
        note("Frances is allergic to cats.")
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        Memos.save("wine-list", "choosing wine", "Barolo")
        watch(*TestWatchCard.ITEMS)
        cards = view.snapshot(NOW)
        for box in ("bank", "procedures", "memos", "watch"):
            assert cards[box]["rows"]
            for row in cards[box]["rows"]:
                assert view.document(box, row["id"], NOW)["title"] == row["name"]


# --- Kept until its source changes ---

@pytest.mark.unit
class TestKept:
    def test_the_bank_is_read_once_until_the_file_changes(self, view):
        bank()
        first = view.bank()
        assert view.bank() is first
        note("Frances is allergic to cats.")
        second = view.bank()
        assert second is not first and second.notes == 1

    def test_a_curation_that_absorbs_the_notes_is_a_new_reading(self, view):
        bank()
        note("Frances is allergic to cats.")
        assert view.bank().notes == 1
        bank(BANK + "- Frances is allergic to cats.\n")
        assert view.bank().notes == 0 and not view.bank().bands

    def test_the_procedures_are_read_once_until_one_changes(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        first = view.docs(Procedures)
        assert view.docs(Procedures) is first
        Procedures.save("courier", "rebooking a delivery", "write to the courier")
        assert view.docs(Procedures) is not first
        assert "write to the courier" in "".join(view.docs(Procedures).lines)

    def test_the_watch_items_are_read_once_until_one_is_added(self, view):
        watch(item("parcel"))
        first = view.watch()
        assert view.watch() is first
        watch(item("passport", due_in=3))
        assert view.watch() is not first and len(view.watch()) == 2

    def test_a_secret_added_to_the_vault_is_masked_at_the_next_asking(self, view, vault):
        bank(f"## People\n- Marcus: {PHONE}\n")
        watch(item("parcel", note=f"ring {PHONE}"))
        first = view.bank()
        assert PHONE in "".join(first.lines)
        vault.add("phone", "Marcus's mobile", PHONE, id="marcus-mobile")
        assert view.bank() is not first
        assert PHONE not in "".join(view.bank().lines) and PHONE not in view.watch()[0].note

    def test_each_part_keeps_its_own_reading(self, view):
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        Memos.save("wine-list", "choosing wine", "Barolo")
        procedures, memos = view.docs(Procedures), view.docs(Memos)
        assert view.docs(Procedures) is procedures and view.docs(Memos) is memos
        assert [row.name for row in procedures.rows] == ["courier"] and [row.name for row in memos.rows] == ["wine-list"]

    def test_what_depends_on_the_clock_is_worked_out_at_every_asking(self, view):
        watch(item("sofa-delivery", every="1d", checked=timedelta(hours=1)))
        ask = lambda now: view.snapshot(now)["watch"]["rows"][0]
        assert (ask(NOW)["next"], ask(NOW)["state"]) == ("in 23h", "on_track")
        later = ask(NOW + timedelta(hours=30))
        assert (later["next"], later["state"]) == ("7h late", "check_due")


# --- No vaulted value leaves the module ---

@pytest.mark.unit
class TestMasking:
    @pytest.fixture
    def view(self, vault):
        vault.add("phone", "Marcus's mobile", PHONE, id="marcus-mobile")
        return MemoryView(Redactor(vault))

    @pytest.fixture
    def stocked(self, view):
        """The number in every part of the memory, in every kind of block."""
        bank(f"# The Family\nReach us on {PHONE}.\n\n"
             f"## People\n- Mobile: {PHONE}\n- **Marcus {PHONE}** at work\n\n"
             f"## Numbers\n| Who | Number |\n|---|---|\n| Marcus | {PHONE} |\n\n```\ndial {PHONE}\n```\n")
        note(f"Ingeborg's new number is {PHONE}.")
        Procedures.save("courier", f"when {PHONE} rings", f"call {PHONE} and give the order number")
        Memos.save("wine-list", "choosing wine", f"> the merchant answers on {PHONE}")
        watch(item("parcel", every="1d", checked=timedelta(hours=1), note=f"ring {PHONE} before noon"))
        return view

    def everything(self, view) -> list[dict]:
        cards = view.snapshot(NOW)
        documents = [view.document(box, row["id"], NOW) for box in ("bank", "procedures", "memos", "watch")
                     for row in cards[box]["rows"]]
        assert len(documents) == 7 and all(documents)
        return [cards] + documents

    def test_no_vaulted_value_is_in_the_cards_or_in_any_rows_document(self, stocked):
        for answer in self.everything(stocked):
            assert PHONE not in json.dumps(answer, ensure_ascii=False)

    def test_every_mask_is_a_span_marked_secret_and_nothing_else_is(self, stocked):
        mask = stocked.redactor.mask(PHONE)
        assert mask != PHONE
        documents = self.everything(stocked)[1:]
        for document in documents:
            spans = every_span(document)
            assert [s["text"] for s in spans if s.get("secret")] == [mask] * document["text"].count(mask)
            assert not any(mask in s["text"] for s in spans if not s.get("secret"))
        assert sum(document["text"].count(mask) for document in documents) == 10, "every place the number was written"

    def test_a_mask_keeps_the_marks_around_it(self, stocked):
        mask = stocked.redactor.mask(PHONE)
        spans = every_span(stocked.document("bank", "people", NOW))
        assert {"text": mask, "bold": True, "secret": True} in spans
        assert {"text": "Marcus ", "bold": True} in spans

    def test_a_mask_in_a_table_and_in_a_fence_is_marked_too(self, stocked):
        mask = stocked.redactor.mask(PHONE)
        table, fence = [block for block in stocked.document("bank", "numbers", NOW)["blocks"] if block["kind"] in ("table", "code")]
        assert table["rows"] == [[[{"text": "Marcus"}], [{"text": mask, "secret": True}]]]
        assert fence["lines"] == [[{"text": "dial "}, {"text": mask, "secret": True}]]

    def test_the_text_handed_over_for_copying_is_masked(self, stocked):
        mask = stocked.redactor.mask(PHONE)
        for box, row in (("bank", "people"), ("bank", "notes"), ("procedures", "courier"), ("memos", "wine-list"), ("watch", "parcel")):
            assert mask in stocked.document(box, row, NOW)["text"]

    def test_what_a_procedure_is_for_is_masked_in_its_row(self, stocked):
        row = stocked.snapshot(NOW)["procedures"]["rows"][0]
        assert stocked.redactor.mask(PHONE) in row["when"]

    def test_a_view_over_an_empty_vault_marks_nothing(self, vault):
        bank(f"## People\n- Mobile: {PHONE}\n")
        plain = MemoryView(Redactor(vault))
        assert not any(s.get("secret") for s in every_span(plain.document("bank", "people", NOW)))

    def test_no_vaulted_value_in_a_watch_items_due_or_cadence_reaches_a_screen(self, view):
        """Both are free text the model writes, as the note is."""
        watch(WatchList.Item("parcel", "order 4711", due=f"when {PHONE} calls", created="2026-03-01", updated="2026-03-09",
                             every=f"after {PHONE} rings", checked="2026-03-10 11:00"))
        answers = [view.snapshot(NOW), view.document("watch", "parcel", NOW)]
        assert PHONE not in json.dumps(answers, ensure_ascii=False)


# --- The blocks as the apps read them ---

def wired(*lines: str) -> list[dict]:
    return wire_blocks(MarkdownBlocks.parse(list(lines)).blocks)


@pytest.mark.unit
class TestWireBlocks:
    def test_a_tables_rows_are_one_block_with_its_header_apart(self):
        (table,) = wired("| Wine | Year |", "|---|---|", "| Barolo | 2019 |", "| Chablis | 2022 |")
        assert table["kind"] == "table"
        assert table["header"] == [[{"text": "Wine"}], [{"text": "Year"}]]
        assert table["rows"] == [[[{"text": "Barolo"}], [{"text": "2019"}]], [[{"text": "Chablis"}], [{"text": "2022"}]]]

    def test_a_table_without_a_rule_row_has_no_header(self):
        (table,) = wired("| Barolo | 2019 |", "| Chablis | 2022 |")
        assert table["header"] is None and len(table["rows"]) == 2

    def test_two_tables_stay_two(self):
        first, between, second = wired("| a |", "| b |", "between", "| c |")
        assert (first["kind"], between["kind"], second["kind"]) == ("table", "text", "table")
        assert len(first["rows"]) == 2 and len(second["rows"]) == 1

    def test_a_fences_lines_are_one_block_an_empty_line_included(self):
        before, fence, after = wired("run:", "```", "cd keep", "", "./start.sh", "```", "done")
        assert fence["kind"] == "code"
        assert fence["lines"] == [[{"text": "cd keep"}], [], [{"text": "./start.sh"}]]
        assert (before["kind"], after["kind"]) == ("text", "text")

    def test_a_blank_line_is_kept_only_where_it_parts_two_blocks_of_text(self):
        blocks = wired("", "## Rules", "", "Quiet.", "", "", "Lights off.", "", "### Night", "", "- sleep", "", "")
        assert [block["kind"] for block in blocks] == ["heading", "text", "blank", "text", "blank", "heading", "bullet"]

    def test_a_span_names_only_the_marks_it_has(self):
        (block,) = wired("plain **bold** `code` [shop](https://shop.example)")
        assert block["spans"] == [{"text": "plain "}, {"text": "bold", "bold": True}, {"text": " "},
                                  {"text": "code", "code": True}, {"text": " "},
                                  {"text": "shop", "href": "https://shop.example"}]

    def test_neighbours_that_read_alike_are_one_span(self):
        (block,) = wired(r"2 \* 3 is six")
        assert block["spans"] == [{"text": "2 * 3 is six"}]

    def test_each_kind_carries_what_a_screen_draws_it_by(self):
        heading, task, done, numbered, nested = wired("## Rules", "- [ ] call Ingeborg", "- [x] water", "2. pour", "    - deep")
        assert (heading["level"], heading["depth"]) == (2, 0)
        assert (task["task"], done["task"]) == ("open", "done") and "task" not in nested
        assert numbered["marker"] == "2."
        assert nested["indent"] == 4 and heading["indent"] == 0

    def test_a_bullets_label_is_marked(self):
        (bullet,) = wired("- Mobile: on the hall shelf")
        assert bullet["spans"] == [{"text": "Mobile:", "key": True}, {"text": " on the hall shelf"}]

    def test_the_blocks_are_json_ready(self):
        blocks = wired("## Rules", "| a |", "|---|", "| b |", "```", "x", "```", "- [x] **done** `now`", "> said")
        assert json.loads(json.dumps(blocks)) == blocks
        assert not any("table" in block for block in blocks), "the line a table starts at is the reader's own"


# --- The first curation ---

@pytest.mark.unit
class TestNotice:
    def test_the_heads_up_stands_over_the_cards_while_the_first_curation_runs(self, view, monkeypatch):
        from assistant import FirstRun
        from assistant.FirstRun import CurationProgress
        monkeypatch.setattr(FirstRun.Pipeline, "curation", None)
        assert view.snapshot(NOW)["notice"] is None
        monkeypatch.setattr(FirstRun.Pipeline, "curation", CurationProgress.begin(10, 3, now=0.0))
        notice = view.snapshot(NOW)["notice"]
        assert notice["label"] and notice["text"]


@pytest.mark.unit
class TestShared:
    def test_the_processs_view_masks_over_whichever_vault_is_the_singleton(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MemoryView, "_shared", None)
        first, second = Vault(tmp_path / "one.bin", "test"), Vault(tmp_path / "two.bin", "test")
        monkeypatch.setattr(Vault, "get_instance", classmethod(lambda cls: first))
        shared = MemoryView.shared()
        assert MemoryView.shared() is shared and shared.redactor.vault is first
        monkeypatch.setattr(Vault, "get_instance", classmethod(lambda cls: second))
        assert shared.redactor.vault is second

    def test_a_reading_made_over_one_vault_is_not_served_over_another(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MemoryView, "_shared", None)
        bank(f"## People\n- Mobile: {PHONE}\n")
        empty, stocked = Vault(tmp_path / "one.bin", "test"), Vault(tmp_path / "two.bin", "test")
        stocked.add("phone", "Marcus's mobile", PHONE, id="marcus-mobile")
        monkeypatch.setattr(Vault, "get_instance", classmethod(lambda cls: empty))
        assert PHONE in "".join(MemoryView.shared().bank().lines)
        monkeypatch.setattr(Vault, "get_instance", classmethod(lambda cls: stocked))
        assert PHONE not in "".join(MemoryView.shared().bank().lines)


def code_lines(document: dict) -> list[str]:
    return ["".join(span["text"] for span in line) for block in document["blocks"] if block["kind"] == "code"
            for line in block["lines"]]


class TestTextsThatStrainTheReading:
    """What a file's own text must not do to the rows around it."""

    def test_a_closed_fence_in_one_procedure_leaves_the_others_their_rows(self, view):
        Procedures.save("alarm", "arming the house", "```\narm --all\n```")
        Procedures.save("boiler", "bleeding a radiator", "open the valve")
        rows = view.snapshot(NOW)["procedures"]["rows"]
        assert {row["name"] for row in rows} == {"alarm", "boiler"}
        assert code_lines(view.document("procedures", "alarm", NOW)) == ["arm --all"]

    def test_a_fence_left_open_in_one_procedure_hides_none_of_the_others(self, view):
        Procedures.save("alarm", "arming the house", "```\narm --all")
        Procedures.save("boiler", "bleeding a radiator", "open the valve")
        Procedures.save("courier", "rebooking a delivery", "call the courier")
        card = view.snapshot(NOW)["procedures"]
        assert {row["name"] for row in card["rows"]} == {"alarm", "boiler", "courier"}
        assert all(view.document("procedures", row["id"], NOW) for row in card["rows"])

    def test_a_comment_in_a_procedures_fence_is_shown_as_it_was_written(self, view):
        Procedures.save("boiler", "bleeding a radiator", "Run:\n\n```sh\n# install it\nbrew install valve\n```")
        assert code_lines(view.document("procedures", "boiler", NOW)) == ["# install it", "brew install valve"]

    def test_a_note_that_opens_with_a_heading_is_listed_once_under_the_notes(self, view):
        bank()
        note("## Rules\nNo screens at dinner.")
        rows = view.snapshot(NOW)["bank"]["rows"]
        assert [(row["name"], row["kind"]) for row in rows] == \
            [("People", "section"), ("Rules", "section"), ("New notes", "notes")]
