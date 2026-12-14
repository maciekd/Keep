"""`assistant.MemoryGrowth`: the long-term memory's size per day, read from the headers of the
curation logs and from the memory as it stands, for the chart the console and the app draw."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from assistant import MemoryFile, MemoryGrowth, WatchList
from assistant.Memos import Memos
from assistant.Procedures import Procedures
from common import MemorySizes
from common.MemoryLogMonitor import MemoryLogMonitor

TODAY = date(2026, 3, 10)


@pytest.fixture(autouse=True)
def memory(tmp_path, monkeypatch):
    """A memory folder and a log folder of the test's own: no bank, no file, no log yet."""
    root = tmp_path / "memory"
    monkeypatch.setattr(MemoryFile, "MEMORY_FILE", str(root / "bank.md"))
    monkeypatch.setattr(Procedures, "DIR", root / "procedures")
    monkeypatch.setattr(Memos, "DIR", root / "memos")
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", root / "watchlist")
    monkeypatch.setattr(MemoryGrowth, "LOG_DIR", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    root.mkdir()
    return root


@pytest.fixture
def logs(tmp_path):
    return tmp_path / "logs"


def header(new_size_chars: int, extra_bytes: int = 0, folders: dict = None) -> str:
    return ("# Memory Debug Log\n\n"
            "- Timestamp: 2026-01-01 04:00:00\n"
            "- Interactions: 50\n"
            "- Calendar events: 5\n"
            "- Old size: 4000 chars\n"
            f"- New size: {new_size_chars} chars\n"
            + "".join(f"- {MemorySizes.FOLDERS[part]}: {chars} chars\n" for part, chars in (folders or {}).items()) +
            "- LLM duration: 10.0s\n\n"
            "---\n\n" + "x" * extra_bytes)


def sizes(growth) -> dict:
    """Each layer's sizes by its part, in the stack's order."""
    return {layer.key: layer.sizes for layer in growth.layers}


@pytest.mark.unit
class TestTheNightsOnRecord:
    def test_a_nights_size_is_what_the_header_says_not_the_size_of_the_log(self, logs):
        (logs / "20260101_040000_abc123_memory.md").write_text(header(5120, extra_bytes=200_000))
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [date(2026, 1, 1)]
        assert sizes(growth) == {"bank": [5.0]}

    def test_the_nights_come_oldest_first_whatever_order_the_folder_lists_them_in(self, logs):
        (logs / "20260101_040000_abc123_memory.md").write_text(header(1024))
        (logs / "20260103_040000_def456_memory.md").write_text(header(2048))
        (logs / "20260102_040000_aaa999_memory.md").write_text(header(3072))
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)]
        assert sizes(growth)["bank"] == [1.0, 3.0, 2.0]
        assert growth.totals == [1.0, 3.0, 2.0]

    def test_a_log_folder_that_is_not_there_gives_no_days(self, tmp_path, monkeypatch):
        monkeypatch.setattr(MemoryGrowth, "LOG_DIR", tmp_path / "does_not_exist")
        growth = MemoryGrowth.read(TODAY)
        assert (growth.days, growth.layers, growth.totals, growth.total) == ([], [], [], "")

    def test_a_file_that_is_no_curation_log_or_has_no_real_date_is_left_out(self, logs):
        (logs / "20260101_040000_abc_memory.md").write_text(header(1024))
        (logs / "not_a_memory_file.txt").write_text("junk")
        (logs / "memory.md").write_text("junk")
        (logs / "99999999_040000_abc_memory.md").write_text(header(1024))
        (logs / "watchlist").mkdir()
        assert MemoryGrowth.read(TODAY).days == [date(2026, 1, 1)]

    def test_a_log_without_the_size_line_is_left_out(self, logs):
        (logs / "20260101_040000_abc123_memory.md").write_text("# Memory Debug Log\n\nno header here, just text\n")
        (logs / "20260102_040000_def456_memory.md").write_text(header(2048))
        assert MemoryGrowth.read(TODAY).days == [date(2026, 1, 2)]

    def test_a_night_with_several_logs_is_the_largest_of_them(self, logs):
        (logs / "20260101_040000_aaaaaa_memory.md").write_text(header(1024))
        (logs / "20260101_120000_bbbbbb_memory.md").write_text(header(5120))
        (logs / "20260101_180000_cccccc_memory.md").write_text(header(3072))
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [date(2026, 1, 1)]
        assert sizes(growth) == {"bank": [5.0]}

    def test_a_log_with_the_folders_sizes_gives_every_part_and_an_older_one_the_bank_alone(self, logs):
        (logs / "20260101_040000_aaaaaa_memory.md").write_text(header(1024))
        (logs / "20260102_040000_bbbbbb_memory.md").write_text(
            header(2048, folders={"procedures": 512, "memos": 4096, "watchlist": 3072}))
        growth = MemoryGrowth.read(TODAY)
        assert sizes(growth) == {"bank": [1.0, 2.0], "procedures": [None, 0.5], "memos": [None, 4.0],
                                 "watchlist": [None, 3.0]}
        assert growth.totals == [1.0, 9.5]

    def test_a_part_no_log_ever_recorded_has_no_layer(self, logs):
        (logs / "20260101_040000_aaaaaa_memory.md").write_text(header(1024))
        (logs / "20260102_040000_bbbbbb_memory.md").write_text(header(2048, folders={"memos": 1024}))
        assert [layer.key for layer in MemoryGrowth.read(TODAY).layers] == ["bank", "memos"]

    def test_the_header_the_curator_writes_is_the_one_read_back(self, memory, logs):
        from assistant.agents import LongTermMemoryCurator as curator_module
        for folder, text in ((Procedures.DIR, "p" * 1024), (Memos.DIR, "m" * 2048), (WatchList.WATCHLIST_DIR, "w" * 3072)):
            folder.mkdir()
            (folder / "one.md").write_text(text)
        with patch.object(curator_module, "MEMORY_LOG_DIR", logs):
            curator_module.LongTermMemoryCurator.save_debug_log("b" * 4096, {"new_memory_size": 4096})
        assert sizes(MemoryGrowth.read(TODAY)) == {"bank": [4.0], "procedures": [1.0], "memos": [2.0], "watchlist": [3.0]}

    def test_the_logs_are_read_once_and_again_only_when_a_night_is_added(self, logs):
        (logs / "20260101_040000_aaaaaa_memory.md").write_text(header(1024))
        with patch.object(MemoryGrowth, "_read_logs", wraps=MemoryGrowth._read_logs) as read_logs:
            MemoryGrowth.read(TODAY)
            assert MemoryGrowth.read(TODAY).days == [date(2026, 1, 1)]
            assert read_logs.call_count == 1, "a screen asks every few seconds: the headers are not read each time"
            (logs / "20260102_040000_bbbbbb_memory.md").write_text(header(2048))
            assert MemoryGrowth.read(TODAY).days == [date(2026, 1, 1), date(2026, 1, 2)]
            assert read_logs.call_count == 2


@pytest.mark.unit
class TestToday:
    def test_today_is_the_memory_as_it_stands_whatever_the_nights_log_said(self, memory, logs):
        (memory / "memos").mkdir()
        (memory / "bank.md").write_text("b" * 2048)
        (memory / "memos" / "trip.md").write_text("m" * 512)
        (memory / "memos" / "wine.md").write_text("m" * 512)
        (logs / f"{TODAY:%Y%m%d}_040000_aaaaaa_memory.md").write_text(header(9216, folders={"memos": 9216}))
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [TODAY]
        assert sizes(growth) == {"bank": [2.0], "procedures": [0.0], "memos": [1.0], "watchlist": [0.0]}

    def test_today_stands_after_the_nights_on_record(self, memory, logs):
        (logs / "20260309_040000_aaaaaa_memory.md").write_text(header(1024))
        (memory / "bank.md").write_text("b" * 3072)
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [date(2026, 3, 9), TODAY]
        assert sizes(growth)["bank"] == [1.0, 3.0]
        assert sizes(growth)["memos"] == [None, 0.0], "the folders are measured today though the night's log had none"

    def test_without_a_bank_there_is_no_today_and_no_word(self, logs):
        (logs / "20260309_040000_aaaaaa_memory.md").write_text(header(1024))
        growth = MemoryGrowth.read(TODAY)
        assert growth.days == [date(2026, 3, 9)]
        assert growth.words == 0

    def test_the_words_are_the_live_banks_and_a_markdown_marker_is_none(self, memory):
        (memory / "bank.md").write_text("# Long-term memory bank\n\n---\n- Marcus likes  tea\n- Charlotte plays piano\n")
        assert MemoryGrowth.read(TODAY).words == 9


@pytest.mark.unit
class TestTheAxis:
    @pytest.mark.parametrize("peak_kb, ceiling", [(4, 10), (10, 10), (21, 25), (26, 50), (120, 200), (209, 250), (251, 500)])
    def test_the_ceiling_is_the_next_step_over_the_largest_day_and_never_under_ten_kb(self, logs, peak_kb, ceiling):
        (logs / "20260101_040000_aaaaaa_memory.md").write_text(header(1024))
        (logs / "20260102_040000_bbbbbb_memory.md").write_text(header(peak_kb * 1024 - 2048, folders={"memos": 2048}))
        assert MemoryGrowth.read(TODAY).ceiling == ceiling

    def test_a_memory_with_no_day_keeps_the_floor(self):
        assert MemoryGrowth.read(TODAY).ceiling == MemoryGrowth.MIN_CEILING_KB


@pytest.mark.unit
class TestWhatAScreenReads:
    def test_the_fields_of_the_chart_are_a_contract_with_the_apps(self, memory, logs):
        (logs / "20260308_040000_aaaaaa_memory.md").write_text(header(1024))
        (logs / "20260309_040000_bbbbbb_memory.md").write_text(header(2100, folders={"procedures": 512, "memos": 4096}))
        (memory / "bank.md").write_text("b" * 3072)
        wire = MemoryGrowth.read(TODAY).wire()
        assert set(wire) == {"total", "ceiling", "days", "layers"}
        assert wire["days"] == ["2026-03-08", "2026-03-09", "2026-03-10"]
        assert wire["ceiling"] == 10.0
        assert "3" in wire["total"] and "KB" in wire["total"]
        assert all(set(layer) == {"key", "name", "sizes"} for layer in wire["layers"])
        assert [layer["key"] for layer in wire["layers"]] == ["bank", "procedures", "memos", "watchlist"]
        by_key = {layer["key"]: layer["sizes"] for layer in wire["layers"]}
        assert by_key == {"bank": [1.0, 2.1, 3.0], "procedures": [None, 0.5, 0.0], "memos": [None, 4.0, 0.0],
                          "watchlist": [None, None, 0.0]}

    def test_the_latest_size_of_a_part_is_its_newest_day_and_nothing_for_a_part_without_a_layer(self, logs):
        (logs / "20260308_040000_aaaaaa_memory.md").write_text(header(1024, folders={"memos": 2048}))
        (logs / "20260309_040000_bbbbbb_memory.md").write_text(header(3072, folders={"memos": 4096}))
        growth = MemoryGrowth.read(TODAY)
        assert (growth.latest("bank"), growth.latest("memos"), growth.latest("procedures")) == (3.0, 4.0, 0.0)
        assert growth.totals[-1] == 7.0 and "7" in growth.total

    def test_the_consoles_monitor_hands_its_tab_the_same_reading(self, memory, logs):
        (logs / "20260309_040000_aaaaaa_memory.md").write_text(header(1024))
        tab = SimpleNamespace()
        MemoryLogMonitor(tab)._scan()
        assert tab.memory_growth.days == [date(2026, 3, 9)]
        assert sizes(tab.memory_growth) == {"bank": [1.0]}
