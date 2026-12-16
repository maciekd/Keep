"""When a procedure or a memo was last used: its load command stamps it and a write counts, the curator's reading does not."""
from datetime import datetime, timedelta

import pytest

from assistant.Memos import Memos
from assistant.Procedures import Procedures
from tests.unit.assistant.memory_fakes import last_use

BODY = "open the cart\nclick Pay"
LONG_AGO = datetime(2026, 1, 2, 3, 4, 5)


@pytest.fixture(autouse=True)
def stores(tmp_path, monkeypatch):
    for cls, folder in ((Procedures, "procedures"), (Memos, "memos")):
        monkeypatch.setattr(cls, "DIR", tmp_path / folder)
        monkeypatch.setattr(cls, "LOG_DIR", tmp_path / "log" / folder)
        monkeypatch.setattr(cls, "USED_FILE", tmp_path / "cache" / f"{folder}_used.json")


def long_unused(cls):
    """Every file of `cls` written long ago and never loaded."""
    last_use(cls, written={name: timedelta(0) for name in cls.names()}, now=LONG_AGO)


def recent(moment: datetime) -> bool:
    return moment > LONG_AGO + timedelta(days=1)


@pytest.mark.unit
class TestLastUsed:
    def test_a_file_never_loaded_was_last_used_when_it_was_written(self):
        Procedures.save("shop", "paying", BODY)
        long_unused(Procedures)
        assert Procedures.last_used() == {"shop": LONG_AGO}

    def test_the_load_command_stamps_each_file_it_found(self):
        Procedures.save("shop", "paying", BODY)
        Procedures.save("courier", "rebooking", BODY)
        long_unused(Procedures)
        Procedures.load_all(["Shop", "no-such-thing"])
        used = Procedures.last_used()
        assert set(used) == {"shop", "courier"}
        assert recent(used["shop"]) and not recent(used["courier"])

    def test_a_write_after_the_last_load_is_the_last_use(self):
        Memos.save("trip", "the trip", "flight at 07:10")
        last_use(Memos, loaded={"trip": timedelta(0)}, now=LONG_AGO)
        assert Memos.last_used() == {"trip": LONG_AGO}
        Memos.save("trip", "the trip", "flight at 08:20")
        assert recent(Memos.last_used()["trip"])

    def test_a_later_load_moves_the_stamp_and_keeps_the_others(self):
        Memos.save("wine-list", "choosing wine", "Barolo")
        Memos.save("trip", "the trip", "flight at 07:10")
        last_use(Memos, loaded={"wine-list": timedelta(0), "trip": timedelta(0)}, now=LONG_AGO)
        Memos.load_all(["trip"])
        used = Memos.last_used()
        assert used["wine-list"] == LONG_AGO and recent(used["trip"])

    def test_the_curators_reading_is_not_a_use(self):
        Procedures.save("shop", "paying", BODY)
        long_unused(Procedures)
        Procedures.load("shop")
        assert Procedures.last_used() == {"shop": LONG_AGO}

    def test_procedures_and_memos_keep_separate_records(self):
        Procedures.save("shop", "paying", BODY)
        Memos.save("shop", "the shop's hours", "9–17")
        long_unused(Procedures)
        long_unused(Memos)
        Memos.load_all(["shop"])
        assert not recent(Procedures.last_used()["shop"]) and recent(Memos.last_used()["shop"])

    def test_a_deleted_file_takes_its_record_with_it(self):
        Procedures.save("shop", "paying", BODY)
        Procedures.load_all(["shop"])
        Procedures.delete("shop")
        assert Procedures.last_used() == {} and "shop" not in Procedures.USED_FILE.read_text()

    def test_an_unreadable_record_leaves_the_writes_and_is_rewritten_on_the_next_load(self):
        Procedures.save("shop", "paying", BODY)
        long_unused(Procedures)
        Procedures.USED_FILE.write_text("{not json")
        assert Procedures.last_used() == {"shop": LONG_AGO}
        Procedures.load_all(["shop"])
        assert recent(Procedures.last_used()["shop"])
