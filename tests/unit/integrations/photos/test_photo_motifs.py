"""Finding the takes of one motif (`PhotoMotifs`), over invented prints: Vision is never asked."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from common.FloxyDatabase import FloxyDatabase
from integrations.photos import PhotoMotifs as module
from integrations.photos.PhotoMotifs import MotifRule, PhotoMotifs

NOON = 1_790_000_000.0
RULE = MotifRule()


def at_angle(radians) -> np.ndarray:
    """A print of length 1; two of them are about as far apart as their angles, in radians."""
    return np.array([np.cos(radians), np.sin(radians)], dtype=np.float32)


HARBOUR, KITCHEN = at_angle(0), at_angle(1.5)


@pytest.fixture
def database(tmp_path, monkeypatch):
    db = FloxyDatabase.__new__(FloxyDatabase)
    db.db_path, db.lock = str(tmp_path / "photos.db"), threading.Lock()
    db._init_database()
    monkeypatch.setattr(FloxyDatabase, "_instance", db)
    return db


class Roll:
    """Photos added to the index with the print each would have, and a count of the prints made."""

    def __init__(self, database, monkeypatch):
        self.database, self.prints, self.made = database, {}, []
        monkeypatch.setattr(module, "feature_print", self._print)
        self.motifs = PhotoMotifs(lambda guids: {guid: guid for guid in guids if guid in self.prints})

    def _print(self, guid):
        self.made.append(guid)
        return self.prints[guid]

    def add(self, name, seconds, own=None, kind="photo") -> int:
        if own is not None:
            self.prints[name] = own
        return self.database.store_photo(
            asset_guid=name, creation_date=NOON + seconds, latitude=None, longitude=None, location_text="", albums="",
            persons="", photo_type=kind, short_description=name, detailed_description="", pretty_score=50,
            family_importance_score=50, indexed_at=NOON, duration_seconds=9.0 if kind == "video" else None)

    def found(self) -> set[tuple]:
        """The motifs in the table, each as the names of its photos."""
        motifs = {}
        for photo in self.database.get_photos_by_time():
            motifs.setdefault(photo["motif"], []).append(photo["asset_guid"])
        return {tuple(names) for names in motifs.values()}


@pytest.fixture
def roll(database, monkeypatch):
    return Roll(database, monkeypatch)


@pytest.mark.unit
class TestWhatIsOneMotif:
    def test_alike_and_close_in_time(self, roll):
        roll.add("harbour 1", 0, HARBOUR)
        roll.add("kitchen", 5, KITCHEN)
        roll.add("harbour 2", 10, HARBOUR)
        roll.motifs.catch_up()
        assert roll.found() == {("harbour 1", "harbour 2"), ("kitchen",)}

    def test_the_same_picture_taken_later_is_another_motif(self, roll):
        roll.add("harbour", 0, HARBOUR)
        roll.add("kitchen", RULE.max_gap - 10, KITCHEN)      # keeps the session going
        roll.add("harbour again", RULE.max_gap + 1, HARBOUR)
        roll.motifs.catch_up()
        assert roll.found() == {("harbour",), ("kitchen",), ("harbour again",)}

    def test_a_slow_pan_is_not_one_motif(self, roll):
        """Each picture is well within reach of the one before it, the last far from the first."""
        for n in range(8):
            roll.add(f"pan {n}", n, at_angle(n * RULE.max_distance * 0.6))
        roll.motifs.catch_up()
        assert 1 < len(roll.found()) < 8

    def test_a_video_and_a_photo_without_a_thumbnail_stand_alone(self, roll):
        roll.add("harbour", 0, HARBOUR)
        roll.add("waves", 1, HARBOUR, kind="video")
        roll.add("no thumbnail", 2)
        roll.motifs.catch_up()
        assert roll.found() == {("harbour",), ("waves",), ("no thumbnail",)}

    def test_a_session_with_no_print_at_all(self, roll):
        roll.add("one", 0)
        roll.add("two", 1)
        roll.motifs.catch_up()
        assert roll.found() == {("one",), ("two",)}


@pytest.mark.unit
class TestCatchingUp:
    def test_a_new_take_joins_and_the_motif_keeps_its_id(self, roll):
        first = roll.add("harbour 1", 10, HARBOUR)
        roll.motifs.catch_up()
        earlier = roll.add("harbour 0", 0, HARBOUR)      # indexed later, taken before
        roll.motifs.catch_up()
        assert roll.database.get_motif_sizes([first, earlier]) == {first: (first, 2), earlier: (first, 2)}

    def test_only_what_is_new_is_looked_at(self, roll):
        roll.add("harbour 1", 0, HARBOUR)
        roll.add("long ago", -90_000, KITCHEN)
        roll.motifs.catch_up()
        roll.motifs.catch_up()
        roll.add("harbour 2", 5, HARBOUR)
        roll.motifs.catch_up()
        assert sorted(roll.made) == ["harbour 1", "harbour 2", "long ago"]

    def test_a_large_library_is_taken_in_shares_the_newest_first(self, roll, monkeypatch):
        monkeypatch.setattr(module, "PHOTOS_PER_RUN", 2)
        for day in range(3):
            roll.add(f"day {day}", day * 86400, HARBOUR)
        assert roll.motifs.catch_up() == 1
        assert sorted(roll.made) == ["day 1", "day 2"]
        assert roll.motifs.catch_up() == 0 == roll.database.count_photos_without_motif()

    def test_a_session_larger_than_the_prints_kept_is_still_grouped_whole(self, roll, monkeypatch):
        monkeypatch.setattr(module, "PRINTS_KEPT", 2)
        for take in range(4):
            roll.add(f"harbour {take}", take, HARBOUR)
        roll.add("kitchen", 5, KITCHEN)
        roll.motifs.catch_up()
        assert roll.found() == {("harbour 0", "harbour 1", "harbour 2", "harbour 3"), ("kitchen",)}
        assert len(roll.motifs._prints) == 2

    def test_the_thread_goes_on_while_there_is_more_and_rests_after_a_failure(self, roll, monkeypatch):
        """Its body run here, over a clock that only writes down how long it was told to wait."""
        answers, waits = [3, 0, ImportError("no Vision here"), 0], []

        def catch_up():
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(roll.motifs, "catch_up", catch_up)

        def wait(seconds):
            waits.append(seconds)
            return not answers
        roll.motifs._run(SimpleNamespace(wait=wait))
        first, more, done, failed, _ = waits
        assert first == 0 and more < done < failed

    def test_a_deleted_photo_leaves_its_motif(self, roll):
        first, second = roll.add("harbour 1", 0, HARBOUR), roll.add("harbour 2", 1, HARBOUR)
        roll.motifs.catch_up()
        roll.database.delete_photos(["harbour 1"])
        [left] = roll.database.get_motif_photos(second, "pretty_score")
        assert (left["id"], left["alike"]) == (second, 1)
        assert roll.database.get_motif_sizes([first]) == {}


@pytest.mark.unit
class TestTheRule:
    @staticmethod
    def one_motif(angle, seconds, **rule) -> bool:
        session = [{"id": 1, "creation_date": NOON}, {"id": 2, "creation_date": NOON + seconds}]
        return len(PhotoMotifs.group(session, {1: at_angle(0), 2: at_angle(angle)}, MotifRule(**rule))) == 1

    def test_seconds_apart_may_differ_more_and_minutes_apart_less(self):
        plain = dict(max_distance=0.5, max_gap=600, closeness=0)
        timed = plain | dict(closeness=0.1)
        assert not self.one_motif(0.55, 1, **plain) and self.one_motif(0.55, 1, **timed)
        assert self.one_motif(0.45, 590, **plain) and not self.one_motif(0.45, 590, **timed)

    def test_the_longest_pause(self):
        assert not self.one_motif(0.01, 61, max_gap=60) and self.one_motif(0.01, 61, max_gap=3600)
