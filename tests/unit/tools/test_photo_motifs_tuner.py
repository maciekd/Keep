"""What the motif tuner's page is told (`tools/photo_motifs_tuner`), over invented photos and prints."""
import importlib.util
import json
from dataclasses import asdict

import numpy as np
import pytest

from common.Paths import REPO_DIR
from integrations.photos.PhotoMotifs import MotifRule

spec = importlib.util.spec_from_file_location(
    "photo_motifs_tuner", REPO_DIR / "tools" / "photo_motifs_tuner" / "photo_motifs_tuner.py")
tuner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuner)

STRICT, LOOSE = (MotifRule(max_distance=limit, max_gap=600, closeness=0) for limit in (0.1, 0.5))


@pytest.fixture
def library():
    """Photos 1 and 2 are all but the same, 3 is a little off them, 4 is something else."""
    photos = [{"id": n, "asset_guid": f"GUID/{n}", "creation_date": 1_790_000_000.0 + n, "persons": "", "is_video": 0,
               "pretty_score": pretty, "family_importance_score": 100 - pretty}
              for n, pretty in ((1, 50), (2, 80), (3, 90), (4, 20))]
    prints = {n: np.array([np.cos(a), np.sin(a)], dtype=np.float32) for n, a in ((1, 0), (2, 0.02), (3, 0.3), (4, 1.5))}
    return tuner.Library(photos, prints, {})


@pytest.mark.unit
class TestTheLibrary:
    def test_the_tiles_in_each_order(self, library):
        assert library.tiles(LOOSE, "pretty") == [[3, 2, 1], [4]]
        assert library.tiles(LOOSE, "family") == [[4], [1, 2, 3]]
        assert library.tiles(STRICT, "new") == [[4], [3], [2, 1]]

    def test_a_change_is_the_groups_that_hang_together_and_the_pairs_that_tell(self, library):
        [change] = library.changes(STRICT, LOOSE, "pretty")
        assert [group["ids"] for group in change["before"]] == [[2, 1], [3]]
        assert [group["size"] for group in change["now"]] == [3] and change["merged"]
        assert [set(pair) for pair in change["together"]] == [{2, 3}] and change["apart"] == []
        [back] = library.changes(LOOSE, STRICT, "pretty")
        assert [set(pair) for pair in back["apart"]] == [{2, 3}] and not back["merged"]

    def test_a_rule_against_itself_changes_nothing(self, library):
        assert library.changes(LOOSE, LOOSE, "new") == []


@pytest.mark.unit
class TestTheMarks:
    def test_a_rule_is_right_when_every_pair_is(self, library, tmp_path):
        marks = tuner.Marks(tmp_path / "marks.json", library)
        marks.add([[1, 2], [2, 3]], [[3, 4]])
        marks.add([], [[1, 3]])
        assert [mark["right"] for mark in marks.judged(LOOSE)] == [False, True]
        assert marks.judged(LOOSE)[0]["apart"] == [[1, 3]], "the wrong ones first"
        assert sum(mark["right"] for mark in marks.judged(STRICT)) == 1

    def test_they_are_there_the_next_time_and_outlive_a_photo(self, library, tmp_path):
        marks = tuner.Marks(tmp_path / "marks.json", library)
        marks.add([[1, 2]], [])
        marks.add([[3, 4]], [])
        fewer = tuner.Library([p for p in library.photos if p["id"] != 4], library.prints, {})
        [left] = tuner.Marks(tmp_path / "marks.json", fewer).judged(LOOSE)
        assert left["together"] == [[1, 2]] and left["right"]
        marks.remove(left["at"])
        assert [mark["together"] for mark in marks.judged(LOOSE)] == [[[3, 4]]]


@pytest.mark.unit
def test_the_page_gets_the_score_of_both_rules(library, tmp_path):
    page = tuner.Tuner(library, tuner.Marks(tmp_path / "marks.json", library))
    page.mark({"together": [[2, 3]]})
    answer = page.group({"rule": asdict(LOOSE), "baseline": asdict(STRICT), "order": "pretty"})
    assert (answer["right"], answer["right_before"], answer["total"], answer["changed"]) == (1, 0, 2, 1)
    json.dumps(answer)
