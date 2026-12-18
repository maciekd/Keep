"""The Photos tab's lists (`assistant.PhotosView`): browsing and searching in each order and range,
the pages, and what the tab says where there is nothing to show."""
import threading
from types import SimpleNamespace

import pytest

from assistant import PhotosView as view_module
from assistant.integration.Integration import Integration, IntegrationState
from assistant.integration.IntegrationMonitor import IntegrationMonitor
from assistant.integration.PhotoLibrary import PhotoLibrary
from assistant.PhotosView import PhotosView
from common import Platform
from common.FloxyDatabase import FloxyDatabase

NOW = 1_790_000_000.0
DAY = 86400


class Album(Integration, PhotoLibrary):
    """A photo library that says which of its files it was asked for."""
    is_on = True
    hearts = ()
    mac_only = True
    name = "Album"
    config_keys = []

    @classmethod
    def enabled(cls, config_manager):
        return cls.is_on

    def check_health(self):
        return True

    def favorites(self):
        return {f"GUID/{name}" for name in self.hearts}

    def thumbnail(self, photo_id):
        return f"thumbnail {photo_id}"

    def picture(self, photo_id):
        return f"picture {photo_id}"

    def video(self, photo_id):
        return f"video {photo_id}"


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    db = FloxyDatabase.__new__(FloxyDatabase)
    db.db_path, db.lock = str(tmp_path / "photos.db"), threading.Lock()
    db._init_database()
    monkeypatch.setattr(FloxyDatabase, "_instance", db)
    monkeypatch.setattr(view_module, "time", SimpleNamespace(time=lambda: NOW))
    return db


@pytest.fixture
def monitor(monkeypatch):
    monkeypatch.setattr(Platform, "current", lambda: Platform.MAC)
    monkeypatch.setattr(Album, "is_on", True)
    IntegrationMonitor.reset_instance()
    Album.reset_instance()
    yield IntegrationMonitor.get_instance()
    IntegrationMonitor.reset_instance()
    Album.reset_instance()


@pytest.fixture
def library(monitor):
    return monitor.register_class(Album)


def add(database, name, days_ago, pretty=50, family=50, text="", kind="photo", seconds=None) -> int:
    return database.store_photo(
        asset_guid=f"GUID/{name}", creation_date=NOW - days_ago * DAY, latitude=None, longitude=None, location_text="",
        albums="", persons="", photo_type=kind, short_description=name, detailed_description=text, pretty_score=pretty,
        family_importance_score=family, indexed_at=NOW, duration_seconds=seconds)


def names(page) -> list[str]:
    return [photo["caption"] for photo in page["photos"]]


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestBrowsing:
    def test_each_order(self, database):
        add(database, "harbour", 3, pretty=90, family=10)
        add(database, "birthday", 2, pretty=20, family=95)
        add(database, "fence", 1, pretty=40, family=5)
        assert names(PhotosView().page(order="new")) == ["fence", "birthday", "harbour"]
        assert names(PhotosView().page(order="pretty")) == ["harbour", "fence", "birthday"]
        assert names(PhotosView().page(order="family")) == ["birthday", "harbour", "fence"]

    def test_new_is_when_it_was_taken_and_not_when_it_was_indexed(self, database):
        add(database, "yesterday", 1)
        add(database, "an old one indexed last", 4000)
        assert names(PhotosView().page()) == ["yesterday", "an old one indexed last"]

    def test_a_tie_on_a_score_goes_to_the_newest(self, database):
        for name, days in (("older", 9), ("newest", 1), ("middle", 5)):
            add(database, name, days, pretty=70)
        assert names(PhotosView().page(order="pretty")) == ["newest", "middle", "older"]

    def test_each_range(self, database):
        for name, days in (("days", 6), ("weeks", 8), ("months", 31), ("years", 366)):
            add(database, name, days)
        found = {span: names(PhotosView().page(span=span)) for span in ("week", "month", "year", "all")}
        assert found == {"week": ["days"], "month": ["days", "weeks"], "year": ["days", "weeks", "months"],
                         "all": ["days", "weeks", "months", "years"]}

    def test_the_pages_hold_every_photo_once(self, database):
        for n in range(5):
            add(database, f"photo {n}", 1, pretty=70)     # the same moment and the same score
        seen, offset, pages = [], 0, 0
        while offset is not None:
            page = PhotosView().page(order="pretty", offset=offset, limit=2)
            seen, offset, pages = seen + names(page), page["next"], pages + 1
        assert sorted(seen) == [f"photo {n}" for n in range(5)] and pages == 3

    def test_a_full_last_page_has_no_next(self, database):
        add(database, "one", 1)
        add(database, "two", 2)
        assert PhotosView().page(limit=2)["next"] is None
        assert PhotosView().page(limit=1)["next"] == 1


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestTheTakesOfOneMotif:
    """Three pictures of the harbour, the last the prettiest but one, and a fence taken between them."""

    @pytest.fixture(autouse=True)
    def photos(self, database):
        self.first = add(database, "harbour 1", 3, pretty=90, family=10, text="boats")
        self.second = add(database, "harbour 2", 2, pretty=60, family=80, text="boats boats boats")
        self.fence = add(database, "fence", 1.5, pretty=70, family=20)
        self.last = add(database, "harbour 3", 1, pretty=70, family=30, text="boats")
        database.set_photo_motifs({photo: self.first for photo in (self.first, self.second, self.last)})

    def test_are_one_entry_with_their_number(self):
        for order, cover in (("pretty", "harbour 1"), ("family", "harbour 2")):
            page = PhotosView().page(order=order)
            assert [(photo["caption"], photo["alike"]) for photo in page["photos"]] == [(cover, 3), ("fence", 1)]

    def test_new_shows_the_prettiest_where_the_latest_stands(self):
        assert names(PhotosView().page(order="new")) == ["harbour 1", "fence"]

    def test_a_page_counts_entries(self):
        page = PhotosView().page(order="pretty", limit=1)
        assert (names(page), page["next"]) == (["harbour 1"], 1)
        assert names(PhotosView().page(order="pretty", limit=1, offset=1)) == ["fence"]

    def test_a_motif_is_in_the_range_its_latest_take_is_in(self, database):
        old = add(database, "old 1", 7.001, pretty=99)
        database.set_photo_motifs({old: old, add(database, "old 2", 6.999): old})
        assert names(PhotosView().page(order="pretty", span="week")) == ["old 1", "harbour 1", "fence"]

    def test_a_question_finds_the_motif_once_by_its_best_match(self):
        page = PhotosView().page("boats")
        assert [(photo["caption"], photo["alike"]) for photo in page["photos"]] == [("harbour 2", 3)]

    def test_all_of_them_best_first(self):
        captions = lambda photo, order: [take["caption"] for take in PhotosView().alike(photo, order)]
        assert captions(self.last, "pretty") == captions(self.last, "new") == ["harbour 1", "harbour 3", "harbour 2"]
        assert captions(self.last, "family") == ["harbour 2", "harbour 3", "harbour 1"]
        assert captions(self.fence, "pretty") == ["fence"]
        assert captions(self.last + 100, "pretty") == []

    def test_a_favorite_stands_for_them_whatever_the_scores_say(self, monkeypatch):
        monkeypatch.setattr(Album, "hearts", ("harbour 3",))
        for order in ("new", "pretty", "family"):
            page = PhotosView().page(order=order)
            assert [(photo["caption"], photo["favorite"]) for photo in page["photos"]] == [
                ("harbour 3", True), ("fence", False)], order
        takes = PhotosView().alike(self.first, "pretty")
        assert [(take["caption"], take["favorite"]) for take in takes] == [
            ("harbour 3", True), ("harbour 1", False), ("harbour 2", False)]

    def test_of_several_favorites_it_is_the_best(self, monkeypatch):
        monkeypatch.setattr(Album, "hearts", ("harbour 2", "harbour 3"))
        assert names(PhotosView().page(order="pretty")) == ["harbour 3", "fence"]
        assert names(PhotosView().page(order="family")) == ["harbour 2", "fence"]

    def test_a_favorite_keeps_the_motifs_place(self, monkeypatch):
        """The motif is first by its prettiest take, though the favorite is less pretty than the fence."""
        monkeypatch.setattr(Album, "hearts", ("harbour 2",))
        assert names(PhotosView().page(order="pretty")) == ["harbour 2", "fence"]

    def test_a_question_shows_a_favorite_only_if_it_is_found(self, database, monkeypatch):
        monkeypatch.setattr(Album, "hearts", ("harbour 1", "harbour 4"))
        database.set_photo_motifs({add(database, "harbour 4", 0.5): self.first})     # no boats on it
        assert names(PhotosView().page("boats")) == ["harbour 1"]


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestAQuestion:
    def test_each_order(self, database):
        add(database, "strong", 30, pretty=10, family=20, text="kayak kayak kayak")
        add(database, "weak", 1, pretty=15, family=90, text="a kayak far behind a long row of other boats and people")
        add(database, "other", 2, pretty=99, family=99, text="a bicycle")
        assert names(PhotosView().page("kayak")) == ["weak", "strong"], "the matches, newest first"
        # the search adds the match, 0 to 100, to the score
        assert names(PhotosView().page("kayak", order="pretty")) == ["strong", "weak"]

    def test_best_puts_a_strong_match_before_a_prettier_and_newer_weak_one(self, database):
        add(database, "weak", 1, pretty=99, family=99, text="a kayak far behind a long row of other boats and people")
        add(database, "strong", 30, pretty=10, family=10, text="kayak kayak kayak")
        assert names(PhotosView().page("kayak", order="best")) == ["strong", "weak"]

    def test_photos_with_only_some_of_the_words_are_left_out_where_one_has_them_all(self, database):
        add(database, "both", 30, text="a red kayak")
        add(database, "kayak", 1, pretty=99, family=99, text="kayak kayak")
        add(database, "red", 2, pretty=99, family=99, text="red red")
        for order in ("best", "new", "pretty", "family"):
            assert names(PhotosView().page("red kayak", order=order)) == ["both"], order
        assert names(PhotosView().page("red kayak", span="week")) == [], "it is not from this week"
        assert names(PhotosView().page("green kayak")) == ["kayak", "both"], "no photo has both words"

    def test_new_is_the_best_matches_by_date_and_not_the_latest_matches(self, database, monkeypatch):
        monkeypatch.setattr(view_module, "SEARCH_LIMIT", 2)
        add(database, "the kayak", 300, text="kayak kayak kayak")
        add(database, "a kayak", 200, text="kayak kayak")
        add(database, "hardly", 1, text="a kayak far behind a long row of other boats and people on the shore")
        assert names(PhotosView().page("kayak")) == ["a kayak", "the kayak"]

    def test_the_limit_counts_what_is_in_the_range(self, database, monkeypatch):
        monkeypatch.setattr(view_module, "SEARCH_LIMIT", 2)
        for n in range(4):
            add(database, f"old {n}", 100 + n, text="kayak kayak kayak")
        add(database, "this week", 2, text="a kayak far behind a long row of other boats")
        add(database, "this week too", 3, text="a kayak far behind a long row of other boats")
        assert names(PhotosView().page("kayak", span="week")) == ["this week", "this week too"]

    def test_it_is_one_page(self, database):
        for n in range(3):
            add(database, f"photo {n}", n, text="kayak")
        page = PhotosView().page("kayak", limit=1)
        assert len(page["photos"]) == 3 and page["next"] is None

    def test_nothing_found_is_not_nothing_indexed(self, database):
        add(database, "harbour", 1)
        page = PhotosView().page("kayak")
        assert (page["state"], page["photos"]) == ("ok", [])

    def test_blanks_are_no_question(self, database):
        add(database, "harbour", 1)
        assert names(PhotosView().page("   ")) == ["harbour"]

    @pytest.mark.parametrize("question", ["NOT", "kayak OR", "red AND kayak", 'a "kayak"', "kayak*", "kayak:"])
    def test_a_word_the_index_reads_as_its_own_is_a_word_like_any_other(self, database, question):
        add(database, "kayak", 1, text="a red kayak, and not a canoe")
        assert names(PhotosView().page(question)) == ["kayak"]

    def test_signs_beside_a_word_do_not_count_as_a_word_that_is_missing(self, database):
        add(database, "both", 2, text="a kayak and a paddle")
        add(database, "one", 1, text="a kayak")
        assert names(PhotosView().page("kayak & paddle !")) == ["both"]

    @pytest.mark.xfail(strict=True, reason="a question of signs alone becomes an empty FTS5 query: a syntax error, "
                                           "logged as an error at every such question")
    @pytest.mark.parametrize("question", ["-", "!!!", "🐶"])
    def test_a_question_of_signs_alone_finds_nothing_and_is_no_error(self, database, monkeypatch, question):
        errors = []
        monkeypatch.setattr("common.FloxyDatabase.error", errors.append)
        add(database, "harbour", 1)
        assert names(PhotosView().page(question)) == [] and errors == []

    @pytest.mark.xfail(strict=True, reason="a skipped photo's note (\"Skipped (too large)\") is in the search index, "
                                           "so its words find every photo the index passed over")
    def test_a_photo_the_index_passed_over_is_not_found_by_the_note_left_on_it(self, database):
        add(database, "a large dog", 1)
        database.store_photo(
            asset_guid="GUID/passed over", creation_date=NOW, latitude=None, longitude=None, location_text="",
            albums="", persons="", photo_type="skipped", short_description="Skipped (too large)",
            detailed_description="", pretty_score=0, family_importance_score=0, indexed_at=NOW)
        assert [photo["id"] for photo in PhotosView().page("large")["photos"]] == [1]


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestAPhoto:
    def test_a_video_has_its_length_and_a_photo_none(self, database):
        add(database, "waves", 1, kind="video, slo-mo", seconds=12.5)
        add(database, "harbour", 2)
        waves, harbour = PhotosView().page()["photos"]
        assert (waves["kind"], waves["seconds"], waves["at"]) == ("video", 12.5, NOW - DAY)
        assert (harbour["kind"], harbour["seconds"]) == ("photo", None)

    def test_one_the_index_passed_over_is_shown_without_its_note(self, database):
        clip = add(database, "Skipped (video too long)", 1, kind="skipped", seconds=900)
        [photo] = PhotosView().page()["photos"]
        assert (photo["id"], photo["kind"], photo["caption"]) == (clip, "video", "")

    def test_what_opens_is_the_clip_of_a_video_and_the_picture_of_a_photo(self, database):
        waves = add(database, "waves", 1, kind="video", seconds=12.5)
        harbour = add(database, "harbour", 2)
        view = PhotosView()
        assert view.file(waves) == f"video {waves}"
        assert view.file(harbour) == f"picture {harbour}"
        assert view.thumbnail(waves) == f"thumbnail {waves}"
        assert view.file(harbour + 100) is None


@pytest.mark.unit
class TestNothingToShow:
    def test_off(self, monitor, database, monkeypatch):
        monkeypatch.setattr(Album, "is_on", False)
        monitor.register_class(Album)
        photo = add(database, "indexed before it was turned off", 1)
        page = PhotosView().page(owner=True)
        assert page["state"] == "off" and page["ask"] and page["photos"] == []
        assert PhotosView().thumbnail(photo) is None and PhotosView().file(photo) is None
        assert PhotosView().alike(photo) == []

    def test_off_names_the_owner_to_everybody_else_and_has_no_question_for_them(self, monitor, monkeypatch):
        monkeypatch.setattr(Album, "is_on", False)
        monitor.register_class(Album)
        page = PhotosView().page(owner=False)
        assert page["ask"] is None and "Marcus" in page["text"]

    def test_a_server_that_is_no_mac(self, monitor, monkeypatch):
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        monitor.register_class(Album)
        page = PhotosView().page()
        assert (page["state"], page["ask"]) == ("mac_only", None) and "Mac" in page["text"]

    def test_on_with_nothing_indexed_yet(self, library):
        page = PhotosView().page()
        assert (page["state"], page["ask"], page["text"]) == ("empty", None, view_module.GOING_THROUGH)

    def test_nothing_indexed_because_the_integration_stands_still(self, library):
        library.state = IntegrationState.NOT_CONFIGURED
        page = PhotosView().page()
        assert (page["state"], page["text"]) == ("empty", view_module.HELD_UP)

    def test_what_is_indexed_is_shown_whatever_troubles_the_integration(self, library, database):
        library.state = IntegrationState.RATE_LIMITED
        add(database, "harbour", 1)
        page = PhotosView().page()
        assert (page["state"], page["text"], names(page)) == ("ok", None, ["harbour"])
