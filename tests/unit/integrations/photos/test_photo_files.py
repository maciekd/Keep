"""The files behind the indexed photos (`PhotoFiles`), over an invented library in a temp folder."""
import io
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from PIL import Image

from common.FloxyDatabase import FloxyDatabase
from integrations.photos import ICloudPhotoDownloader as downloader_module
from integrations.photos import PhotoFiles as module
from integrations.photos.PhotoFiles import PhotoFiles
from integrations.photos.PhotoProcessor import PhotoProcessor
from tests.unit.waiting import FAILURE_BOUND, wait_until

UUID = "B1A2-HARBOUR"
MP4 = b"mp4 bytes"


def jpeg(width, height) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), "navy").save(out, format="JPEG")
    return out.getvalue()


class Library:
    """An invented Photos library with one asset, and a count of what had to be exported."""

    def __init__(self, root):
        self.root = root
        self.database = root / "database" / "Photos.sqlite"
        self.database.parent.mkdir(parents=True)
        with sqlite3.connect(self.database) as conn:
            conn.execute("CREATE TABLE ZASSET (ZUUID, ZFILENAME, ZDIRECTORY, ZKIND, ZCLOUDASSETGUID, ZLIBRARYSCOPE, "
                         "ZHIDDEN, ZTRASHEDSTATE, ZMASTER, ZADJUSTMENTTIMESTAMP, ZFAVORITE)")
            conn.execute("CREATE TABLE ZCLOUDMASTER (Z_PK, ZCLOUDMASTERGUID)")
            conn.execute("INSERT INTO ZCLOUDMASTER VALUES (7, 'MASTER/1')")
            conn.execute("INSERT INTO ZASSET VALUES (?, 'harbour.heic', 'B', 0, 'GUID/1', 0, 0, 0, 7, NULL, 0)", (UUID,))
        self.still, self.clip, self.poster = jpeg(1024, 768), (MP4, "video/mp4"), jpeg(320, 240)
        self.exports = []

    def change(self, what):
        with sqlite3.connect(self.database) as conn:
            conn.execute(f"UPDATE ZASSET SET {what}")

    def put(self, path, data=b"library jpeg"):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    # What PhotoProcessor and the iCloud downloader stand for here
    def _get_image_bytes(self, directory, filename, **cloud):
        self.exports.append("still")
        return self.still

    def download_video_bytes(self, record_name, library_scope, max_bytes, cloud_asset_guid):
        self.exports.append(f"clip of {record_name}")
        if isinstance(self.clip, Exception):
            raise self.clip
        return self.clip

    def download_video_poster(self, record_name, library_scope, cloud_asset_guid):
        self.exports.append("poster")
        return self.poster


@pytest.fixture
def library(tmp_path, monkeypatch):
    library = Library(tmp_path / "Invented.photoslibrary")
    monkeypatch.setattr(module, "PHOTOS_SQLITE_PATH", str(library.database))
    monkeypatch.setattr(module, "PHOTOS_ORIGINALS_DIR", str(library.root / "originals"))
    monkeypatch.setattr(module, "LIBRARY_DIR", library.root)
    monkeypatch.setattr(PhotoProcessor, "_get_image_bytes", library._get_image_bytes)
    monkeypatch.setattr(downloader_module.ICloudPhotoDownloader, "get_instance", lambda: library)
    monkeypatch.setattr(FloxyDatabase, "_instance", SimpleNamespace(
        get_photo_by_id=lambda photo_id: {"asset_guid": f"GUID/{photo_id}"} if photo_id < 10 else None))
    return library


@pytest.fixture
def files(library, tmp_path):
    return PhotoFiles(tmp_path / "exports")


@pytest.mark.unit
class TestTheLibrarysOwnFiles:
    """The paths are a contract with the Photos app's library."""

    def test_the_thumbnail(self, library, files):
        own = library.put(f"resources/derivatives/masters/B/{UUID}_4_5005_c.jpeg")
        assert files.thumbnail(1) == own and library.exports == []

    def test_the_larger_picture(self, library, files):
        own = library.put(f"resources/derivatives/B/{UUID}_1_105_c.jpeg")
        assert files.picture(1) == own and library.exports == []


@pytest.mark.unit
def test_the_favorites_are_the_librarys_of_this_moment(library, files):
    assert files.favorites() == set()
    library.change("ZFAVORITE = 1")
    assert files.favorites() == {"GUID/1"}
    library.database.unlink()
    assert files.favorites() == set()


@pytest.mark.unit
class TestExports:
    def test_a_photo_without_a_thumbnail_gets_one_made_of_its_picture(self, library, files):
        with Image.open(files.thumbnail(1)) as small:
            assert small.size == (640, 480)
        assert files.picture(1).read_bytes() == library.still
        assert library.exports == ["still"], "the picture is kept on the way"

    def test_a_video_without_a_thumbnail_gets_its_poster_frame(self, library, files):
        library.change("ZKIND = 1")
        with Image.open(files.thumbnail(1)) as small:
            assert small.size == (320, 240)
        assert library.exports == ["poster"]

    def test_a_clip_is_fetched_once_for_all_its_ranges(self, library, files):
        library.change("ZKIND = 1")
        first = files.video(1)
        assert files.video(1) == first and first.read_bytes() == MP4 and first.suffix == ".mp4"
        assert library.exports == ["clip of MASTER/1"]

    def test_one_edited_since_is_exported_anew(self, library, files):
        as_taken = files.picture(1)
        library.still = jpeg(600, 600)
        library.change("ZADJUSTMENTTIMESTAMP = 814123970.03")
        edited = files.picture(1)
        assert edited != as_taken and edited.read_bytes() == library.still
        library.change("ZADJUSTMENTTIMESTAMP = NULL")
        assert files.picture(1) == as_taken, "the edit was taken back"

    def test_requests_that_come_together_make_one_export(self, library, files, monkeypatch):
        asked, go = [], threading.Event()
        lookup = files._asset

        def counted(photo_id):
            asked.append(photo_id)
            return lookup(photo_id)

        def slow(*args, **kwargs):
            library.exports.append("still")
            assert go.wait(FAILURE_BOUND)
            return library.still
        monkeypatch.setattr(files, "_asset", counted)
        monkeypatch.setattr(PhotoProcessor, "_get_image_bytes", slow)
        with ThreadPoolExecutor(3) as pool:
            answers = [pool.submit(files.picture, 1) for _ in range(3)]
            assert wait_until(lambda: len(asked) == 3 and library.exports)
            go.set()
            assert len({answer.result(FAILURE_BOUND) for answer in answers}) == 1
        assert library.exports == ["still"]

    def test_one_that_failed_is_left_alone_for_a_while(self, library, files, monkeypatch):
        clock = SimpleNamespace(now=1000.0)
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now, time_ns=lambda: 1))
        still, library.still = library.still, None
        assert files.picture(1) is None and files.picture(1) is None
        assert library.exports == ["still"]
        library.still = still
        clock.now += module.RETRY_SECONDS + 1
        assert files.picture(1).read_bytes() == still

    def test_the_ones_used_longest_ago_go_first(self, library, tmp_path):
        library.still = b"x" * 100
        files = PhotoFiles(tmp_path / "exports", max_bytes=250)
        made = {}
        for n, name in enumerate(("A", "B", "C")):
            if name == "C":
                files.picture(1)        # the library still stands at B: used again
                library.change("ZUUID = 'A'")
                os.utime(made["A"], ns=(50, 50))
            library.change(f"ZUUID = '{name}'")
            made[name] = files.picture(1)
        assert [name for name, path in made.items() if path.exists()] == ["B", "C"]


@pytest.mark.unit
class TestWhatCannotBeHad:
    def test_one_the_index_does_not_know(self, library, files):
        assert files.thumbnail(10) is None and files.picture(10) is None and files.video(10) is None

    def test_a_still_has_no_clip(self, library, files):
        assert files.video(1) is None and library.exports == []

    def test_one_the_library_no_longer_has(self, library, files):
        assert files.thumbnail(2) is None and files.picture(2) is None
        assert library.exports == []

    @pytest.mark.parametrize("since", ["ZHIDDEN = 1", "ZTRASHEDSTATE = 1"])
    def test_one_hidden_or_deleted_since_is_not_handed_out_though_it_is_still_there(self, library, files, since):
        library.put(f"resources/derivatives/masters/B/{UUID}_4_5005_c.jpeg")
        assert files.thumbnail(1) and files.picture(1)
        library.change(since)
        assert files.thumbnail(1) is None and files.picture(1) is None

    def test_a_clip_icloud_does_not_give_is_the_original_when_it_is_on_the_mac(self, library, files, monkeypatch, bsd_lstat):
        library.change("ZKIND = 1, ZFILENAME = 'waves.mov'")
        library.clip = downloader_module.PhotoNotInCloudError()
        assert files.video(1) is None
        original = library.put("originals/B/waves.mov", b"x" * 5000)
        assert files.video(1) == original
        monkeypatch.setattr(module, "VIDEO_MAX_BYTES", 4000)
        assert files.video(1) is None

    def test_an_edited_clip_icloud_does_not_give_is_never_the_one_as_taken(self, library, files, bsd_lstat):
        library.change("ZKIND = 1, ZFILENAME = 'waves.mov', ZADJUSTMENTTIMESTAMP = 814123970.03")
        library.clip = downloader_module.PhotoNotInCloudError()
        library.put("originals/B/waves.mov", b"x" * 5000)
        assert files.video(1) is None
