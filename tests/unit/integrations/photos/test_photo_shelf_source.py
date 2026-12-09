"""`photo#N` on the file shelf: the Photos integration answers for the ids `search_photos`
lists, over a fake library — no test here opens Photos, its database or iCloud."""
from contextlib import ExitStack
from unittest.mock import Mock, patch

import pytest

from assistant.FileShelf import KIND_IMAGE, KIND_VIDEO, FileShelf
from integrations.photos import PhotoShelfSource as source_module
from integrations.photos.ICloudPhotoDownloader import VideoTooLargeError
from integrations.photos.PhotoShelfSource import PhotoShelfSource, REUSE_SECONDS
from integrations.photos.PhotosCommands import PhotosCommands

DINNER = b"\xff\xd8\xff\xe0 dinner at the lake house"
CLIP = b"\x00\x00\x00\x18ftypmp42 Frances sings"


class FakeLibrary:
    """An indexed library: the index rows by photo id and the bytes behind each asset, with
    every export counted."""

    def __init__(self):
        self.rows: dict[int, dict] = {}
        self.stills: dict[str, bytes] = {}
        self.videos: dict[str, object] = {}
        self.exports = 0
        self.downloader = Mock()
        self.downloader.download_video_bytes.side_effect = self._video

    def still(self, photo_id: int, data: bytes, description: str = "") -> None:
        self.rows[photo_id] = {"asset_guid": f"guid-{photo_id}", "short_description": description}
        self.stills[f"guid-{photo_id}"] = data

    def video(self, photo_id: int, data, description: str = "") -> None:
        """*data* is the rendition's bytes, or the exception its download raises."""
        self.rows[photo_id] = {"asset_guid": f"guid-{photo_id}", "short_description": description,
                               "photo_type": "video"}
        self.videos[f"guid-{photo_id}"] = data

    def _row(self, cursor, asset_guid: str):
        return f"UUID-{asset_guid}", "IMG_0001.HEIC", "DCIM/100APPLE", asset_guid, asset_guid, 0

    def _still(self, directory, filename, cloud_master_guid=None, **_):
        self.exports += 1
        return self.stills.get(cloud_master_guid)

    def _video(self, record_name, library_scope, **_):
        self.exports += 1
        data = self.videos[record_name]
        if isinstance(data, Exception):
            raise data
        return data, "video/mp4"

    def open(self) -> ExitStack:
        stack = ExitStack()
        database = stack.enter_context(patch("integrations.photos.PhotosCommands.FloxyDatabase"))
        database.get_instance.return_value.get_photo_by_id.side_effect = self.rows.get
        stack.enter_context(patch.object(PhotosCommands, "_open_photos_db_connection", return_value=Mock()))
        stack.enter_context(patch.object(PhotosCommands, "_fetch_photo_asset_row", side_effect=self._row))
        stack.enter_context(patch("integrations.photos.PhotoProcessor.PhotoProcessor._get_image_bytes",
                                  side_effect=self._still))
        stack.enter_context(patch("integrations.photos.ICloudPhotoDownloader.ICloudPhotoDownloader.get_instance",
                                  return_value=self.downloader))
        return stack


@pytest.fixture
def library():
    fake = FakeLibrary()
    with fake.open():
        yield fake


@pytest.fixture
def sourced(shelf):
    """The test's shelf with the Photos source answering on it."""
    source = PhotoShelfSource(shelf)
    source.register()
    yield shelf
    source.unregister()


class TestAPhotoByItsId:
    def test_a_still_comes_off_the_shelf_with_the_librarys_bytes_and_an_id_of_its_own(self, sourced, library):
        library.still(42, DINNER, "Charlotte and Ingeborg at dinner")

        file = sourced.get("photo#42")

        assert file.data() == DINNER
        assert file.kind == KIND_IMAGE
        assert file.ref.startswith("file#")
        assert sourced.get(file.ref).data() == DINNER
        assert "photo#42" in file.origin and "Charlotte and Ingeborg at dinner" in file.origin

    def test_a_video_is_its_rendition_and_its_poster_frame_is_not_downloaded(self, sourced, library):
        library.video(7, CLIP, "Frances sings")

        file = sourced.get("photo#7")

        assert file.data() == CLIP
        assert file.kind == KIND_VIDEO
        library.downloader.download_video_poster.assert_not_called()

    def test_two_photos_are_two_files_with_names_that_tell_them_apart(self, sourced, library):
        library.still(42, DINNER)
        library.still(43, DINNER + b" again")

        first, second = sourced.resolve("photo#42 photo#43")[0]

        assert first.ref != second.ref
        assert first.name != second.name

    def test_an_id_the_index_does_not_know_names_no_file(self, sourced, library):
        files, problem = sourced.resolve("photo#999")

        assert sourced.get("photo#999") is None
        assert files == [] and "photo#999" in problem
        assert sourced.files() == []

    def test_an_asset_that_cannot_be_exported_names_no_file(self, sourced, library):
        library.still(42, b"")

        assert sourced.get("photo#42") is None

    def test_a_still_over_the_shelfs_size_is_not_handed_over(self, sourced, library):
        library.still(42, DINNER)

        with patch.object(source_module, "FILE_MAX_BYTES", len(DINNER) - 1):
            assert sourced.get("photo#42") is None
        assert sourced.files() == []

    def test_a_video_with_no_rendition_small_enough_names_no_file(self, sourced, library):
        library.video(7, VideoTooLargeError(80 * 1024 * 1024, 50 * 1024 * 1024))

        assert sourced.get("photo#7") is None
        assert sourced.files() == []


class TestTheSamePhotoAgain:
    @pytest.fixture
    def clock(self):
        return [1_800_000_000.0]

    @pytest.fixture
    def sourced(self, tmp_path, clock):
        shelf = FileShelf(tmp_path / "shelf-with-a-clock", clock=lambda: clock[0])
        PhotoShelfSource(shelf).register()
        return shelf

    def test_asked_twice_it_is_one_file_and_one_export(self, sourced, library):
        library.still(42, DINNER)

        first = sourced.get("photo#42")
        second = sourced.get("photo#42")

        assert second.ref == first.ref
        assert len(sourced.files()) == 1
        assert library.exports == 1

    def test_later_it_is_exported_again_and_still_the_same_file(self, sourced, library, clock):
        library.still(42, DINNER)
        first = sourced.get("photo#42")

        clock[0] += REUSE_SECONDS + 1
        second = sourced.get("photo#42")

        assert library.exports == 2
        assert second.ref == first.ref

    def test_a_photo_edited_in_the_library_goes_out_as_it_is_now(self, sourced, library, clock):
        library.still(42, DINNER)
        before = sourced.get("photo#42")

        library.still(42, DINNER + b", cropped")
        clock[0] += REUSE_SECONDS + 1
        after = sourced.get("photo#42")

        assert after.data() == DINNER + b", cropped"
        assert after.ref != before.ref

    def test_another_photos_copy_is_never_handed_back_for_it(self, sourced, library):
        library.still(4, DINNER)
        library.still(42, DINNER + b" from the other side")
        sourced.get("photo#42")

        assert sourced.get("photo#4").data() == DINNER


class TestWhileTheIntegrationIsBuilt:
    @pytest.fixture(autouse=True)
    def reset_singleton(self):
        from integrations.photos.PhotosIntegration import PhotosIntegration
        PhotosIntegration.reset_instance()
        yield
        PhotosIntegration.reset_instance()

    def test_the_built_integration_answers_for_photo_ids(self, shelf, library):
        from integrations.photos.PhotosIntegration import PhotosIntegration
        library.still(42, DINNER)

        assert not shelf.is_refs("photo#42")
        PhotosIntegration.get_instance()

        assert shelf.is_refs("photo#42")
        assert shelf.get("photo#42").data() == DINNER

    def test_the_source_is_gone_once_the_integration_stops(self, shelf, library):
        from integrations.photos.PhotosIntegration import PhotosIntegration
        library.still(42, DINNER)
        PhotosIntegration.get_instance()
        kept = shelf.get("photo#42")

        PhotosIntegration.reset_instance()

        assert not shelf.is_refs("photo#42")
        assert shelf.get("photo#42") is None
        assert shelf.resolve("photo#42")[0] == []
        assert shelf.get(kept.ref).data() == DINNER
