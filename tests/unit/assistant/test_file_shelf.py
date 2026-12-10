"""The file shelf: the ids, the same bytes twice, the limits, a restart, a source of its own ids."""
import json
import stat

import pytest

from assistant import FileShelf as Shelf
from assistant.FileShelf import FileShelf

DAY = 24 * 3600
JPEG = b"\xff\xd8\xff\xe0" + b"front door" * 20
PDF = b"%PDF-1.7 invoice 4711"


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now

    def days_pass(self, days: float) -> None:
        self.now += days * DAY


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "own-shelf"


@pytest.fixture
def shelf(folder, clock):
    return FileShelf(folder, clock=clock)


@pytest.mark.unit
class TestPutAndGet:
    def test_a_file_put_is_handed_back_with_its_bytes_under_every_spelling_of_its_id(self, shelf):
        put = shelf.put(PDF, "invoice.pdf", "application/pdf", "the mail PE-AB from alice@example.com")
        for spelling in (put.ref, put.ref.upper(), str(put.number), f'"{put.ref}"'):
            got = shelf.get(spelling)
            assert got.data() == PDF and got.origin == "the mail PE-AB from alice@example.com"

    def test_what_is_no_id_names_no_file(self, shelf):
        shelf.put(PDF, "invoice.pdf")
        assert shelf.get("invoice.pdf") is None
        assert shelf.get("file#2") is None
        assert shelf.get("") is None

    def test_the_same_bytes_keep_their_id_whatever_they_are_called_the_second_time(self, shelf):
        first = shelf.put(PDF, "invoice.pdf", origin="the mail PE-AB")
        other = shelf.put(JPEG, "door.jpg")
        again = shelf.put(PDF, "copy of invoice.pdf", origin="a chat")
        assert again.ref == first.ref != other.ref
        assert again.name == "invoice.pdf" and again.origin == "the mail PE-AB"
        assert len(shelf.files()) == 2

    def test_an_empty_file_is_not_shelved(self, shelf):
        assert shelf.put(b"", "nothing.txt") is None
        assert shelf.files() == []

    def test_a_folder_that_cannot_be_written_costs_the_caller_nothing(self, tmp_path, clock):
        blocked = tmp_path / "not-a-folder"
        blocked.write_text("in the way")
        assert FileShelf(blocked, clock=clock).put(PDF, "invoice.pdf") is None

    def test_everything_on_disk_is_the_owners_alone(self, shelf, folder):
        shelf.put(PDF, "invoice.pdf")
        for path in folder.iterdir():
            assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, path.name
        assert stat.S_IMODE(folder.stat().st_mode) & 0o077 == 0

    def test_a_name_that_is_a_path_is_shelved_under_its_last_part_inside_the_folder(self, shelf, folder):
        put = shelf.put(PDF, "../../etc/invoice.pdf")
        assert put.name == "invoice.pdf"
        assert put.path.parent == folder


@pytest.mark.unit
class TestWhatAFileIsCalled:
    def test_the_label_carries_the_id_the_name_the_type_and_the_size(self, shelf):
        put = shelf.put(b"x" * 212 * 1024, "invoice.pdf", "application/pdf")
        label = put.label()
        assert label.startswith(f"{put.ref}:")
        assert "invoice.pdf" in label and "PDF" in label and "212 KB" in label

    def test_a_sender_chosen_name_cannot_end_the_bracket_or_the_line_a_label_stands_in(self, shelf):
        put = shelf.put(PDF, "inv](http://evil.example)\noice.pdf")
        name_part = put.label().split(" (PDF")[0]
        assert not set(name_part) & set("()[]\n")
        assert "oice.pdf" in name_part

    def test_a_file_without_a_name_or_type_is_told_from_its_first_bytes(self, shelf):
        picture = shelf.put(JPEG)
        assert picture.kind == Shelf.KIND_IMAGE and picture.name == "photo.jpg"
        document = shelf.put(PDF, mime_type="application/octet-stream")
        assert document.kind == Shelf.KIND_PDF and document.name.endswith(".pdf")

    @pytest.mark.parametrize("name, mime_type, kind", [
        ("clip.mov", "video/quicktime", Shelf.KIND_VIDEO),
        ("notes.txt", "", Shelf.KIND_TEXT),
        ("data.csv", "application/octet-stream", Shelf.KIND_TEXT),
        ("budget.xlsx", "", Shelf.KIND_OTHER),
        ("archive.zip", "application/zip", Shelf.KIND_OTHER),
    ])
    def test_the_kind_follows_the_type_and_falls_back_on_the_name(self, shelf, name, mime_type, kind):
        assert shelf.put(name.encode() * 3, name, mime_type).kind == kind


@pytest.mark.unit
class TestKeeping:
    def test_a_file_is_gone_after_its_week(self, shelf, clock, folder):
        put = shelf.put(PDF, "invoice.pdf")
        clock.days_pass(Shelf.KEEP_DAYS - 0.5)
        assert shelf.get(put.ref) is not None
        clock.days_pass(1)
        assert shelf.get(put.ref) is None
        assert shelf.files() == []
        shelf.put(JPEG, "door.jpg")     # the next put is what cleans
        assert not put.path.exists()

    def test_putting_the_same_bytes_again_starts_their_week_again(self, shelf, clock):
        put = shelf.put(PDF, "invoice.pdf")
        clock.days_pass(Shelf.KEEP_DAYS - 1)
        shelf.put(PDF, "invoice.pdf")
        clock.days_pass(Shelf.KEEP_DAYS - 1)
        assert shelf.get(put.ref).data() == PDF

    def test_an_id_is_never_handed_out_twice(self, shelf, clock):
        first, second = shelf.put(PDF, "invoice.pdf"), shelf.put(JPEG, "door.jpg")
        clock.days_pass(Shelf.KEEP_DAYS + 1)
        third = shelf.put(b"a new file", "new.txt")
        back = shelf.put(PDF, "invoice.pdf")    # the same bytes, long after their id was let go
        assert len({first.number, second.number, third.number, back.number}) == 4
        assert back.number > third.number > second.number

    def test_a_file_over_the_size_a_file_may_be_is_not_shelved(self, shelf, monkeypatch):
        monkeypatch.setattr(Shelf, "FILE_MAX_BYTES", 100)
        assert shelf.put(b"x" * 101, "big.bin") is None
        assert shelf.put(b"x" * 100, "fits.bin") is not None

    def test_the_oldest_files_go_when_the_shelf_is_full(self, shelf, clock, monkeypatch):
        monkeypatch.setattr(Shelf, "TOTAL_MAX_BYTES", 250)
        refs = []
        for name in ("a", "b", "c"):
            refs.append(shelf.put(name.encode() * 100, f"{name}.bin").ref)
            clock.days_pass(0.1)
        assert shelf.get(refs[0]) is None
        assert [f.ref for f in shelf.files()] == [refs[2], refs[1]]

    def test_the_file_just_put_is_never_the_one_that_makes_room(self, shelf, clock, monkeypatch):
        monkeypatch.setattr(Shelf, "TOTAL_MAX_BYTES", 250)
        old = shelf.put(b"a" * 100, "a.bin")
        clock.days_pass(0.1)
        big = shelf.put(b"b" * 300, "b.bin")
        assert shelf.get(old.ref) is None and shelf.get(big.ref).size == 300

    def test_a_file_deleted_behind_the_shelfs_back_is_no_longer_answered(self, shelf):
        put = shelf.put(PDF, "invoice.pdf")
        put.path.unlink()
        assert shelf.get(put.ref) is None


@pytest.mark.unit
class TestRestart:
    def test_a_restart_keeps_the_files_and_carries_the_counter_on(self, shelf, folder, clock):
        put = shelf.put(PDF, "invoice.pdf", "application/pdf", "the mail PE-AB")
        restarted = FileShelf(folder, clock=clock)
        got = restarted.get(put.ref)
        assert got.data() == PDF and got.name == "invoice.pdf" and got.origin == "the mail PE-AB"
        assert restarted.put(JPEG, "door.jpg").number == put.number + 1

    def test_a_restart_drops_what_went_past_its_week_while_the_server_was_down(self, shelf, folder, clock):
        put = shelf.put(PDF, "invoice.pdf")
        clock.days_pass(Shelf.KEEP_DAYS + 1)
        FileShelf(folder, clock=clock)
        assert not put.path.exists()

    def test_an_unreadable_index_never_leads_to_an_id_handed_out_twice(self, shelf, folder, clock):
        shelf.put(PDF, "invoice.pdf")
        last = shelf.put(JPEG, "door.jpg")
        (folder / Shelf.INDEX_NAME).write_text("{ not json")
        recovered = FileShelf(folder, clock=clock)
        assert recovered.get(last.ref) is None
        assert recovered.put(b"after the crash", "new.txt").number > last.number
        # …and not after the restart that follows either, when the old files are gone from the folder
        assert FileShelf(folder, clock=clock).put(b"one more", "more.txt").number > last.number + 1

    def test_a_file_in_the_folder_that_no_index_lists_is_cleared_away(self, shelf, folder, clock):
        shelf.put(PDF, "invoice.pdf")
        stray = folder / "99-left-over.bin"
        stray.write_bytes(b"left by a crash")
        FileShelf(folder, clock=clock)
        assert not stray.exists()

    def test_a_wipe_makes_the_process_shelf_forget_what_it_held(self, shelf, monkeypatch):
        monkeypatch.setattr(FileShelf, "_shared", shelf)
        put = shelf.put(PDF, "invoice.pdf")
        FileShelf.wiped()
        assert shelf.get(put.ref) is None and shelf.files() == []


@pytest.mark.unit
class TestIdsInText:
    def test_the_ids_of_a_text_are_found_in_order_and_once_each(self, shelf):
        text = "See ![shot](file#12) and [the invoice](FILE#7), file#12 again; profile#9 and #4 are no files."
        assert shelf.refs(text) == ["file#12", "file#7"]

    def test_an_argument_of_nothing_but_ids_has_the_shape_of_files(self, shelf):
        assert shelf.is_refs("file#7 file#8")
        assert shelf.is_refs("file#7, file#8")
        assert not shelf.is_refs("file#7 is the invoice")
        assert not shelf.is_refs("42")      # a body that is a number is not a files argument
        assert not shelf.is_refs("")

    def test_an_argument_resolves_to_its_files_in_order_each_once(self, shelf):
        a, b = shelf.put(PDF, "invoice.pdf"), shelf.put(JPEG, "door.jpg")
        files, problem = shelf.resolve(f"{b.ref}, {a.ref} {b.number}")
        assert problem == ""
        assert [f.ref for f in files] == [b.ref, a.ref]

    def test_one_id_that_is_gone_refuses_the_whole_argument_and_says_which(self, shelf, clock):
        old = shelf.put(PDF, "invoice.pdf")
        clock.days_pass(Shelf.KEEP_DAYS + 1)
        new = shelf.put(JPEG, "door.jpg")
        files, problem = shelf.resolve(f"{new.ref} {old.ref}")
        assert files == []
        assert old.ref in problem and "no longer kept" in problem and str(Shelf.KEEP_DAYS) in problem

    def test_an_id_that_never_was_is_told_apart_from_one_that_expired(self, shelf):
        shelf.put(PDF, "invoice.pdf")
        files, problem = shelf.resolve("file#99")
        assert files == [] and "file#99" in problem and "no longer kept" not in problem

    @pytest.mark.parametrize("argument", ["", "   ", "invoice.pdf", "file#1 and the other one"])
    def test_an_argument_that_is_not_ids_is_answered_with_what_an_id_looks_like(self, shelf, argument):
        shelf.put(PDF, "invoice.pdf")
        files, problem = shelf.resolve(argument)
        assert files == [] and "file#" in problem


@pytest.mark.unit
class TestSources:
    def test_a_registered_source_answers_for_ids_of_its_own(self, shelf):
        asked = []

        def fetch(ident):
            asked.append(ident)
            return (JPEG, "IMG_0042.jpg", "image/jpeg", "the photo library") if ident == "42" else None

        shelf.register_source("photo", fetch)
        got = shelf.get("photo#42")
        assert got.data() == JPEG and got.origin == "the photo library" and got.ref.startswith("file#")
        assert shelf.get("photo#42").ref == got.ref, "fetched twice, the same bytes are one file"
        assert shelf.get("photo#7") is None
        assert asked == ["42", "42", "7"]

    def test_a_sources_ids_count_as_ids_once_it_is_registered(self, shelf):
        assert shelf.refs("photo#42") == [] and not shelf.is_refs("photo#42")
        shelf.register_source("photo", lambda ident: (JPEG, "IMG.jpg", "image/jpeg", "the photo library"))
        assert shelf.refs("photo#42 file#1") == ["photo#42", "file#1"] and shelf.is_refs("photo#42 file#1")
        files, problem = shelf.resolve("photo#42")
        assert problem == "" and files[0].data() == JPEG

    def test_a_source_that_fails_or_knows_nothing_refuses_the_argument(self, shelf):
        def broken(ident):
            raise RuntimeError("library locked")

        shelf.register_source("photo", broken)
        files, problem = shelf.resolve("photo#42")
        assert files == [] and "photo#42" in problem

    def test_no_source_may_take_the_shelfs_own_prefix(self, shelf):
        with pytest.raises(ValueError):
            shelf.register_source("file", lambda ident: None)


@pytest.mark.unit
class TestTheProcessShelf:
    def test_the_unit_suite_never_shelves_into_the_installs_cache(self):
        """Contract with tests/unit/conftest.py: KEEP_FILE_SHELF_DIR moves the folder."""
        from common.Paths import CACHE_DIR
        assert not FileShelf.shared().directory.is_relative_to(CACHE_DIR)

    def test_no_backup_holds_the_shelf(self, monkeypatch):
        """Files in transit are not state: neither a backup nor a restore carries them."""
        from assistant import Backups
        monkeypatch.delenv(Shelf.FOLDER_ENV)
        assert not any(Shelf.folder().is_relative_to(held) or held.is_relative_to(Shelf.folder())
                       for held in Backups.state())

    def test_the_process_shelf_of_a_test_is_empty_and_under_its_tmp_folder(self, tmp_path):
        own = FileShelf.shared()
        assert own.files() == [] and own.directory.is_relative_to(tmp_path)


@pytest.mark.unit
class TestAFileToldFromItsBytes:
    @pytest.mark.parametrize("data, kind", [
        (b"GIF89a" + b"\x00" * 20, Shelf.KIND_IMAGE),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 20, Shelf.KIND_IMAGE),
        (b"\x00\x00\x00\x18ftypheic" + b"\x00" * 20, Shelf.KIND_IMAGE),
        (b"\x00\x00\x00\x18ftypisom" + b"\x00" * 20, Shelf.KIND_VIDEO),
        (b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20, Shelf.KIND_OTHER),
    ], ids=["gif", "webp", "heic", "mp4", "wav"])
    def test_a_nameless_untyped_file_is_sent_on_as_what_its_first_bytes_say(self, shelf, data, kind):
        """A chat photo or a feed's clip often arrives without a name or a type; `send_file`
        and a chat's default choose photo, video or document by the kind."""
        assert shelf.put(data, mime_type="application/octet-stream").kind == kind


@pytest.mark.unit
class TestAnIndexOfAnotherShape:
    WHOLE = {"name": "invoice.pdf", "type": "application/pdf", "size": 5, "origin": "", "put": 1_800_000_000.0,
             "hash": "0" * 64, "stored": "1-invoice.pdf"}

    @pytest.mark.xfail(strict=True, reason="FileShelf._load checks the index's outer shape only: an entry that is no "
                                           "dict or lacks `stored` or `put` raises out of the constructor — which "
                                           "Assistant.__init__ calls —, and one that lacks `hash` makes every later put fail")
    @pytest.mark.parametrize("entry", [
        "invoice.pdf",
        {key: value for key, value in WHOLE.items() if key != "stored"},
        {key: value for key, value in WHOLE.items() if key != "hash"},
    ], ids=["no dict", "no stored", "no hash"])
    def test_an_entry_of_another_shape_costs_no_start_and_no_later_file(self, folder, clock, entry):
        """The index is valid JSON here, as an older or half-edited one would be: the shelf is
        built by the Assistant's constructor, so it has to come up, and go on taking files
        under ids it never handed out."""
        folder.mkdir()
        (folder / "1-invoice.pdf").write_bytes(b"%PDF-")
        (folder / Shelf.INDEX_NAME).write_text(json.dumps({"counter": 1, "files": {"1": entry}}))
        shelf = FileShelf(folder, clock=clock)
        assert shelf.put(PDF, "new.pdf").number > 1
