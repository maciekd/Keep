import gzip
from pathlib import Path
from unittest.mock import Mock

import pytest

from integrations.notes import NoteStore
from integrations.notes.NotesCommands import SEARCH_LIMIT, NotesCommands
from integrations.notes.NoteText import OBJECT
from integrations.notes.NotesIntegration import NotesIntegration
from tests.unit.integrations.notes.notes_fakes import NotesDatabase, body, message, run


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "NoteStore.sqlite"
    monkeypatch.setattr(NoteStore, "DATABASE", path)
    return NotesDatabase(path)


@pytest.fixture
def integration():
    NotesIntegration.reset_instance()
    yield NotesIntegration.get_instance()
    NotesIntegration.reset_instance()


@pytest.fixture
def commands(integration):
    """The command set over a host that runs the background work at once and keeps its reply."""
    host = Mock()
    host.background_command.side_effect = lambda function, params: host.replies.append(function(*params))
    host.replies = []
    return NotesCommands(host)


def titles(notes):
    return [note.title for note in notes]


class TestSearch:
    def test_deleted_notes_are_never_found(self, database, integration):
        house, trash = database.folder("House"), database.folder("Recently Deleted", kind=NoteStore.TRASH)
        database.note("Boiler", body(run("pressure")), house)
        database.note("Old boiler", body(run("pressure")), trash)
        database.note("Purged boiler", body(run("pressure")), house, ZMARKEDFORDELETION=1)
        assert titles(integration.search("boiler")) == ["Boiler"]

    def test_every_word_must_be_there_in_title_folder_or_text(self, database, integration):
        heating = database.folder("Heating", parent=database.folder("House"))
        database.note("Boiler", body(run("Pressure 1.5 bar")), heating)
        database.note("Pump", body(run("No pressure here")), heating)
        assert titles(integration.search("house BOILER pressure")) == ["Boiler"]
        assert integration.search("boiler")[0].folder == "House/Heating"

    def test_a_title_comes_before_a_newer_mention(self, database, integration):
        folder = database.folder("House")
        database.note("Boiler", body(run("x")), folder, day=1)
        database.note("Older mention", body(run("the boiler")), folder, day=2)
        database.note("Newer mention", body(run("the boiler")), folder, day=3)
        assert titles(integration.search("boiler")) == ["Boiler", "Newer mention", "Older mention"]

    def test_the_text_in_a_picture_is_searched(self, database, integration):
        note = database.note("Photo", body(run(OBJECT, attachment=("p", "public.jpeg"))), database.folder("House"))
        database.row(ZNOTE=note, ZTYPEUTI="public.jpeg", ZIDENTIFIER="p", ZOCRSUMMARY="Serial 4711")
        assert titles(integration.search("4711")) == ["Photo"]

    def test_a_note_with_a_number_where_its_document_is_costs_that_note_alone(self, database, integration):
        folder = database.folder("House")
        database.note("Boiler", body(run("pressure")), folder)
        database.note("Odd", gzip.compress(message((2, 5))), folder)
        assert titles(integration.search("boiler")) == ["Boiler"]

    def test_a_note_with_a_number_where_its_text_is_costs_that_note_alone(self, database, integration):
        folder = database.folder("House")
        database.note("Boiler", body(run("pressure")), folder)
        database.note("Odd", gzip.compress(message((2, message((3, message((2, 5))))))), folder)
        assert titles(integration.search("boiler")) == ["Boiler"]

    def test_a_letter_stored_as_two_characters_is_found(self, database, commands):
        database.note("Fa\u030ageln", body(run("x")), database.folder("House"))
        commands.cmd_search_notes('"f\u00e5geln"')
        assert commands.commands.replies[0].startswith("1 note(s)")


class TestHealth:
    def test_a_format_nobody_knows_is_a_failure(self, database, integration):
        database.note("Boiler", b"a new format", database.folder("House"))
        with pytest.raises(RuntimeError, match="format"):
            integration.check_health()

    def test_locked_notes_and_one_bad_one_are_not(self, database, integration):
        folder = database.folder("House")
        database.note("Secret", b"encrypted", folder, ZISPASSWORDPROTECTED=1)
        assert integration.check_health()
        database.note("Broken", b"junk", folder)
        database.note("Boiler", body(run("x")), folder)
        assert integration.check_health()

    def test_a_mac_where_notes_was_never_opened_is_told_apart_from_a_missing_grant(self, tmp_path, integration, monkeypatch):
        monkeypatch.setattr(NoteStore, "DATABASE", tmp_path / "none.sqlite")
        with pytest.raises(RuntimeError) as missing:
            integration.check_health()
        refused = Mock(spec=Path)
        refused.stat.side_effect = PermissionError("Operation not permitted")
        monkeypatch.setattr(NoteStore, "DATABASE", refused)
        with pytest.raises(RuntimeError) as ungranted:
            integration.check_health()
        assert "Full Disk Access" in str(ungranted.value) and "Full Disk Access" not in str(missing.value)

    def test_a_macos_without_the_newer_columns_still_reads(self, tmp_path, integration, monkeypatch):
        path = tmp_path / "older.sqlite"
        monkeypatch.setattr(NoteStore, "DATABASE", path)
        older = NotesDatabase(path, without=("ZNOTE1", "ZTYPEUTI1", "ZHANDWRITINGSUMMARY", "ZUSERTITLE"))
        note = older.note("Photo", body(run(OBJECT, attachment=("p", "public.png"))), older.folder("House"))
        older.row(ZNOTE=note, ZTYPEUTI="public.png", ZIDENTIFIER="p", ZTITLE="Label")
        assert "Label" in integration.note(note).text


class TestCommands:
    def test_a_hit_carries_the_id_that_reads_it_and_the_line_that_matched(self, database, commands):
        note = database.note("Boiler", body(run("Boiler\nService in May\nPressure 1.5 bar")), database.folder("House"))
        commands.cmd_search_notes("pressure")
        hit = commands.commands.replies[0].splitlines()[1]
        assert hit.startswith(f"{note}: ") and hit.endswith("Pressure 1.5 bar") and "May" not in hit
        commands.cmd_read_note(str(note))
        assert "Service in May" in commands.commands.replies[1]

    def test_a_long_list_says_how_many_there_are(self, database, commands):
        folder = database.folder("House")
        for number in range(SEARCH_LIMIT + 3):
            database.note(f"Note {number}", body(run("x")), folder)
        commands.cmd_search_notes("")
        head, *hits = commands.commands.replies[0].splitlines()
        assert str(SEARCH_LIMIT + 3) in head and len(hits) == SEARCH_LIMIT

    def test_a_long_note_is_read_in_pages(self, database, commands):
        note = database.note("Diary", body(run("first " + "word " * 2000 + "last")), database.folder("House"))
        for page in ("1", "3", "4"):
            commands.cmd_read_note(str(note), page)
        first, third, fourth = commands.commands.replies
        assert "first" in first and "of 3" in first and third.endswith("last") and "failed" in fourth

    def test_a_locked_note_gives_its_title_and_says_why_there_is_no_more(self, database, commands):
        note = database.note("Secret", b"encrypted", database.folder("House"), ZISPASSWORDPROTECTED=1)
        commands.cmd_read_note(str(note))
        assert "Secret" in commands.commands.replies[0] and "locked" in commands.commands.replies[0]

    @pytest.mark.parametrize("args", [(), ("",), ("Boiler",), ("1", "two")])
    def test_a_read_without_a_number_is_refused_at_once(self, commands, args):
        assert commands.cmd_read_note(*args).startswith("read_note failed")
        assert not commands.commands.replies

    def test_a_hit_by_the_title_or_the_folder_alone_shows_no_line_of_the_text(self, database, commands):
        database.note("Boiler", body(run("Boiler\nService in May")), database.folder("House"))
        for words in ("boiler", "house"):
            commands.cmd_search_notes(words)
        for reply in commands.commands.replies:
            assert "Boiler" in reply and "May" not in reply and "Service" not in reply

    def test_a_note_that_is_not_there_or_not_decoded_is_told_apart_from_a_locked_one(self, database, commands):
        broken = database.note("Broken", b"junk", database.folder("House"))
        commands.cmd_read_note(str(broken))
        commands.cmd_read_note(str(broken + 1))
        undecoded, missing = commands.commands.replies
        assert "Broken" in undecoded and "locked" not in undecoded
        assert str(broken + 1) in missing and "Broken" not in missing
        assert all("failed" in reply for reply in commands.commands.replies)

    def test_a_database_that_cannot_be_read_is_the_reply_and_no_exception(self, tmp_path, commands, monkeypatch):
        monkeypatch.setattr(NoteStore, "DATABASE", tmp_path / "none.sqlite")
        commands.cmd_search_notes("boiler")
        commands.cmd_read_note("1")
        search, read = commands.commands.replies
        assert search.startswith("search_notes failed") and read.startswith("read_note failed")
        assert "Notes" in search and "Notes" in read
