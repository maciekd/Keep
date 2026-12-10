"""The record an autonomous check leaves for the screens (`agents/CheckRecord`): its rounds, its
commands and what each handed back, how it ended — and that recording never costs a check."""
import base64
import io

import pytest
from PIL import Image

from assistant.agents import CheckRecord as records
from assistant.agents.CheckRecord import CheckRecord
from assistant.commands import CommandResult
from common.FloxyDatabase import FloxyDatabase
from tests.unit.assistant.activity_fakes import MINUTE, NOW, check, own_timeline

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def timeline(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)


def png(width: int, height: int) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (width, height)).save(data, "PNG")
    return data.getvalue()


def image_block(data: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "data": base64.b64encode(data).decode()}}


class TestWhatACheckLeaves:
    def test_a_check_is_read_back_with_its_rounds_in_order(self):
        record = check(5, records.WATCH, ["festival-tickets"], [
            ("First the mail.", [("search_email", "Searching mail", None, "2 mails")]),
            ("The tickets are sold out.", [("delete_watch", "Deleting the watch item", None, None)])])
        found = records.find(record.id)
        assert (found["cause"], found["items"], found["started"]) == (records.WATCH, ["festival-tickets"], NOW - 5 * MINUTE)
        assert [round_["thinking"] for round_ in found["rounds"]] == ["First the mail.", "The tickets are sold out."]
        assert [[command["name"] for command in round_["commands"]] for round_ in found["rounds"]] == [["search_email"], ["delete_watch"]]

    def test_a_result_is_a_file_of_the_check_and_not_in_its_row(self):
        record = check(5, rounds=[("Looking.", [("open_url", "Reading a page", None, "The page says hello.")])])
        command = records.find(record.id)["rounds"][0]["commands"][0]
        assert "hello" not in FloxyDatabase.get_instance().checks(check_id=record.id)[0]["record"]
        data, content_type = records.file(record.id, command["result"])
        assert data.decode("utf-8") == "The page says hello." and content_type.startswith("text/plain")

    def test_a_results_pictures_are_kept_with_their_sizes(self):
        record = check(5, rounds=[("Looking.", [("camera", "Looking at the drive", None,
                                                 [{"type": "text", "text": "The drive."}, image_block(png(40, 30))])])])
        command = records.find(record.id)["rounds"][0]["commands"][0]
        (picture,) = command["images"]
        assert (picture["width"], picture["height"]) == (40, 30)
        assert records.file(record.id, picture["file"]) == (png(40, 30), "image/png")
        assert records.file(record.id, command["result"])[0] == b"The drive."

    def test_a_vault_value_is_its_placeholder_on_disk(self, monkeypatch):
        hide = lambda text: text.replace("hunter2", "{{secret:gate-code}}")
        monkeypatch.setattr(records, "redact_for_storage", hide)
        monkeypatch.setattr(CommandResult, "redact_for_storage", hide)
        record = check(5, rounds=[("The code is hunter2.", [("post_message", "Writing", "Use hunter2.", "hunter2 it is")])])
        stored = FloxyDatabase.get_instance().checks(check_id=record.id)[0]["record"]
        assert "hunter2" not in stored and stored.count("{{secret:gate-code}}") == 2
        assert b"hunter2" not in records.file(record.id, "1.txt")[0]

    def test_a_command_that_failed_is_marked_so(self):
        record = CheckRecord.begin(records.PERIODIC)
        record.round("Trying.", 1.0)
        record.command("open_url", "Reading a page").complete("failed after 2s", "Command failed: no route")
        assert records.find(record.id)["rounds"][0]["commands"][0]["state"] == records.STATE_FAILED

    def test_a_command_before_any_round_still_has_a_round_to_stand_in(self):
        record = CheckRecord.begin(records.PERIODIC)
        record.command("open_url", "Reading a page").complete("done", None)
        assert [len(round_["commands"]) for round_ in records.find(record.id)["rounds"]] == [1]


class TestHowACheckEnds:
    @pytest.mark.parametrize("commands, outcome", [
        ([], records.NOTHING),
        ([("open_url", "Reading", None, "text")], records.WORKED),
        ([("open_url", "Reading", None, "text"), ("post_message", "Writing", "Hello", None)], records.MESSAGED),
    ])
    def test_the_outcome_follows_what_the_check_ran(self, commands, outcome):
        record = check(5, rounds=[("Thinking.", commands)])
        assert records.find(record.id)["outcome"] == outcome

    def test_a_message_that_was_not_sent_is_no_message(self):
        record = CheckRecord.begin(records.PERIODIC)
        record.round("Telling Marcus.", 1.0)
        record.command("post_message", "Writing", "Hello").complete("failed after 1s", "Command failed")
        record.finish()
        assert records.find(record.id)["outcome"] == records.WORKED

    def test_a_check_that_gave_way_before_its_first_command_is_forgotten(self, tmp_path):
        record = check(5, rounds=[("About to look.", [])], ending=records.GAVE_WAY)
        assert records.find(record.id) is None and records.recorded() == []

    def test_what_ends_after_a_forgotten_check_does_not_bring_it_back(self):
        record = CheckRecord.begin(records.PERIODIC)
        record.round("About to look.", 1.0)
        record.finish(records.GAVE_WAY)
        record.round("A reply that arrived late.", 1.0)
        assert records.find(record.id) is None

    def test_a_check_that_gave_way_after_a_command_is_kept_as_such(self):
        record = check(5, rounds=[("Looking.", [("open_url", "Reading", None, "text")])], ending=records.GAVE_WAY)
        assert records.find(record.id)["outcome"] == records.GAVE_WAY

    def test_a_running_check_has_no_outcome_and_no_end(self):
        record = check(1, rounds=[("Looking.", [])], running=True)
        found = records.find(record.id)
        assert (found["outcome"], found["ended"]) == (records.RUNNING, None)


class TestTidying:
    def test_the_next_check_ends_the_one_the_server_stopped_under(self):
        stopped = check(60, rounds=[("Looking.", [])], running=True)
        running = check(1, rounds=[("Looking.", [])], running=True)
        assert records.find(stopped.id)["outcome"] == records.STOPPED
        assert records.find(running.id)["outcome"] == records.RUNNING

    def test_a_check_older_than_the_keep_goes_with_its_files(self):
        kept = check((records.KEEP_DAYS * 24 - 1) * 60, rounds=[("Looking.", [("open_url", "Reading", None, "text")])])
        old = check((records.KEEP_DAYS * 24 + 1) * 60, rounds=[("Looking.", [("open_url", "Reading", None, "text")])])
        assert (CheckRecord.FOLDER / old.id).exists()
        check(0)
        assert records.find(old.id) is None and not (CheckRecord.FOLDER / old.id).exists()
        assert records.find(kept.id) is not None and (CheckRecord.FOLDER / kept.id).exists()


class TestFilesOfAChecks:
    @pytest.mark.parametrize("check_id, name", [("../x", "1.txt"), ("abc", "../1.txt"), ("abc", "1.sh"), ("abc", "notes.txt"),
                                                ("abc", "9.txt")])
    def test_nothing_but_a_checks_own_file_is_served(self, check_id, name):
        assert records.file(check_id, name) is None


class TestRecordingNeverCostsACheck:
    def test_a_database_that_fails_leaves_the_check_without_a_record(self, monkeypatch):
        monkeypatch.setattr(FloxyDatabase, "get_instance", classmethod(lambda cls: (_ for _ in ()).throw(OSError("disk full"))))
        assert CheckRecord.begin(records.PERIODIC) is None

    def test_a_failure_while_recording_raises_nothing(self, monkeypatch):
        record = CheckRecord.begin(records.PERIODIC)
        monkeypatch.setattr(record, "_save", lambda: (_ for _ in ()).throw(OSError("disk full")))
        record.round("Thinking.", 1.0)
        assert record.command("open_url", "Reading") is None
        record.finish()
