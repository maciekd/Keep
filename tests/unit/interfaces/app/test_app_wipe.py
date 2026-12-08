"""`//wipe` and the app chat: the phones, the users and the transcripts are part of the state a
wipe takes, and the running server does not write them back before it stops."""
import base64

import pytest
from quart import Quart

from assistant import Backups, Destinations, Notifier
from common.Paths import CACHE_DIR
from interfaces.app import AppInterface as module
from interfaces.app import (Chats as chats_module, Devices as devices_module, Transcript as transcript_module,
                            Users as users_module)
from interfaces.app.AppInterface import AppInterface
from interfaces.chat.ChatHub import ChatHub
from tests.unit.interfaces.app.household import IPAD, PIXEL
from tests.unit.interfaces.chat.fakes import FakeAssistant

KEY = base64.b64encode(bytes(range(32))).decode()
IPHONE, TOKEN = "marcus-iphone-0001", "a1" * 32


@pytest.fixture
def started(tmp_path, monkeypatch):
    """The started interface with a registered phone, a message and a picture on disk."""
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(Notifier, "set_notifier", lambda hub: None)
    monkeypatch.setattr(Backups, "_wipe_listeners", [])
    ChatHub.reset_instance()
    Destinations.clear()
    interface = AppInterface()
    interface.start(FakeAssistant([]), Quart(__name__))
    transport = interface.transport
    transport.devices.register(IPHONE, TOKEN, "sandbox", KEY, "Marcus's iPhone")
    transport.transcript.upsert("note-1", "notice", text="The washing machine is done")
    transport.transcript.add_media(b"jpeg bytes", "jpg")
    transport.transcript.flush()
    yield interface
    interface.stop()
    ChatHub.reset_instance()
    Destinations.clear()


def files(tmp_path) -> set[str]:
    return {path.name for path in tmp_path.iterdir()}


def test_the_app_chats_files_are_wipe_targets_under_the_names_the_app_interface_writes():
    """Contract between `Backups.STATE` and `interfaces/app`, which the assistant cannot import."""
    state = [path for path, _ in Backups.STATE]
    for name in (devices_module.FILE_NAME, users_module.FILE_NAME, transcript_module.FILE_NAME,
                 transcript_module.USERS_FOLDER, transcript_module.MEDIA_FOLDER, chats_module.FOLDER):
        assert CACHE_DIR / name in state


def test_the_fixture_leaves_every_file_a_wipe_has_to_take(started, tmp_path):
    assert files(tmp_path) == {devices_module.FILE_NAME, transcript_module.FILE_NAME, transcript_module.MEDIA_FOLDER,
                               chats_module.FOLDER}
    assert (tmp_path / chats_module.FOLDER / chats_module.OWNER_FOLDER / chats_module.INDEX_NAME).is_file()


def test_after_a_wipe_the_stop_writes_nothing_of_the_old_user_back(started, tmp_path):
    Backups.wiped()
    assert files_under(tmp_path) == set()
    # what still happens before the stop: the wipe's own reply, a new chat, a picture, a phone looking in
    started.transport.transcript.upsert("reply-1", "assistant", text="Wiped 12 item(s)", final=True)
    started.transport.new_chat()
    started.transport.transcript.add_media(b"png bytes", "png")
    started.transport.devices.register(IPHONE, TOKEN, "sandbox", KEY, "Marcus's iPhone")
    started.stop()
    assert files_under(tmp_path) == set()


@pytest.fixture
def with_charlotte(started, tmp_path):
    """A second user with a device, a message in her list and a picture — all of it on disk."""
    transport = started.transport
    hers, _ = transport.listen(IPAD, "Charlotte")
    hers.upsert("bubble-c", "user", text="is the car charged?", images=[])
    hers.upsert("photo-c", "media", url=hers.add_media(b"jpeg bytes", "jpg"), poster="")
    hers.flush()
    return hers


def files_under(tmp_path) -> set[str]:
    """Every file, however deep: a wipe deletes the folders themselves before anybody is told."""
    return {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()}


def test_a_second_user_leaves_two_more_things_a_wipe_has_to_take(started, with_charlotte, tmp_path):
    assert files(tmp_path) == {devices_module.FILE_NAME, users_module.FILE_NAME, transcript_module.FILE_NAME,
                               transcript_module.USERS_FOLDER, transcript_module.MEDIA_FOLDER, chats_module.FOLDER}
    assert len(list((tmp_path / chats_module.FOLDER).glob(f"*/{chats_module.INDEX_NAME}"))) == 2, "a folder of chats each"


def test_after_a_wipe_nothing_of_any_user_is_written_back(started, with_charlotte, tmp_path):
    transport = started.transport
    Backups.wiped()
    assert files_under(tmp_path) == set()
    # what still happens before the stop, in a list that was open and under a name that was known
    with_charlotte.upsert("reply-c", "assistant", html="78 %.", final=True)
    transport.listen(IPAD, "Charlotte")
    started.stop()
    assert files_under(tmp_path) == set()


def test_after_a_wipe_a_user_who_comes_new_is_kept_nowhere(started, tmp_path):
    transport = started.transport
    Backups.wiped()
    theirs, _ = transport.listen(PIXEL, "Frances")
    theirs.upsert("bubble-f", "user", text="hello", images=[])
    theirs.add_media(b"png bytes", "png")
    theirs.flush()
    assert theirs is not transport.transcript and [item["id"] for item in theirs.items()][-1] == "bubble-f"
    started.stop()
    assert files_under(tmp_path) == set()


def test_after_a_wipe_nobody_is_known_and_every_device_is_the_owners(started, with_charlotte):
    Backups.wiped()
    assert started.transport.users.all() == []
    assert started.transport.users.of(IPAD) == ""


def test_a_wiped_install_notifies_no_phone(started):
    Backups.wiped()
    assert started.transport.devices.all() == []
    assert started.transport.alerts() is False


def test_a_listening_app_still_reads_the_log_after_the_wipe(started):
    """The wipe's reply has to reach the app it was typed in."""
    Backups.wiped()
    assert [item["id"] for item in started.transport.transcript.items()] == ["note-1"]


def test_a_stopped_interface_is_no_longer_told_of_a_wipe(started):
    started.stop()
    assert Backups._wipe_listeners == []


def test_a_holder_that_fails_to_let_go_does_not_keep_the_others_from_it(monkeypatch):
    told = []
    monkeypatch.setattr(Backups, "_wipe_listeners", [])
    Backups.on_wipe(lambda: 1 / 0)
    Backups.on_wipe(lambda: told.append("second"))
    Backups.wiped()
    assert told == ["second"]
