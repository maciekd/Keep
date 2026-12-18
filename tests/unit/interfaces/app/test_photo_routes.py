"""`GET /app/photos` and the two routes of a photo's bytes on a real Quart app, over an index of the
test's own. The fields are a contract with the apps."""
import asyncio
import threading

import pytest
from quart import Quart

from assistant.integration.IntegrationMonitor import IntegrationMonitor
from assistant.PhotosView import PhotosView
from common import Platform
from common.FloxyDatabase import FloxyDatabase
from interfaces.app import routes
from interfaces.app.AppTransport import AppTransport
from interfaces.app.Transcript import Transcript
from interfaces.chat.ChatHub import ChatHub
from tests.unit.assistant.test_photos_view import Album, add

OWNERS_PHONE, CHARLOTTES_PHONE = "marcus-phone-0001", "charlotte-phone-0002"
CLIP = bytes(range(256)) * 8


@pytest.fixture
def database(tmp_path, monkeypatch):
    db = FloxyDatabase.__new__(FloxyDatabase)
    db.db_path, db.lock = str(tmp_path / "photos.db"), threading.Lock()
    db._init_database()
    monkeypatch.setattr(FloxyDatabase, "_instance", db)
    return db


@pytest.fixture
def library(database, tmp_path, monkeypatch):
    """A library that is on, with a file for photo 1 and none for any other."""
    monkeypatch.setattr(Platform, "current", lambda: Platform.MAC)
    for what, name in (("thumbnail", "small.jpeg"), ("picture", "large.jpeg"), ("video", "clip.mp4")):
        (tmp_path / name).write_bytes(CLIP)
        monkeypatch.setattr(Album, what, lambda self, photo_id, path=tmp_path / name: path if photo_id == 1 else None)
    IntegrationMonitor.reset_instance()
    Album.reset_instance()
    yield IntegrationMonitor.get_instance().register_class(Album)
    IntegrationMonitor.reset_instance()
    Album.reset_instance()


@pytest.fixture
def app(tmp_path):
    ChatHub.reset_instance()
    transport = AppTransport(Transcript(tmp_path / "app", autosave=False))
    hub = ChatHub()
    hub.register(transport)
    transport.start(hub)
    transport.listen(OWNERS_PHONE, "Marcus")
    transport.listen(CHARLOTTES_PHONE, "Charlotte")
    app = Quart(__name__)
    routes.register(app, transport, dict, photos=PhotosView())
    yield app
    hub.stop()
    ChatHub.reset_instance()


def get(app, path, **headers):
    async def run():
        response = await app.test_client().get(path, headers=headers)
        return response.status_code, await response.get_data(as_text=False), response.headers, await response.get_json(silent=True)
    return asyncio.run(run())


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestAPage:
    def test_the_fields_are_a_contract_with_the_apps(self, app, database):
        add(database, "waves", 1, kind="video", seconds=12.5)
        status, _, headers, page = get(app, "/app/photos")
        assert status == 200 and "no-store" in headers["Cache-Control"]
        assert set(page) == {"state", "text", "ask", "photos", "next"}
        [photo] = page["photos"]
        assert set(photo) == {"id", "kind", "at", "seconds", "caption", "motif", "alike", "favorite", "thumb", "url"}
        assert (photo["kind"], photo["thumb"], photo["url"]) == ("video", "/app/photos/1/thumb", "/app/photos/1/file")

    def test_the_order_the_question_and_the_page_are_the_requests(self, app, database):
        add(database, "harbour", 2, pretty=90, text="boats")
        add(database, "fence", 1, pretty=10)
        captions = lambda query: [photo["caption"] for photo in get(app, f"/app/photos?{query}")[3]["photos"]]
        assert captions("sort=pretty") == ["harbour", "fence"]
        assert captions("sort=new&limit=1") == ["fence"]
        assert captions("offset=1") == ["harbour"]
        assert captions("q=boats") == captions("q=boats&sort=best") == ["harbour"]

    @pytest.mark.parametrize("query", ["sort=oldest", "range=decade", "offset=two", "limit=many"])
    def test_what_it_does_not_know_is_refused(self, app, query):
        assert get(app, f"/app/photos?{query}")[0] == 400

    def test_the_takes_of_a_motif_are_a_contract_with_the_apps(self, app, database):
        first, second = add(database, "harbour 1", 2, pretty=10), add(database, "harbour 2", 1, pretty=90)
        database.set_photo_motifs({first: first, second: first})
        status, _, headers, answer = get(app, f"/app/photos/{first}/alike?sort=pretty")
        assert status == 200 and "no-store" in headers["Cache-Control"] and set(answer) == {"photos"}
        assert [(take["id"], take["motif"], take["alike"], take["thumb"]) for take in answer["photos"]] == [
            (second, first, 2, f"/app/photos/{second}/thumb"), (first, first, 2, f"/app/photos/{first}/thumb")]
        assert get(app, "/app/photos/77/alike")[0] == 404
        assert get(app, f"/app/photos/{first}/alike?sort=oldest")[0] == 400
        assert get(app, f"/app/photos/{first}/alike?sort=best")[3] == answer

    def test_the_words_searched_for_are_in_no_log_line(self, app, database, log_lines):
        add(database, "harbour", 1, text="boats")
        assert get(app, "/app/photos?q=boats+zeppelin")[3]["photos"]
        assert log_lines and not any("zeppelin" in line or "boats" in line for line in log_lines)


@pytest.mark.unit
def test_turning_the_photos_on_is_asked_of_the_owner_alone(app, database, monkeypatch):
    monkeypatch.setattr(Platform, "current", lambda: Platform.MAC)
    monkeypatch.setattr(Album, "is_on", False)
    IntegrationMonitor.reset_instance()
    IntegrationMonitor.get_instance().register_class(Album)
    try:
        owners, charlottes = (get(app, f"/app/photos?device={device}")[3] for device in (OWNERS_PHONE, CHARLOTTES_PHONE))
    finally:
        IntegrationMonitor.reset_instance()
    assert owners["state"] == charlottes["state"] == "off"
    assert owners["ask"] and charlottes["ask"] is None


@pytest.mark.unit
@pytest.mark.usefixtures("library")
class TestTheBytes:
    def test_a_thumbnail_is_everybodys_and_kept_by_the_phone(self, app, database):
        add(database, "harbour", 1)
        status, data, headers, _ = get(app, f"/app/photos/1/thumb?device={CHARLOTTES_PHONE}")
        assert (status, data, headers["Content-Type"]) == (200, CLIP, "image/jpeg")
        assert "private" in headers["Cache-Control"] and "max-age=604800" in headers["Cache-Control"]

    def test_a_player_gets_the_range_it_asks_for(self, app, database):
        add(database, "waves", 1, kind="video", seconds=12.5)
        status, data, headers, _ = get(app, "/app/photos/1/file", Range="bytes=100-299")
        assert (status, data, headers["Content-Type"]) == (206, CLIP[100:300], "video/mp4")
        assert headers["Content-Range"] == f"bytes 100-299/{len(CLIP)}"

    def test_what_is_not_there_is_not_found_and_not_remembered_as_such(self, app, database):
        add(database, "harbour", 1)
        add(database, "a photo the library lost", 2)
        for path in ("/app/photos/2/thumb", "/app/photos/2/file", "/app/photos/77/thumb", "/app/photos/77/file"):
            status, _, headers, _ = get(app, path)
            assert status == 404 and headers["Cache-Control"] == "no-store"

    def test_a_file_dropped_before_it_is_sent_is_not_found(self, app, database, tmp_path, monkeypatch):
        """The exports folder is trimmed by another thread: a path may be gone by the time it is read."""
        add(database, "harbour", 1)
        monkeypatch.setattr(Album, "thumbnail", lambda self, photo_id: tmp_path / "trimmed.jpeg")
        status, _, headers, answer = get(app, "/app/photos/1/thumb")
        assert status == 404 and headers["Cache-Control"] == "no-store" and "error" in answer
