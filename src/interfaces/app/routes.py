"""The phone apps' side of the chat, under `/app`: one long response of events, a JSON
object per line, and plain POSTs for what the app does — so each has a status the app
can show. A message with pictures is the one POST that is a form and not JSON; one written as
a reply names the text it answers (`quote`), one typed on the page of an earlier chat that chat
(`chat`), one begun from an entry of the memory that entry (`about`). `/app/reaction` is a thumb put on a message of
Keep's, or taken back. `/app/device` is where a phone says how its notifications reach it
(`docs/plans/APP_PUSH_PLAN.md`). `/app/dashboard` is the boxes of the app's Dashboard tab as they
stand now (`assistant/Dashboard.py`), asked again for as long as the tab is on screen.
`GET /app/memory` is the cards of its Memory tab and `GET /app/memory/<box>/<row>` one row's text
(`assistant/MemoryView.py`, `docs/plans/APP_MEMORY_PLAN.md`): the owner's alone, so both name the
device and a device that is another user's is refused — and is told so beforehand, by `memory` on
the first line of its event stream, so the app shows it no Memory tab.
`GET /app/activity` is the rows of its Recent activity — what the feeds and the server wrote into
the history and what the autonomous checks did (`assistant/ActivityView.py`): the few under the
cube, or with `all` the whole timeline a page at a time (`before`, `limit`, `kind`); `GET
/app/activity/<row>` is one row opened, as the items of a chat, and `GET /app/activity/file/…` a
file a check's command left. The owner's alone, as the memory is and by the same word of the stream.
`GET /app/photos` is a page of its Photos tab, or what a question finds in the indexed photos
(`assistant/PhotosView.py`, `docs/plans/APP_PHOTOS_PLAN.md`), `/app/photos/<id>/alike` every take of
one's motif, and `/app/photos/<id>/thumb` and `/app/photos/<id>/file` the bytes: everybody's, with no
check of who asks.
`POST /app/chat` is the app's new-chat button — and, with `returning`, an app saying it came on
screen, which is given a new chat only over one long quiet —, `GET /app/chats` the chats older than the ones the
event stream names and `GET /app/chat/<id>` one chat with its items (`docs/plans/APP_CHATS_PLAN.md`).
`GET /app/search` is what a question finds in a user's chats, the archived ones included: the
messages and the chat titles that have every word of it, newest first.

Each user of the app has a list of their own (`docs/plans/APP_USERS_PLAN.md`). The event
stream says who is listening — `device`, the app's own id of the device, and `user`, the
name from its settings — and that alone makes the device that user's: a message and a stop
name their device and go to its user's list. An app from before users names no device on its
stream and is the owner's in everything. There is no password: whoever reaches the
address can be anybody, as for `/stream`."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from quart import Blueprint, Response, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from assistant.ActivityView import ActivityView
from assistant.agents import CheckRecord
from assistant.MemoryView import MemoryView
from assistant.PhotosView import ALL, BROWSED_BY, NEW, RANGE_DAYS, PhotosView
from common.logging import info, trace
from interfaces.app.AppTransport import MAX_PICTURES, AppTransport, ChatRefused, PicturesRefused, ReactionRefused
from interfaces.app.Devices import DeviceRefused
from interfaces.app.Users import FIRST_OWNER
from interfaces.chat.ChatTypes import DECISION_APPROVE, DECISION_DENY
from interfaces.Interface import on_shutdown

HEARTBEAT_SECONDS = 15.0
# The least time between two batches of lines: a streaming reply reaches a phone as its
# newest state at most this often.
BATCH_SECONDS = 0.05
# The most one POST may carry: a message with every picture it may have, each as a phone's
# camera made it. Quart's own default (16 MB) is less than two such pictures.
MAX_PICTURE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_PICTURES * MAX_PICTURE_BYTES
# A photo's file may first have to come from iCloud, for as long as that takes. The photos have
# threads of their own, so they never hold up the chat's, and the tiles never wait for a clip.
THUMB_THREADS, FILE_THREADS = 8, 4
FILE_CHUNK_BYTES = 256 * 1024       # Quart reads a file 8 KB at a time, a thread hop for each


def _encode(line: dict) -> bytes:
    return json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _flag(value) -> bool:
    """A yes in a JSON body or in a form's field, where it is the word."""
    return value is True or str(value).lower() == "true"


def build_blueprint(transport: AppTransport, dashboard: Callable[[], dict],
                    memory: Optional[MemoryView] = None, activity: Optional[ActivityView] = None,
                    photos: Optional[PhotosView] = None) -> Blueprint:
    """`dashboard` hands back the Dashboard tab's boxes, JSON-ready (`assistant.Dashboard.snapshot`);
    `memory` is what the Memory tab reads through, `activity` the Recent activity and `photos` the
    Photos tab — the process's own views when none is given."""
    bp = Blueprint("app_chat", __name__, url_prefix="/app")
    dashboard_shape = []    # the rows each box had when last asked: logged when it changes
    memory_shape = []
    activity_shape = []
    photos = photos or PhotosView()
    thumb_threads = ThreadPoolExecutor(THUMB_THREADS, thread_name_prefix="AppPhotoThumb")
    file_threads = ThreadPoolExecutor(FILE_THREADS, thread_name_prefix="AppPhotoFile")

    def reads_memory(device: str) -> bool:
        """Whether the memory is this device's to read. It is the owner's alone; a request that
        names no device is the owner's, as everywhere else. This is routing, as the users are:
        there are no accounts to hold anybody to."""
        return transport.users.of(device) == FIRST_OWNER

    def memory_refusal(device: str, what: str = "memory"):
        """The answer to a device that may not read the memory — or the activity, which is the
        owner's by the same rule —, None for one that may."""
        if reads_memory(device):
            return None
        who = transport.users.of(device)
        info(f"App {what}: refused for {transport.users.name_of(who)} — the {what} is the owner's to read")
        return ({"error": f"Keep's {what} is {transport.users.name_of(FIRST_OWNER)}'s to read."}, 403,
                {"Cache-Control": "no-store"})

    @bp.route('/events')
    async def events():
        try:
            after = max(0, int(request.args.get('after', 0) or 0))
        except ValueError:
            return {"error": "after must be a number"}, 400
        log = request.args.get('log', '')
        device = request.args.get('device', '')
        # Who is listening: the user is found or made and the device becomes theirs, off the event loop.
        transcript, user = await asyncio.to_thread(transport.listen, device, request.args.get('user', ''))
        memory_tab = reads_memory(device)
        if not memory_tab:
            trace(f"App chat: {user}'s stream is told the app has no Memory tab to show — the memory is the owner's to read")

        async def lines():
            loop = asyncio.get_running_loop()
            wake = asyncio.Event()
            backlog, subscription = transcript.subscribe(after, log, lambda: loop.call_soon_threadsafe(wake.set))
            # Whose list this is, in the server's spelling, and whether the memory is theirs to read.
            backlog[0] = {**backlog[0], "user": user, "memory": memory_tab}
            try:
                for line in backlog:
                    yield _encode(line)
                while not subscription.ended:
                    try:
                        await asyncio.wait_for(wake.wait(), HEARTBEAT_SECONDS)
                    except asyncio.TimeoutError:
                        yield b"{}\n"
                        continue
                    wake.clear()
                    for line in subscription.drain():
                        yield _encode(line)
                    await asyncio.sleep(BATCH_SECONDS)
                trace("App chat: the server is stopping, an event stream ends")
            finally:
                transcript.unsubscribe(subscription)

        response = Response(lines(), mimetype="application/x-ndjson", headers={"Cache-Control": "no-store"})
        response.timeout = None     # Quart's 60 s RESPONSE_TIMEOUT would end the stream
        return response

    @bp.route('/send', methods=['POST'])
    async def send():
        # With pictures the message is a form: the same fields, and an `image` part per picture.
        pictures = []
        try:
            if request.mimetype == 'multipart/form-data':
                body = await request.form
                pictures = [part.read() for part in (await request.files).getlist('image')]
            else:
                body = await request.get_json(silent=True) or {}
        except RequestEntityTooLarge:
            info(f"App chat: a message of {request.content_length} bytes is over the {MAX_REQUEST_BYTES} "
                 f"one may have — refused")
            return {"error": f"the message is larger than {MAX_REQUEST_BYTES // (1024 * 1024)} MB"}, 413
        try:
            # The pictures are re-encoded on the way in: off the event loop.
            taken = await asyncio.to_thread(transport.submit, str(body.get('id') or ''), str(body.get('text') or ''),
                                            str(body.get('user') or ''), pictures, str(body.get('device') or ''),
                                            str(body.get('quote') or ''), _flag(body.get('returning')),
                                            str(body.get('chat') or ''), str(body.get('about') or ''))
        except PicturesRefused as e:
            return {"error": str(e)}, 400
        if not taken:
            return {"error": "empty message"}, 400
        return {"ok": True}, 200

    @bp.route('/reaction', methods=['POST'])
    async def reaction():
        body = await request.get_json(silent=True) or {}
        try:
            taken = await asyncio.to_thread(transport.react, str(body.get('id') or ''), str(body.get('reaction') or ''),
                                            str(body.get('user') or ''), str(body.get('device') or ''))
        except ReactionRefused as e:
            return {"error": str(e)}, 400
        if not taken:
            return {"error": "no such message"}, 410
        return {"ok": True}, 200

    @bp.route('/stop', methods=['POST'])
    async def stop():
        body = await request.get_json(silent=True) or {}
        transport.interrupt(str(body.get('device') or ''))
        return {"ok": True}, 200

    @bp.route('/approval', methods=['POST'])
    async def approval():
        body = await request.get_json(silent=True) or {}
        decision = body.get('decision')
        if decision not in (DECISION_APPROVE, DECISION_DENY):
            return {"error": "decision must be approve or deny"}, 400
        if not transport.answer_approval(str(body.get('token') or ''), decision):
            return {"error": "no longer pending"}, 410
        return {"ok": True}, 200

    @bp.route('/secret', methods=['POST'])
    async def secret():
        # The value is handed to the hub and nowhere else: never an item, never a log line.
        body = await request.get_json(silent=True) or {}
        value = body.get('value')
        if value is not None and not isinstance(value, str):
            return {"error": "value must be text or null"}, 400
        token = str(body.get('token') or '')
        # The requester's check of the value may take a moment: off the event loop.
        if not await asyncio.to_thread(transport.answer_secret, token, value):
            return {"error": "no longer pending"}, 410
        return {"ok": True}, 200

    @bp.route('/device', methods=['POST'])
    async def device():
        # The key is handed to the registry and nowhere else: never a log line.
        body = await request.get_json(silent=True) or {}
        if 'token' not in body:
            # Left out by mistake it would read as "forget this phone".
            return {"error": "token must be the device token, or null to forget the phone"}, 400
        token = body['token']
        try:
            await asyncio.to_thread(transport.register_device, body.get('device'), token, body.get('environment'),
                                    body.get('key'), body.get('name') or '')
        except DeviceRefused as e:
            info(f"App chat: a phone's registration for notifications was refused: {e}")
            return {"error": str(e)}, 400
        return {"ok": True}, 200

    @bp.route('/chat', methods=['POST'])
    async def new_chat():
        body = await request.get_json(silent=True) or {}
        device = str(body.get('device') or '')
        if _flag(body.get('returning')):
            # Not the button: the app came on screen, and the rule is `Chats.returned`'s.
            return {"chat": transport.returned(device)}, 200
        try:
            return {"chat": transport.new_chat(device)}, 200
        except ChatRefused as e:
            return {"error": str(e)}, 409

    @bp.route('/chats')
    async def chats():
        try:
            before = int(request.args['before']) if request.args.get('before') else None
            limit = int(request.args.get('limit') or 0)
        except ValueError:
            return {"error": "before and limit must be numbers"}, 400
        found, more = transport.chats_before(request.args.get('device', ''), before, limit)
        trace(f"App chat: serving {len(found)} chat(s) before {before if before is not None else 'the end'}")
        return {"chats": found, "more": more}, 200, {"Cache-Control": "no-store"}

    @bp.route('/chat/<chat_id>')
    async def chat(chat_id: str):
        # An archived chat is read from its file: off the event loop.
        found = await asyncio.to_thread(transport.chat, request.args.get('device', ''), chat_id)
        if found is None:
            return {"error": "no such chat"}, 404
        trace(f"App chat: serving chat {chat_id[:8]} with {len(found['items'])} item(s)")
        return found, 200, {"Cache-Control": "no-store"}

    @bp.route('/search')
    async def search():
        try:
            before = int(request.args['before']) if request.args.get('before') else None
            limit = int(request.args.get('limit') or 0)
        except ValueError:
            return {"error": "before and limit must be numbers"}, 400
        # The archive is a file: off the event loop.
        hits, more = await asyncio.to_thread(transport.search, request.args.get('device', ''),
                                             request.args.get('q', ''), before, limit)
        trace(f"App chat: a search answered with {len(hits)} hit(s)" + (", older ones left" if more else ""))
        return {"hits": hits, "more": more}, 200, {"Cache-Control": "no-store"}

    @bp.route('/media/<media_id>')
    async def media(media_id: str):
        # One media folder for every user's list: the owner's transcript serves it all.
        found = await asyncio.to_thread(transport.transcript.media, media_id)
        if found is None:
            return {"error": "no such media"}, 404
        data, content_type = found
        trace(f"App chat: serving {media_id} ({len(data)} bytes)")
        response = Response(data, mimetype=content_type, headers={"Cache-Control": "private, max-age=604800"})
        # A phone's video player asks for byte ranges and plays nothing from a server without them.
        await response.make_conditional(request, accept_ranges=True, complete_length=len(data))
        return response

    @bp.route('/dashboard')
    async def dashboard_boxes():
        # The boxes take the feeds' and the monitor's locks, size the prompt and read the machine's load
        # (an ioreg call on a Mac): off the event loop.
        boxes = await asyncio.to_thread(dashboard)
        shape = [f"{len(box['rows'])} {name}" for name, box in boxes.items()]
        if shape != dashboard_shape:
            dashboard_shape[:] = shape
            trace(f"App dashboard: serving {', '.join(shape)} rows")
        return boxes, 200, {"Cache-Control": "no-store"}

    @bp.route('/memory')
    async def memory_cards():
        if (refusal := memory_refusal(request.args.get('device', ''))) is not None:
            return refusal
        # The cards read the memory's files and take the vault's lock: off the event loop.
        cards = await asyncio.to_thread((memory or MemoryView.shared()).snapshot)
        shape = [f"{len(card['rows'])} {name}" for name, card in cards.items() if card and "rows" in card]
        if shape != memory_shape:
            memory_shape[:] = shape
            trace(f"App memory: serving {', '.join(shape)} rows")
        return cards, 200, {"Cache-Control": "no-store"}

    @bp.route('/memory/<box>/<row>')
    async def memory_document(box: str, row: str):
        if (refusal := memory_refusal(request.args.get('device', ''))) is not None:
            return refusal
        found = await asyncio.to_thread((memory or MemoryView.shared()).document, box, row)
        if found is None:
            return {"error": "no such entry"}, 404
        trace(f"App memory: serving the {box} entry {row} as {len(found['blocks'])} block(s)")
        return found, 200, {"Cache-Control": "no-store"}

    @bp.route('/activity')
    async def activity_rows():
        if (refusal := memory_refusal(request.args.get('device', ''), "activity")) is not None:
            return refusal
        view = activity or ActivityView.shared()
        if not _flag(request.args.get('all')):
            # The rows read the history and the checks' table: off the event loop.
            found = await asyncio.to_thread(view.snapshot)
            shape = [row["id"] for row in found["rows"]]
            if shape != activity_shape:
                activity_shape[:] = shape
                trace(f"App activity: serving {len(shape)} row(s) under the cube")
            return found, 200, {"Cache-Control": "no-store"}
        try:
            before = float(request.args['before']) if request.args.get('before') else None
            limit = int(request.args.get('limit') or 0)
        except ValueError:
            return {"error": "before and limit must be numbers"}, 400
        found = await asyncio.to_thread(view.page, before, limit, request.args.get('kind', ''))
        trace(f"App activity: serving {len(found['rows'])} row(s) of the timeline" + (", older ones left" if found["next"] else ""))
        return found, 200, {"Cache-Control": "no-store"}

    @bp.route('/activity/<row>')
    async def activity_row(row: str):
        if (refusal := memory_refusal(request.args.get('device', ''), "activity")) is not None:
            return refusal
        found = await asyncio.to_thread((activity or ActivityView.shared()).detail, row,
                                        lambda ref: f"/app/activity/file/{ref}")
        if found is None:
            return {"error": "no such activity"}, 404
        trace(f"App activity: serving the row {row} as {len(found['items'])} item(s)")
        return found, 200, {"Cache-Control": "no-store"}

    @bp.route('/activity/file/<check>/<name>')
    async def activity_file(check: str, name: str):
        # Named by the items of a row the owner's device was given, as a chat's media are.
        found = await asyncio.to_thread(CheckRecord.file, check, name)
        if found is None:
            return {"error": "no such file"}, 404
        data, content_type = found
        trace(f"App activity: serving {check}/{name} ({len(data)} bytes)")
        return Response(data, content_type=content_type, headers={"Cache-Control": "private, max-age=604800"})

    def with_routes(listed: list[dict]) -> list[dict]:
        return [photo | {"thumb": f"/app/photos/{photo['id']}/thumb", "url": f"/app/photos/{photo['id']}/file"}
                for photo in listed]

    @bp.route('/photos')
    async def photo_page():
        order, span = request.args.get('sort') or NEW, request.args.get('range') or ALL
        if order not in BROWSED_BY or span not in RANGE_DAYS:
            return {"error": f"sort is one of {', '.join(BROWSED_BY)}, range one of {', '.join(RANGE_DAYS)}"}, 400
        try:
            offset, limit = int(request.args.get('offset') or 0), int(request.args.get('limit') or 0)
        except ValueError:
            return {"error": "offset and limit must be numbers"}, 400
        # A search reads the whole index: off the event loop.
        page = await asyncio.to_thread(photos.page, request.args.get('q', ''), order, span, max(0, offset), limit,
                                       reads_memory(request.args.get('device', '')))
        return page | {"photos": with_routes(page["photos"])}, 200, {"Cache-Control": "no-store"}

    @bp.route('/photos/<int:photo_id>/alike')
    async def photos_alike(photo_id: int):
        order = request.args.get('sort') or NEW
        if order not in BROWSED_BY:
            return {"error": f"sort is one of {', '.join(BROWSED_BY)}"}, 400
        takes = await asyncio.to_thread(photos.alike, photo_id, order)
        if not takes:
            return {"error": "no such photo"}, 404, {"Cache-Control": "no-store"}
        return {"photos": with_routes(takes)}, 200, {"Cache-Control": "no-store"}

    async def photo_bytes(threads: ThreadPoolExecutor, find: Callable[[int], Optional[Path]], photo_id: int):
        path = await asyncio.get_running_loop().run_in_executor(threads, find, photo_id)
        if path is None:
            trace(f"App photos: no {find.__name__} for {photo_id}")
            return {"error": "no such photo"}, 404, {"Cache-Control": "no-store"}
        try:
            # Ranges, as for the chat's media; a clip is never read whole for one of them.
            response = await send_file(path, conditional=True)
        except FileNotFoundError:
            info(f"App photos: the {find.__name__} of {photo_id} was dropped before it could be served")
            return {"error": "no such photo"}, 404, {"Cache-Control": "no-store"}
        response.response.buffer_size = FILE_CHUNK_BYTES
        response.headers["Cache-Control"] = "private, max-age=604800"
        return response

    @bp.route('/photos/<int:photo_id>/thumb')
    async def photo_thumb(photo_id: int):
        return await photo_bytes(thumb_threads, photos.thumbnail, photo_id)

    @bp.route('/photos/<int:photo_id>/file')
    async def photo_file(photo_id: int):
        return await photo_bytes(file_threads, photos.file, photo_id)

    return bp


def register(app, transport: AppTransport, dashboard: Callable[[], dict], memory: Optional[MemoryView] = None,
             activity: Optional[ActivityView] = None, photos: Optional[PhotosView] = None) -> None:
    app.register_blueprint(build_blueprint(transport, dashboard, memory, activity, photos))
    # The limit is the app's, so every route's: never lowered under what another set.
    app.config["MAX_CONTENT_LENGTH"] = max(app.config.get("MAX_CONTENT_LENGTH") or 0, MAX_REQUEST_BYTES)
    on_shutdown(app, transport.end_listeners)
    info("App chat routes registered (/app/events, /app/send, /app/reaction, /app/stop, /app/approval, /app/secret, /app/device, /app/media, /app/dashboard, /app/memory, /app/activity, /app/photos, /app/chat, /app/chats, /app/search).")
