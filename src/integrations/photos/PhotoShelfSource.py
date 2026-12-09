"""The Photos library as a source of the file shelf: `photo#42` names a library photo or video
wherever a command takes files.

Nothing of the library is copied ahead of time. A photo is exported when a command is handed
its id, the way `show_photo` exports it — a still as a JPEG, a video as its MP4 rendition — and
is from then on a file in transit like any other (docs/plans/FILE_SHELF_PLAN.md)."""
from typing import Optional

from assistant.FileShelf import FILE_MAX_BYTES, FileShelf, ShelfFile
from common.logging import info, trace

PREFIX = "photo"
ORIGIN = "the Photos library"
# One request resolves its files more than once (the approval card, then the command; a look,
# then a send) and an export can be a download from iCloud: the copy just shelved is handed
# back instead. Not for longer — a photo edited in the library must not go out as it was.
REUSE_SECONDS = 10 * 60
CAPTION_MAX_CHARS = 80


class PhotoShelfSource:
    """Answers the shelf for the ids `search_photos` lists, while the integration is built."""

    def __init__(self, shelf: Optional[FileShelf] = None):
        self._shelf = shelf or FileShelf.shared()

    def register(self) -> None:
        self._shelf.register_source(PREFIX, self.fetch)

    def unregister(self) -> None:
        self._shelf.unregister_source(PREFIX)

    def fetch(self, number: str) -> Optional[tuple[bytes, str, str, str]]:
        """The bytes, name, type and origin of library photo *number*, or None for an id the
        index does not know, an asset that could not be exported and one over the shelf's size."""
        from .PhotosCommands import PhotosCommands   # the commands import the assistant's dispatch

        photo_id = int(number)
        origin = f"{ORIGIN} ({PREFIX}#{photo_id})"
        recent = self._recent(origin)
        if recent is not None:
            return recent
        payload, problem = PhotosCommands._prepare_photo_send_payload(photo_id, poster=False)
        if problem:
            info(f"Photos: {PREFIX}#{photo_id} not shelved — "
                 f"{PhotosCommands._format_single_photo_error(photo_id, problem)}")
            return None
        if len(payload.data) > FILE_MAX_BYTES:
            info(f"Photos: {PREFIX}#{photo_id} is {len(payload.data)} bytes, over the {FILE_MAX_BYTES} "
                 f"the shelf takes — not shelved")
            return None
        video = payload.kind == "video"
        name = f"video-{photo_id}.mp4" if video else f"photo-{photo_id}.jpg"
        caption = " ".join((payload.caption or "").split())[:CAPTION_MAX_CHARS]
        info(f"Photos: exported {PREFIX}#{photo_id} for the shelf ({payload.kind}, {len(payload.data)} bytes)")
        return payload.data, name, "video/mp4" if video else "image/jpeg", f"{origin}: {caption}" if caption else origin

    def _recent(self, origin: str) -> Optional[tuple[bytes, str, str, str]]:
        """What the shelf holds of this photo from the last `REUSE_SECONDS`, as a fetch's answer."""
        kept: Optional[ShelfFile] = next(
            (f for f in self._shelf.files() if f.origin.startswith(origin) and self._shelf.age(f) < REUSE_SECONDS),
            None)
        if kept is None:
            return None
        try:
            data = kept.data()
            trace(f"Photos: {kept.ref} was exported from the library a moment ago — not exported again")
            return data, kept.name, kept.mime_type, kept.origin
        except OSError as e:
            trace(f"Photos: {kept.ref} could not be read back ({e}), exporting again")
            return None
