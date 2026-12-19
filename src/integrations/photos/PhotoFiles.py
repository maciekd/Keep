"""The files behind the indexed photos: the library's own JPEGs, and exports where it has none.

Photos keeps a small JPEG of nearly every asset and a larger one of about half of them, videos
included; those are handed out where they lie. Anything else is exported — a still through
`PhotoProcessor`, a clip and its poster frame from iCloud — into a folder of its own, where the
ones used longest ago are dropped above `EXPORTS_MAX_BYTES`. An export is named by the asset's
uuid and not by the photo's id, which another database gives to another photo, and by when the
asset was last edited: after an edit it is exported anew.

A photo that was hidden or deleted in Photos since it was indexed is not handed out, an export of
it neither: the library is asked first, every time."""
import json
import os
import sqlite3
import threading
import time
import weakref
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from assistant.integration import PhotoLibrary
from assistant.tools.ImageAnalyzer import resize_to_jpeg
from common.FloxyDatabase import FloxyDatabase
from common.logging import error, fine, info, trace
from .PhotoProcessor import KIND_VIDEO, PHOTOS_ORIGINALS_DIR, PHOTOS_SQLITE_PATH, PhotoProcessor

LIBRARY_DIR = Path(PHOTOS_SQLITE_PATH).parents[1]
# Under `resources/derivatives`: 360 and 768 px on the short side, upright.
THUMBNAIL_FILE = "masters/{folder}/{uuid}_4_5005_c.jpeg"
LARGE_FILE = "{folder}/{uuid}_1_105_c.jpeg"
THUMBNAIL_MAX_DIM = 640

EXPORTS_MAX_BYTES = 500 * 1024 * 1024
VIDEO_MAX_BYTES = 150 * 1024 * 1024     # what the index takes by default: a clip of five minutes at 720p
SUFFIX_OF = {"image/jpeg": ".jpg", "video/mp4": ".mp4", "video/quicktime": ".mov"}
# An export that failed is not tried again this soon: a grid asks for its tiles at every scroll.
RETRY_SECONDS = 120

# The `+` keeps SQLite on the id's index: on some libraries it took one of the flags' and read for 27 ms.
ASSET_SQL = """SELECT a.ZUUID, a.ZFILENAME, a.ZDIRECTORY, a.ZKIND, m.ZCLOUDMASTERGUID, a.ZCLOUDASSETGUID, a.ZLIBRARYSCOPE,
                      a.ZADJUSTMENTTIMESTAMP
               FROM ZASSET a
               LEFT JOIN ZCLOUDMASTER m ON m.Z_PK = a.ZMASTER
               WHERE a.ZCLOUDASSETGUID = ? AND +a.ZHIDDEN = 0 AND +a.ZTRASHEDSTATE = 0"""


@dataclass(frozen=True)
class Asset:
    uuid: str
    filename: str
    directory: str
    is_video: bool
    cloud_master_guid: Optional[str]
    cloud_asset_guid: str
    library_scope: int
    edited_at: Optional[float]      # None for one as it was taken

    @property
    def record_name(self) -> str:
        return self.cloud_master_guid or self.cloud_asset_guid

    @property
    def export_name(self) -> str:
        return self.uuid if self.edited_at is None else f"{self.uuid}-{self.edited_at:.0f}"


Export = Callable[[], Optional[tuple[bytes, str]]]      # the bytes and their type


class PhotoFiles:
    """What `PhotosIntegration` answers the `PhotoLibrary` contract with."""

    def __init__(self, folder: Optional[Path] = None, max_bytes: int = EXPORTS_MAX_BYTES):
        self._folder = folder or PhotoLibrary.EXPORTS_DIR
        self._max_bytes = max_bytes
        self._guard = threading.Lock()      # over the two dicts and the trimming
        self._locks: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()
        self._failed: dict[str, float] = {}

    def thumbnail(self, photo_id: int) -> Optional[Path]:
        asset = self._asset(photo_id)
        if asset is None:
            return None
        small = self._derivative(THUMBNAIL_FILE, asset.uuid)
        if small is not None:
            fine(f"Photos: the thumbnail of {photo_id} is the library's own")
            return small
        return self._exported(f"{asset.export_name}-thumb", lambda: self._shrunk(asset))

    def picture(self, photo_id: int) -> Optional[Path]:
        asset = self._asset(photo_id)
        return None if asset is None else self._picture_of(asset)

    def video(self, photo_id: int) -> Optional[Path]:
        asset = self._asset(photo_id)
        if asset is None:
            return None
        if not asset.is_video:
            info(f"Photos: {photo_id} is no video")
            return None
        clip = self._exported(f"{asset.export_name}-clip", lambda: self._clip(asset))
        if clip is None and asset.edited_at is not None:
            info(f"Photos: no rendition of the edited video {asset.uuid} from iCloud — its original is not what the owner kept")
            return None
        return clip or self._original_clip(asset)

    @staticmethod
    def library_thumbnails(asset_guids: list[str]) -> dict[str, Path]:
        """asset guid -> the library's own thumbnail, for those that have one: nothing is exported."""
        with closing(sqlite3.connect(f"file:{PHOTOS_SQLITE_PATH}?mode=ro", uri=True)) as conn:
            rows = conn.execute("SELECT ZCLOUDASSETGUID, ZUUID FROM ZASSET WHERE ZCLOUDASSETGUID IN (SELECT value FROM json_each(?)) "
                                "AND +ZHIDDEN = 0 AND +ZTRASHEDSTATE = 0", (json.dumps(asset_guids),)).fetchall()
        paths = {guid: PhotoFiles._derivative(THUMBNAIL_FILE, uuid) for guid, uuid in rows}
        return {guid: path for guid, path in paths.items() if path}

    @staticmethod
    def favorites() -> set[str]:
        """Read from the library each time (3 ms for 88,000 assets), so a heart set or taken back is
        seen at once; none when the library cannot be read."""
        try:
            with closing(sqlite3.connect(f"file:{PHOTOS_SQLITE_PATH}?mode=ro", uri=True)) as conn:
                return {guid for (guid,) in conn.execute(
                    "SELECT ZCLOUDASSETGUID FROM ZASSET WHERE ZFAVORITE = 1 AND ZCLOUDASSETGUID IS NOT NULL")}
        except sqlite3.Error as e:
            error(f"Photos: could not read the favorites: {e}")
            return set()

    # --- The library ---------------------------------------------------------------------------

    @staticmethod
    def _asset(photo_id: int) -> Optional[Asset]:
        photo = FloxyDatabase.get_instance().get_photo_by_id(photo_id)
        if photo is None:
            return None
        try:
            conn = sqlite3.connect(f"file:{PHOTOS_SQLITE_PATH}?mode=ro", uri=True)
            try:
                row = conn.execute(ASSET_SQL, (photo["asset_guid"],)).fetchone()
            finally:
                conn.close()
        except sqlite3.Error as e:
            error(f"Photos: could not look photo {photo_id} up in the library: {e}")
            return None
        if row is None:
            trace(f"Photos: photo {photo_id} is hidden or no longer in the library")
            return None
        uuid, filename, directory, kind, master_guid, asset_guid, scope, edited_at = row
        return Asset(uuid, filename, directory, kind == KIND_VIDEO, master_guid, asset_guid, scope or 0, edited_at)

    @staticmethod
    def _derivative(name: str, uuid: str) -> Optional[Path]:
        path = LIBRARY_DIR / "resources" / "derivatives" / name.format(folder=uuid[0], uuid=uuid)
        return path if path.is_file() else None

    @staticmethod
    def _original_clip(asset: Asset) -> Optional[Path]:
        """The clip as it was taken, when iCloud has no rendition to give and it is on this Mac."""
        path = Path(PHOTOS_ORIGINALS_DIR) / asset.directory / asset.filename
        if PhotoProcessor._icloud_placeholder_type(str(path)) or path.stat().st_size > VIDEO_MAX_BYTES:
            info(f"Photos: the video {asset.uuid} cannot be had: not from iCloud, and its original is not here or too large")
            return None
        info(f"Photos: no rendition of the video {asset.uuid} from iCloud, handing out its original")
        return path

    # --- The exports ---------------------------------------------------------------------------

    def _picture_of(self, asset: Asset) -> Optional[Path]:
        large = self._derivative(LARGE_FILE, asset.uuid)
        if large is not None:
            trace(f"Photos: the picture of {asset.uuid} is the library's own")
            return large
        return self._exported(asset.export_name, lambda: self._still(asset))

    def _shrunk(self, asset: Asset) -> Optional[tuple[bytes, str]]:
        picture = self._picture_of(asset)
        small = resize_to_jpeg(picture.read_bytes(), max_dim=THUMBNAIL_MAX_DIM) if picture else None
        return (small, "image/jpeg") if small else None

    @staticmethod
    def _still(asset: Asset) -> Optional[tuple[bytes, str]]:
        if asset.is_video:
            from .ICloudPhotoDownloader import ICloudPhotoDownloader
            jpeg = ICloudPhotoDownloader.get_instance().download_video_poster(
                asset.record_name, asset.library_scope, cloud_asset_guid=asset.cloud_asset_guid)
        else:
            jpeg = PhotoProcessor._get_image_bytes(
                asset.directory, asset.filename, cloud_master_guid=asset.cloud_master_guid,
                cloud_asset_guid=asset.cloud_asset_guid, library_scope=asset.library_scope)
        return (jpeg, "image/jpeg") if jpeg else None

    @staticmethod
    def _clip(asset: Asset) -> Optional[tuple[bytes, str]]:
        from .ICloudPhotoDownloader import ICloudPhotoDownloader
        return ICloudPhotoDownloader.get_instance().download_video_bytes(
            asset.record_name, asset.library_scope, max_bytes=VIDEO_MAX_BYTES, cloud_asset_guid=asset.cloud_asset_guid)

    def _exported(self, name: str, export: Export) -> Optional[Path]:
        """The kept export called *name*, or a new one. Requests that come together wait for one."""
        with self._guard:
            lock = self._locks.setdefault(name, threading.Lock())
        with lock:
            kept = self._kept(name)
            if kept is not None:
                trace(f"Photos: {name} is in the export folder")
                return kept
            with self._guard:
                failed = self._failed.get(name)
            if failed is not None and time.monotonic() - failed < RETRY_SECONDS:
                trace(f"Photos: {name} could not be exported a moment ago, not tried again yet")
                return None
            started = time.monotonic()
            try:
                exported = export()
                path = self._keep(name, *exported) if exported else None
            except Exception as e:      # iCloud's verdicts (gone, too large, no rendition) and a full disk alike
                info(f"Photos: exporting {name} failed: {type(e).__name__}: {e}")
                path = None
            with self._guard:
                if path is None:
                    self._failed[name] = time.monotonic()
                else:
                    self._failed.pop(name, None)
            if path is None:
                info(f"Photos: {name} could not be exported")
                return None
            info(f"Photos: exported {name} ({path.stat().st_size / 1024:.0f} KB in {time.monotonic() - started:.1f}s)")
        self._trim(path)
        return path

    def _kept(self, name: str) -> Optional[Path]:
        for suffix in SUFFIX_OF.values():
            path = self._folder / f"{name}{suffix}"
            try:
                # When it was last used goes into the access time: the modified one is its ETag.
                os.utime(path, ns=(time.time_ns(), path.stat().st_mtime_ns))
                return path
            except FileNotFoundError:
                continue
        return None

    def _keep(self, name: str, data: bytes, mime_type: str) -> Path:
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self._folder / f"{name}{SUFFIX_OF.get(mime_type, '.mp4')}"
        part = path.with_name(f"{path.name}.part")
        part.write_bytes(data)
        part.replace(path)
        return path

    def _trim(self, newest: Path) -> None:
        """Drop the exports used longest ago until the folder is under its limit, never the one just made."""
        with self._guard:
            files = []
            for path in self._folder.glob("*"):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                files.append((stat.st_atime_ns, stat.st_size, path))
            total, dropped = sum(size for _, size, _ in files), 0
            for _, size, path in sorted(files):
                if total <= self._max_bytes:
                    break
                if path != newest:
                    path.unlink(missing_ok=True)
                    total -= size
                    dropped += 1
        if dropped:
            info(f"Photos: dropped {dropped} export(s) used longest ago, {total / 1024 / 1024:.0f} MB kept")
