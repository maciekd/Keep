"""The file shelf keeps every file the assistant met for a week under a short id, so a command can pass it on.

A command that meets a file (a mail's attachment, a screenshot, a picture sent in a chat) puts
its bytes here and names the id — `file#7` — in the text it hands the model; a command that
takes a file takes the id. `docs/plans/FILE_SHELF_PLAN.md` is the design.

On disk it is `cache/shelf/<N>-<safe name>` beside `index.json` (the counter and, per file: name,
type, size, origin, when put, content hash), all owner-only, the index written whole and
renamed. The counter only rises, so an id is never reused. The same bytes put again keep their
id and start their clock again. A file is kept `KEEP_DAYS`, the shelf holds `TOTAL_MAX_BYTES`
(the oldest go first) and no file over `FILE_MAX_BYTES`; it is cleaned at every `put` and at
start, and `get` checks the age itself, so there is no timer.

An integration answers for ids of its own (`photo#42`) through `register_source`: `get` asks
it, puts the bytes and hands back the file.

`KEEP_FILE_SHELF_DIR` moves the folder, for the tests alone (the unit conftest sets it). The
module imports nothing above `common`.
"""
import hashlib
import json
import mimetypes
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from common import PrivateFile
from common.Paths import CACHE_DIR
from common.logging import error, info, trace

FOLDER_ENV = "KEEP_FILE_SHELF_DIR"
INDEX_NAME = "index.json"
PREFIX = "file"
KEEP_DAYS = 7
KEEP_SECONDS = KEEP_DAYS * 24 * 3600
TOTAL_MAX_BYTES = 5 * 1024 ** 3
FILE_MAX_BYTES = 50 * 1024 * 1024
NAME_MAX_CHARS = 80

KIND_IMAGE, KIND_VIDEO, KIND_PDF, KIND_TEXT, KIND_OTHER = "image", "video", "pdf", "text", "other"
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml", "application/csv")
_TEXT_EXTENSIONS = (".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml", ".log", ".html", ".htm", ".ics", ".vcf")

_UNTYPED = "application/octet-stream"
_REF = re.compile(r"(?<![\w#])([A-Za-z]+)#(\d+)\b")
_SEPARATORS = re.compile(r"[\s,;]+")
# What the shelf reads of an index entry, and as what.
_ENTRY = {"name": str, "type": str, "size": int, "origin": str, "put": (int, float), "hash": str, "stored": str}
# What could end a bracket, a link or a line in the text a label stands in.
_LABEL_UNSAFE = re.compile(r"[\x00-\x1f\x7f()\[\]<>`\"]+")
_DISK_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

# What a source hands back for an id of its own: the bytes, a name, a MIME type and the origin.
Sourced = tuple[bytes, str, str, str]


def folder() -> Path:
    return Path(os.environ.get(FOLDER_ENV) or CACHE_DIR / "shelf")


def _sniffed_type(data: bytes) -> str:
    """The MIME type a file's first bytes give away; "" for the ones that give none."""
    head = data[:16]
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp":
        return "image/heic" if head[8:12] in (b"heic", b"heix", b"mif1", b"msf1") else "video/mp4"
    return ""


def size_words(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.1f} MB"
    return f"{max(1, round(size / 1024))} KB"


@dataclass(frozen=True)
class ShelfFile:
    """One file on the shelf. `data()` reads it; `label()` is the one wording of it."""
    number: int
    name: str
    mime_type: str
    size: int
    origin: str
    put_at: float
    path: Path

    @property
    def ref(self) -> str:
        return f"{PREFIX}#{self.number}"

    @property
    def kind(self) -> str:
        """What can be done with it: `image`, `video`, `pdf`, `text` or `other`."""
        mime, extension = self.mime_type.lower(), Path(self.name).suffix.lower()
        untyped = mime in ("", _UNTYPED)
        if mime.startswith("image/"):
            return KIND_IMAGE
        if mime.startswith("video/"):
            return KIND_VIDEO
        if mime == "application/pdf" or (extension == ".pdf" and untyped):
            return KIND_PDF
        if mime.startswith("text/") or mime in _TEXT_TYPES or (extension in _TEXT_EXTENSIONS and untyped):
            return KIND_TEXT
        return KIND_OTHER

    @property
    def type_word(self) -> str:
        """The type as a person reads it: the extension (PDF, PNG), else the MIME subtype."""
        extension = Path(self.name).suffix.lstrip(".")
        if extension:
            return extension.upper()
        return self.mime_type.split("/")[-1].upper() or "file"

    def data(self) -> bytes:
        return self.path.read_bytes()

    def described(self) -> str:
        """The file without its id, for a person: `invoice.pdf (PDF, 212 KB)`."""
        name = _LABEL_UNSAFE.sub(" ", self.name).strip() or "file"
        return f"{name} ({self.type_word}, {size_words(self.size)})"

    def label(self) -> str:
        """`file#7: invoice.pdf (PDF, 212 KB)` — how every result names a file."""
        return f"{self.ref}: {self.described()}"


class FileShelf:
    """The files in transit, over one folder. `shared()` is the process's own; a test builds
    one over a tmp folder and a clock of its own."""
    _shared: Optional["FileShelf"] = None
    _shared_lock = threading.Lock()

    def __init__(self, directory: Optional[Path] = None, clock: Callable[[], float] = time.time):
        self._folder = Path(directory) if directory else folder()
        self._clock = clock
        self._lock = threading.RLock()
        self._sources: dict[str, Callable[[str], Optional[Sourced]]] = {}
        self._counter = 0
        self._files: dict[int, dict] = {}
        with self._lock:
            # A shelf that came up without its index writes one before it cleans: the counter
            # it worked out from the files' names must outlive the files.
            if not self._load() and self._counter:
                self._save()
            if self._clean():
                self._save()

    @classmethod
    def shared(cls) -> "FileShelf":
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    @classmethod
    def wiped(cls) -> None:
        """`//wipe` has just deleted the folder: the process's shelf lets go of what it held."""
        with cls._shared_lock:
            shelf = cls._shared
        if shelf is None:
            trace("File shelf: wiped before anything was shelved, nothing held in memory")
            return
        with shelf._lock:
            info(f"File shelf: wiped, letting go of {len(shelf._files)} file(s)")
            shelf._files = {}
            shelf._counter = 0

    @property
    def directory(self) -> Path:
        return self._folder

    # --- putting ----------------------------------------------------------------------------

    def put(self, data: bytes, name: str = "", mime_type: str = "", origin: str = "") -> Optional[ShelfFile]:
        """*data* on the shelf: the file, or None when it is empty, over `FILE_MAX_BYTES` or
        could not be written. Never raises — shelving must not cost a command its result."""
        try:
            return self._put(bytes(data or b""), (name or "").strip(), (mime_type or "").strip(), (origin or "").strip())
        except Exception as e:
            error(f"File shelf: could not shelve {name!r} ({type(e).__name__}: {e})")
            return None

    def _put(self, data: bytes, name: str, mime_type: str, origin: str) -> Optional[ShelfFile]:
        if not data:
            trace(f"File shelf: {name!r} is empty, not shelved")
            return None
        if len(data) > FILE_MAX_BYTES:
            info(f"File shelf: {name!r} is {size_words(len(data))}, over the {size_words(FILE_MAX_BYTES)} "
                 f"a file may be — not shelved")
            return None
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            self._clean()
            known = next((n for n, entry in self._files.items() if entry["hash"] == digest), None)
            if known is not None:
                entry = self._files[known]
                entry["put"] = self._clock()
                entry["origin"] = entry["origin"] or origin
                self._save()
                trace(f"File shelf: {name!r} is {PREFIX}#{known} already, its clock starts again")
                return self._file(known)
            mime_type = mime_type.split(";")[0].strip().lower()
            if mime_type in ("", _UNTYPED):
                mime_type = mimetypes.guess_type(name)[0] or _sniffed_type(data) or mime_type
            name = self._named(name, mime_type)
            self._counter += 1
            number = self._counter
            stored = f"{number}-{_DISK_UNSAFE.sub('_', name).strip('._') or 'file'}"
            self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self._folder / stored, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PrivateFile.OWNER_ONLY)
            with os.fdopen(fd, "wb") as out:
                out.write(data)
            self._files[number] = {"name": name, "type": mime_type, "size": len(data), "origin": origin,
                                   "put": self._clock(), "hash": digest, "stored": stored}
            self._make_room(keep=number)
            self._save()
            shelved = self._file(number)
            info(f"File shelf: {shelved.label()} shelved" + (f", from {origin}" if origin else ""))
            return shelved

    @staticmethod
    def _named(name: str, mime_type: str) -> str:
        name = Path(name.replace("\\", "/")).name.strip()[:NAME_MAX_CHARS]
        if name:
            return name
        stem = {"image": "photo", "video": "video"}.get(mime_type.split("/")[0], "file")
        extension = {"image/jpeg": ".jpg"}.get(mime_type) or mimetypes.guess_extension(mime_type) or ""
        return stem + extension

    # --- getting ----------------------------------------------------------------------------

    def register_source(self, prefix: str, fetch: Callable[[str], Optional[Sourced]]) -> None:
        """Ids `<prefix>#N` are *fetch*'s to answer: it is handed N and returns the bytes, a
        name, a MIME type and the origin, or None for an id it does not know."""
        prefix = prefix.strip().lower()
        if prefix == PREFIX:
            raise ValueError(f"'{PREFIX}' is the shelf's own prefix")
        self._sources[prefix] = fetch
        info(f"File shelf: ids {prefix}#N are answered by a source")

    def unregister_source(self, prefix: str) -> None:
        if self._sources.pop(prefix.strip().lower(), None):
            info(f"File shelf: ids {prefix}#N are no longer answered")

    def get(self, ref: str) -> Optional[ShelfFile]:
        """The file `file#7` or `7` names, or the one a registered source fetches for an id of
        its own; None when there is none or it is no longer kept."""
        parsed = self._parsed(ref)
        if parsed is None:
            trace(f"File shelf: {ref!r} is not an id")
            return None
        prefix, number = parsed
        if prefix != PREFIX:
            return self._sourced(prefix, number)
        with self._lock:
            entry = self._files.get(number)
            if entry is None or self._expired(entry) or not (self._folder / entry["stored"]).is_file():
                trace(f"File shelf: {PREFIX}#{number} is not on the shelf")
                return None
            return self._file(number)

    def _sourced(self, prefix: str, number: int) -> Optional[ShelfFile]:
        fetch = self._sources.get(prefix)
        if fetch is None:
            trace(f"File shelf: nothing answers for {prefix}#{number}")
            return None
        try:
            found = fetch(str(number))
        except Exception as e:
            error(f"File shelf: the source of {prefix}#{number} failed ({type(e).__name__}: {e})")
            return None
        if not found:
            info(f"File shelf: the source of {prefix}# knows no {prefix}#{number}")
            return None
        data, name, mime_type, origin = found
        return self.put(data, name, mime_type, origin)

    def _parsed(self, ref: str) -> Optional[tuple[str, int]]:
        token = (ref or "").strip().strip("\"'`()[]")
        if token.isdigit():
            return PREFIX, int(token)
        match = _REF.fullmatch(token)
        if match is None:
            return None
        return match.group(1).lower(), int(match.group(2))

    def _known_prefix(self, prefix: str) -> bool:
        return prefix == PREFIX or prefix in self._sources

    def refs(self, text: str) -> list[str]:
        """The ids in *text* — the shelf's own and those of the registered sources — in the
        order they stand, each once."""
        found = [f"{m.group(1).lower()}#{int(m.group(2))}" for m in _REF.finditer(text or "")
                 if self._known_prefix(m.group(1).lower())]
        return list(dict.fromkeys(found))

    def is_refs(self, text: str) -> bool:
        """Whether *text* is nothing but ids — the shape a files argument has."""
        tokens = [t for t in _SEPARATORS.split((text or "").strip().strip("\"'")) if t]
        return bool(tokens) and all(
            (m := _REF.fullmatch(t)) is not None and self._known_prefix(m.group(1).lower()) for t in tokens)

    def resolve(self, argument: str) -> tuple[list[ShelfFile], str]:
        """A command's `files` argument as its files, or the sentence to answer with: every
        id must name a file that is kept. The files are empty exactly when the sentence is not."""
        tokens = [t for t in _SEPARATORS.split((argument or "").strip()) if t.strip("\"'`")]
        if not tokens:
            return [], f"no file named: a file is given by its id ({PREFIX}#N)."
        files: dict[str, ShelfFile] = {}
        for token in tokens:
            parsed = self._parsed(token)
            if parsed is None or not self._known_prefix(parsed[0]):
                return [], f"'{token.strip(chr(34))}' is not a file id (an id looks like {PREFIX}#7)."
            found = self.get(token)
            if found is None:
                return [], self._why_not(*parsed)
            files[found.ref] = found
        return list(files.values()), ""

    def _why_not(self, prefix: str, number: int) -> str:
        if prefix != PREFIX:
            return f"{prefix}#{number} could not be fetched."
        with self._lock:
            ever = 0 < number <= self._counter
        if ever:
            return f"{PREFIX}#{number} is no longer kept (files are kept {KEEP_DAYS} days)."
        return f"there is no {PREFIX}#{number}."

    def files(self) -> list[ShelfFile]:
        """Everything on the shelf, the newest first."""
        with self._lock:
            live = [n for n, entry in self._files.items() if not self._expired(entry)]
            return sorted((self._file(n) for n in live), key=lambda f: f.put_at, reverse=True)

    def age(self, file: ShelfFile) -> float:
        """Seconds since *file* was put, by the shelf's clock."""
        return max(0.0, self._clock() - file.put_at)

    # --- keeping ----------------------------------------------------------------------------

    def _file(self, number: int) -> ShelfFile:
        entry = self._files[number]
        return ShelfFile(number=number, name=entry["name"], mime_type=entry["type"], size=entry["size"],
                         origin=entry["origin"], put_at=entry["put"], path=self._folder / entry["stored"])

    def _expired(self, entry: dict) -> bool:
        return self._clock() - entry["put"] > KEEP_SECONDS

    def _drop(self, number: int, why: str) -> None:
        entry = self._files.pop(number)
        try:
            (self._folder / entry["stored"]).unlink(missing_ok=True)
        except OSError as e:
            error(f"File shelf: could not delete {entry['stored']}: {e}")
        info(f"File shelf: {PREFIX}#{number} ({entry['name']}) dropped — {why}")

    def _clean(self) -> bool:
        """Drops what is past its time or lost its file, and what lies in the folder unlisted.
        True when the index changed. The caller holds the lock."""
        before = len(self._files)
        for number in [n for n, entry in self._files.items() if self._expired(entry)]:
            self._drop(number, f"older than {KEEP_DAYS} days")
        for number in [n for n, entry in self._files.items() if not (self._folder / entry["stored"]).is_file()]:
            self._drop(number, "its file is gone")
        if self._folder.is_dir():
            listed = {entry["stored"] for entry in self._files.values()} | {INDEX_NAME}
            for stray in [p for p in self._folder.iterdir() if p.is_file() and p.name not in listed]:
                info(f"File shelf: {stray.name} is in no index, deleted")
                stray.unlink(missing_ok=True)
        return self._make_room() or len(self._files) != before

    def _make_room(self, keep: Optional[int] = None) -> bool:
        """The oldest files go until the shelf is under `TOTAL_MAX_BYTES`; never *keep*."""
        total = sum(entry["size"] for entry in self._files.values())
        dropped = False
        for number in sorted(self._files, key=lambda n: self._files[n]["put"]):
            if total <= TOTAL_MAX_BYTES:
                break
            if number == keep:
                continue
            total -= self._files[number]["size"]
            self._drop(number, f"the shelf is over {size_words(TOTAL_MAX_BYTES)}")
            dropped = True
        return dropped

    def _load(self) -> bool:
        """Reads the index; False when there was none to read or not all of it could be."""
        index = self._folder / INDEX_NAME
        if not index.is_file():
            self._counter = self._highest_on_disk()
            trace(f"File shelf: no index in {self._folder}, starting at {self._counter}")
            return False
        try:
            stored = json.loads(index.read_text())
            self._counter = int(stored["counter"])
            listed = dict(stored["files"].items())
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            # An id must never be handed out twice: the counter starts above every file there is.
            self._files = {}
            self._counter = self._highest_on_disk()
            error(f"File shelf: the index could not be read ({type(e).__name__}: {e}); the shelf starts empty "
                  f"at {self._counter}")
            return False
        self._files = {int(number): entry for number, entry in listed.items() if self._whole(number, entry)}
        if len(self._files) < len(listed):
            # Their files go as strays with the next clean: the counter stays above those too.
            self._counter = max(self._counter, self._highest_on_disk(), *self._files)
            error(f"File shelf: {len(listed) - len(self._files)} index entry(ies) of another shape left out, "
                  f"{len(self._files)} file(s) kept, the next id is {PREFIX}#{self._counter + 1}")
            return False
        info(f"File shelf: {len(self._files)} file(s) in {self._folder}, the next id is {PREFIX}#{self._counter + 1}")
        return True

    @staticmethod
    def _whole(number: str, entry) -> bool:
        """Whether an index entry is one the shelf wrote: its fields, and a file of the folder's own."""
        return (number.isdecimal() and isinstance(entry, dict)
                and all(isinstance(entry.get(key), kind) for key, kind in _ENTRY.items())
                and entry["stored"] == Path(entry["stored"]).name != "")

    def _highest_on_disk(self) -> int:
        if not self._folder.is_dir():
            return 0
        numbers = [int(m.group(1)) for p in self._folder.iterdir() if (m := re.match(r"(\d+)-", p.name))]
        return max(numbers, default=0)

    def _save(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        PrivateFile.write(self._folder / INDEX_NAME, json.dumps(
            {"counter": self._counter, "files": {str(n): entry for n, entry in self._files.items()}}, indent=1))
