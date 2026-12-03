"""The people who use the Keep app, and which device is whose (`docs/plans/APP_USERS_PLAN.md`).

There are no accounts: a user is the name typed into the app's settings, found again by that
name (trimmed, without case) and made the first time it is seen. What this adds to the name
is an id — the conversation and the transcript hang off it — and the place a real identity
later plugs into.

The owner is built in and has no record: whoever `owner_name` names (read at every
question, so a change needs no restart), and every request that carries no name. Its id is
`FIRST_OWNER` — there is one owner for now, and everybody else is a household member. This
is routing, not security: whoever reaches the address can type the owner's name.

A device is linked to a user when it opens its event stream, and at no other time; a device
with no link is the owner's — so an app from before users, which names no device on its
stream, is the owner's in every respect.

No hub and no Quart in here. The file is `<directory>/app_users.json`."""
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from common.ConfigManager import config
from common.logging import error, info, trace

FILE_NAME = "app_users.json"
FIRST_OWNER = ""        # the id of the owner, the one user that needs no record
MAX_USERS = 16          # the one whose devices were away longest leaves first, with its chat
MAX_LINKS = 64          # devices remembered; a household's phones, tablets and Macs many times over
NAME_CHARS = 40
_DEVICE = re.compile(r"^[A-Za-z0-9-]{8,64}$")    # the app's own id of a device, as `Devices` takes it


def is_device(device: str) -> bool:
    """Whether *device* is an id a device can be linked by."""
    return bool(_DEVICE.match(str(device or "")))


def shown(name: str) -> str:
    """A name as it is kept: one line, single spaces, no longer than a name is."""
    return " ".join(str(name or "").split())[:NAME_CHARS].strip()


def key(name: str) -> str:
    """What a name is found by."""
    return shown(name).casefold()


@dataclass
class User:
    id: str
    name: str           # as first typed
    at: float = 0.0     # when the name was first seen
    used: float = 0.0   # when a device last opened this user's list

    def __str__(self) -> str:
        return f"{self.name} [{self.id[:8]}]"


class Users:
    """The registry; `directory` None keeps nothing on disk. `created` and `dropped` are
    called, outside the lock, with each user that is made and each that leaves — whoever
    holds something of theirs opens it or lets go of it."""

    def __init__(self, directory: Optional[Path] = None, clock: Callable[[], float] = time.time):
        self._path = Path(directory) / FILE_NAME if directory is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._users: dict[str, User] = {}
        self._links: dict[str, str] = {}    # device id → user id, the device linked longest ago first
        self.created: Callable[[User], None] = lambda user: None
        self.dropped: Callable[[User], None] = lambda user: None
        self._load()

    # --- who ----------------------------------------------------------------------------------

    def resolve(self, name: str) -> str:
        """The id of the user called *name*, made when the name is new; `FIRST_OWNER` for no
        name and for the owner's."""
        wanted = key(name)
        if not wanted or wanted == key(config.get_owner_name()):
            return FIRST_OWNER
        leaving = []
        with self._lock:
            known = next((user for user in self._users.values() if key(user.name) == wanted), None)
            if known is not None:
                return known.id
            now = self._clock()
            user = User(uuid.uuid4().hex, shown(name), at=now, used=now)
            self._users[user.id] = user
            while len(self._users) > MAX_USERS:
                oldest = min((u for u in self._users.values() if u.id != user.id), key=lambda u: u.used)
                leaving.append(self._remove(oldest.id))
            self._save()
        info(f"App users: {user} is new — a chat of their own from now on ({len(self._users)} user(s) beside the owner)")
        for gone in leaving:
            info(f"App users: {gone} leaves with their chat, more than {MAX_USERS} users are known")
            self.dropped(gone)
        self.created(user)
        return user.id

    def get(self, user_id: str) -> Optional[User]:
        with self._lock:
            return self._users.get(user_id)

    def all(self) -> list[User]:
        with self._lock:
            return list(self._users.values())

    def name_of(self, user_id: str) -> str:
        """The server's spelling of a user's name; the owner's for the owner themselves and for an
        id nobody has any more."""
        user = self.get(user_id)
        return user.name if user is not None else config.get_owner_name()

    def drop(self, user_id: str, why: str) -> bool:
        """The user leaves, and its devices are the owner's again. False for an id that
        is nobody's."""
        with self._lock:
            user = self._remove(user_id)
            if user is not None:
                self._save()
        if user is None:
            trace(f"App users: no user [{str(user_id)[:8]}] to drop")
            return False
        info(f"App users: {user} dropped — {why}")
        self.dropped(user)
        return True

    def _remove(self, user_id: str) -> Optional[User]:
        # Caller holds _lock.
        user = self._users.pop(user_id, None)
        if user is not None:
            self._links = {device: linked for device, linked in self._links.items() if linked != user_id}
        return user

    # --- devices ------------------------------------------------------------------------------

    def link(self, device: str, user_id: str) -> bool:
        """The device *device* is *user_id*'s from now on, and that user was just here. False
        for what is no device id, and for a user nobody is: nothing is linked then."""
        device = str(device or "")
        if not is_device(device):
            trace("App users: a stream named no device, or one that is no id — nothing linked")
            return False
        with self._lock:
            user = self._users.get(user_id)
            if user_id != FIRST_OWNER and user is None:
                trace(f"App users: no user [{user_id[:8]}] to link the device [{device[:8]}] to")
                return False
            before = self._links.pop(device, FIRST_OWNER)
            if user is not None:
                user.used = self._clock()
                self._links[device] = user_id
                while len(self._links) > MAX_LINKS:
                    del self._links[next(iter(self._links))]
            self._save()
        if before != user_id:
            info(f"App users: the device [{device[:8]}] is {self.name_of(user_id)}'s now"
                 f"{'' if user is not None else ' (the owner)'}")
        else:
            trace(f"App users: the device [{device[:8]}] is still {self.name_of(user_id)}'s")
        return True

    def of(self, device: str) -> str:
        """Whose the device is: the owner's (`FIRST_OWNER`) when it was never linked."""
        with self._lock:
            return self._links.get(str(device or ""), FIRST_OWNER)

    def linked(self, user_id: str) -> bool:
        """Whether a device is this user's."""
        with self._lock:
            return user_id in self._links.values()

    # --- the file -----------------------------------------------------------------------------

    def wiped(self) -> None:
        """`//wipe`: nobody is known and nothing is kept on disk for the rest of this run."""
        with self._lock:
            count, path = len(self._users), self._path
            self._users, self._links, self._path = {}, {}, None
            if path is not None:
                path.unlink(missing_ok=True)
        info(f"App users: wiped, {count} user(s) forgotten and nothing kept until the next start")

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            trace("App users: no user file on disk yet")
            return
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
            users = {u["id"]: User(**u) for u in saved["users"]}
            links = {str(device): str(user) for device, user in saved["links"].items() if user in users}
        except Exception as e:
            error(f"App users: {self._path.name} cannot be read ({type(e).__name__}: {e}) — starting with the owner "
                  f"alone, each name is a new user when its app connects")
            return
        self._users, self._links = users, links
        info(f"App users: {len(users)} user(s) and {len(links)} device link(s) loaded")

    def _save(self) -> None:
        # Caller holds _lock.
        if self._path is None:
            return
        state = {"users": [asdict(user) for user in self._users.values()], "links": self._links}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            scratch = self._path.with_suffix(".tmp")
            scratch.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(scratch, self._path)
        except OSError as e:
            error(f"App users: could not write {self._path.name}: {e}")
