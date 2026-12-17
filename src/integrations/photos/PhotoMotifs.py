"""Finds the photos that are takes of one motif, so the app's Photos tab can show them as one.

Two photos are takes of one motif when they were taken close in time and look alike. Alike is
measured by Apple's Vision: a print of each thumbnail, 768 numbers of length 1, worked out on this
Mac in about 2 ms. A photo joins the motif whose prints' mean is nearest, within a limit
(`MotifRule`); against the mean and not the last take, or a slow pan would chain a whole evening into one.

No motif reaches across `max_gap` seconds without a photo, so the library falls into sessions that
are grouped each on its own: a new photo means doing its session again, and the prints need not be
stored. That runs on a thread of its own and not in the feed's fetch, which may wait for the LLM for
hours while a library is being indexed. A video, and a photo without a thumbnail, is always a motif
of its own."""
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from common.FloxyDatabase import FloxyDatabase
from common.logging import error, info, trace

PHOTOS_PER_RUN = 1500
THREADS = 4
# The prints of the latest sessions: photos arrive one by one, and each has its session done again.
PRINTS_KEPT = 3000
PAUSE_SECONDS, POLL_SECONDS, RETRY_SECONDS = 0.5, 10, 600      # after a share, when done, after a failure
STOP_SECONDS = 5


@dataclass(frozen=True)
class MotifRule:
    """When a photo is another take of a motif: its print is within a limit of the motif's mean, and the
    limit shrinks with the time since the motif's latest take. Two random photos are about 1.05 apart,
    two of a burst 0.25. The owner chose the numbers in `tools/photo_motifs_tuner`; a change of them
    takes a migration that empties `photo_motifs`, as the one to schema version 4 does."""
    max_distance: float = 0.33
    max_gap: float = 60         # seconds since the motif's latest take
    closeness: float = 0.1      # added to the limit right after that take, taken off it at `max_gap`

    def limits(self, apart: np.ndarray) -> np.ndarray:
        """The limit for each motif, by the seconds since its latest take."""
        return self.max_distance + self.closeness * (1 - 2 * np.log1p(apart) / np.log1p(self.max_gap))


class PhotoMotifs:
    """Keeps the `photo_motifs` table in step with the index."""

    def __init__(self, thumbnails: Callable[[list[str]], dict[str, Path]]):
        self._thumbnails = thumbnails       # asset guids -> the files there are
        self._prints: OrderedDict[int, np.ndarray] = OrderedDict()
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Keep the table in step from a thread of its own, until `stop`."""
        self.stop()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stopped,), name="PhotoMotifs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=STOP_SECONDS)
            self._thread = None

    def _run(self, stopped: threading.Event) -> None:
        pause = 0.0
        while not stopped.wait(pause):
            try:
                pause = PAUSE_SECONDS if self.catch_up() else POLL_SECONDS
            except Exception as e:      # the photos are shown one by one until it works
                pause = RETRY_SECONDS
                error(f"Photos: finding the takes of one motif failed, next try in {RETRY_SECONDS // 60} min: "
                      f"{type(e).__name__}: {e}")

    def catch_up(self) -> int:
        """Group the sessions that have a photo without a motif, up to `PHOTOS_PER_RUN` photos, and
        tell how many photos are left."""
        database = FloxyDatabase.get_instance()
        if not database.count_photos_without_motif():
            return 0
        started, batch = time.monotonic(), []
        # Newest first: what the tab opens on.
        for session in reversed(self.sessions(database.get_photos_by_time())):
            if any(photo["motif"] is None for photo in session):
                batch.append(session)
                if sum(map(len, batch)) >= PHOTOS_PER_RUN:
                    break
        prints = self._prints_of([photo for session in batch for photo in session if not photo["is_video"]])
        motifs = {}
        for session in batch:
            for takes in self.group(session, prints):
                motifs |= dict.fromkeys(takes, min(takes))
        database.set_photo_motifs(motifs)
        left = database.count_photos_without_motif()
        info(f"Photos: {len(motifs)} photo(s) are {len(set(motifs.values()))} motif(s), {len(batch)} session(s) in "
             f"{time.monotonic() - started:.1f}s, {left} photo(s) left")
        return left

    @staticmethod
    def sessions(photos: list[dict], max_gap: float = MotifRule.max_gap) -> list[list[dict]]:
        """*photos*, in the order they were taken, cut where none was taken for *max_gap* seconds."""
        sessions = []
        for photo in photos:
            if sessions and photo["creation_date"] - sessions[-1][-1]["creation_date"] <= max_gap:
                sessions[-1].append(photo)
            else:
                sessions.append([photo])
        return sessions

    @staticmethod
    def group(session: list[dict], prints: dict[int, np.ndarray], rule: MotifRule = MotifRule()) -> list[list[int]]:
        """The photo ids of a session, one list for each motif."""
        motifs, alone, latest = [], [], []
        means = np.empty((len(session), len(next(iter(prints.values()), ()))), dtype=np.float32)
        for photo in session:
            photo_id, taken = photo["id"], photo["creation_date"]
            if photo_id not in prints:
                alone.append([photo_id])
                continue
            own, count = prints[photo_id], len(motifs)
            apart = taken - np.array(latest, dtype=float)
            near = np.flatnonzero(apart <= rule.max_gap)      # the motifs still open
            # How far outside its limit each is; the photo joins the one it is deepest inside.
            outside = np.linalg.norm(means[near] - own, axis=1) - rule.limits(apart[near])
            nearest = int(near[outside.argmin()]) if len(near) else None
            if nearest is None or outside.min() > 0:
                motifs.append([photo_id])
                latest.append(taken)
                means[count] = own
                continue
            motifs[nearest].append(photo_id)
            latest[nearest] = taken
            means[nearest] += (own - means[nearest]) / len(motifs[nearest])
        return motifs + alone

    def _prints_of(self, photos: list[dict]) -> dict[int, np.ndarray]:
        prints = {photo["id"]: self._prints[photo["id"]] for photo in photos if photo["id"] in self._prints}
        missing = [photo for photo in photos if photo["id"] not in prints]
        paths = self._thumbnails([photo["asset_guid"] for photo in missing]) if missing else {}
        todo = [(photo["id"], paths[photo["asset_guid"]]) for photo in missing if photo["asset_guid"] in paths]
        with ThreadPoolExecutor(THREADS, thread_name_prefix="PhotoMotifs") as threads:
            made = threads.map(feature_print, [path for _, path in todo])
            new = {photo_id: own for (photo_id, _), own in zip(todo, made) if own is not None}
        if len(new) < len(missing):
            info(f"Photos: {len(missing) - len(new)} photo(s) have no thumbnail to compare, each stays by itself")
        trace(f"Photos: {len(new)} print(s) made, {len(prints)} at hand")
        self._prints |= new
        while len(self._prints) > PRINTS_KEPT:
            self._prints.popitem(last=False)
        return prints | new


def feature_print(path: Path) -> Optional[np.ndarray]:
    """Vision's print of the picture, or None for a file it cannot read."""
    import objc
    import Vision
    from Foundation import NSURL
    with objc.autorelease_pool():
        request = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
        # The second revision's prints have length 1; another's distances would mean something else.
        request.setRevision_(Vision.VNGenerateImageFeaturePrintRequestRevision2)
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)
        done, problem = handler.performRequests_error_([request], None)
        if not done or not request.results():
            trace(f"Photos: no print of {path.name}: {problem}")
            return None
        return np.frombuffer(bytes(request.results()[0].data()), dtype=np.float32).copy()
