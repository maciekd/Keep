#!/usr/bin/env python3
"""A page with sliders for how the Photos tab folds the takes of one motif (`PhotoMotifs.MotifRule`).

Run by a person — never by the server, never by a test — from the root of the checkout, with the
venv active, on the Mac whose library Keep has indexed:

    python tools/photo_motifs_tuner/photo_motifs_tuner.py

It opens http://127.0.0.1:8765. The whole library is grouped again at every move of a slider, by
the code the server runs. "Changes" is what a setting merges and splits against the shipped rule,
or against a pinned one. A verdict on a change, or on photos picked by hand, is a mark, and every
setting is scored by how many of the marks it gets right. Nothing here reaches the server: the
numbers that win are typed into `MotifRule` by hand, with a migration that empties `photo_motifs`.

floxy.db and the library are only read. The marks, and the prints that take half a minute to make,
are kept in ~/Library/Application Support/Keep/photo_motifs_tuner, outside the checkout, which is
public. The page is served to this Mac alone. Photos indexed after the start are not in it."""
import argparse
import json
import sqlite3
import sys
import threading
import time
import webbrowser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, fields
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from integrations.photos.PhotoFiles import PhotoFiles  # noqa: E402
from integrations.photos.PhotoMotifs import MotifRule, PhotoMotifs, feature_print  # noqa: E402

PAGE = Path(__file__).with_name("page.html")
DATA_DIR = Path.home() / "Library" / "Application Support" / "Keep" / "photo_motifs_tuner"
PORT = 8765
SCORES = {"pretty": "pretty_score", "family": "family_importance_score"}     # the best take, by the order
TILES_SHOWN, CHANGES_SHOWN, TAKES_SHOWN = 400, 80, 10
PHOTOS_SQL = """SELECT id, asset_guid, creation_date, persons, pretty_score, family_importance_score,
                       duration_seconds IS NOT NULL OR coalesce(photo_type, '') LIKE 'video%' AS is_video
                FROM photos ORDER BY creation_date, id"""


class Library:
    """The indexed photos with their prints, and what a rule makes of them."""

    def __init__(self, photos: list[dict], prints: dict[int, np.ndarray], thumbnails: dict[int, Path]):
        self.photos, self.prints, self.thumbnails = photos, prints, thumbnails
        self.by_id = {photo["id"]: photo for photo in photos}
        self.id_of = {photo["asset_guid"]: photo["id"] for photo in photos}
        self.motifs = lru_cache(maxsize=32)(self._motifs)

    @classmethod
    def read(cls, database: Path, kept_prints: Path) -> "Library":
        with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            photos = [dict(row) for row in conn.execute(PHOTOS_SQL)]
        paths = PhotoFiles.library_thumbnails([photo["asset_guid"] for photo in photos])
        kept = {}
        if kept_prints.exists():
            with np.load(kept_prints) as file:
                kept = dict(zip(file["guids"].tolist(), file["prints"]))
        stills = [photo["asset_guid"] for photo in photos if not photo["is_video"] and photo["asset_guid"] in paths]
        missing = [guid for guid in stills if guid not in kept]
        if missing:
            print(f"Making the prints of {len(missing)} photos…", flush=True)
            with ThreadPoolExecutor(8) as threads:
                made = threads.map(feature_print, [paths[guid] for guid in missing])
                kept |= {guid: own for guid, own in zip(missing, made) if own is not None}
            kept_prints.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            np.savez(kept_prints, guids=np.array(list(kept)), prints=np.stack(list(kept.values())))
        return cls(photos, {photo["id"]: kept[photo["asset_guid"]] for photo in photos
                            if not photo["is_video"] and photo["asset_guid"] in kept},
                   {photo["id"]: paths[photo["asset_guid"]] for photo in photos if photo["asset_guid"] in paths})

    def _motifs(self, rule: MotifRule) -> dict[int, int]:
        """photo id -> its motif, the lowest id in it."""
        grouped = {}
        for session in PhotoMotifs.sessions(self.photos, rule.max_gap):
            for takes in PhotoMotifs.group(session, self.prints, rule):
                grouped |= dict.fromkeys(takes, min(takes))
        return grouped

    def best_first(self, ids, score: str) -> list[int]:
        key = lambda photo: (photo[score], photo["creation_date"], photo["id"])
        return [photo["id"] for photo in sorted((self.by_id[i] for i in ids), key=key, reverse=True)]

    def tiles(self, rule: MotifRule, order: str) -> list[list[int]]:
        """The motifs as the app lists them, each best first."""
        score, takes = SCORES.get(order, "pretty_score"), defaultdict(list)
        for photo_id, motif in self.motifs(rule).items():
            takes[motif].append(photo_id)
        motifs = [self.best_first(ids, score) for ids in takes.values()]
        if order in SCORES:
            place = {photo_id: n for n, photo_id in enumerate(self.best_first(self.by_id, score))}
            return sorted(motifs, key=lambda ids: place[ids[0]])
        return sorted(motifs, key=lambda ids: max(self.by_id[i]["creation_date"] for i in ids), reverse=True)

    def changes(self, before: MotifRule, now: MotifRule, order: str) -> list[dict]:
        """What *now* groups otherwise than *before*, the best photos first. Each is the photos that
        hang together under either rule: their groups before and now, and as `together` and `apart`
        the pairs that tell the two apart, one photo standing for all that moved as one."""
        old, new, score = self.motifs(before), self.motifs(now), SCORES.get(order, "pretty_score")
        cells = defaultdict(list)       # the photos that are together under both
        for photo_id in old:
            cells[old[photo_id], new[photo_id]].append(photo_id)
        roots = {}

        def root(node):
            while roots.setdefault(node, node) != node:
                node = roots[node]
            return node
        for was, is_now in cells:
            roots[root(("old", was))] = root(("new", is_now))
        together = defaultdict(list)
        for cell in cells:
            together[root(("old", cell[0]))].append(cell)
        changes = []
        for changed in together.values():
            if len(changed) == 1:
                continue
            faces = {cell: self.best_first(cells[cell], score)[0] for cell in changed}
            pairs = {"together": [], "apart": []}
            for one, other in combinations(changed, 2):
                if (one[0] == other[0]) != (one[1] == other[1]):
                    pairs["together" if one[1] == other[1] else "apart"].append([faces[one], faces[other]])
            sides = [self._side(changed, cells, n, faces, score) for n in (0, 1)]
            changes.append({"before": sides[0], "now": sides[1], "merged": len(sides[1]) < len(sides[0]), **pairs})
        place = {photo_id: n for n, photo_id in enumerate(self.best_first(self.by_id, score))}
        return sorted(changes, key=lambda change: min(place[group["ids"][0]] for group in change["now"]))

    def _side(self, changed, cells, side: int, faces, score: str) -> list[dict]:
        """The groups of one of the two rules, largest first. The faces come first: a verdict is about them."""
        groups = defaultdict(list)
        for cell in changed:
            groups[cell[side]].append(cell)
        listed = []
        for parts in groups.values():
            ids = [i for part in parts for i in cells[part]]
            front = self.best_first([faces[part] for part in parts], score)
            rest = [i for i in self.best_first(ids, score) if i not in set(front)]
            listed.append({"ids": (front + rest)[:TAKES_SHOWN], "size": len(ids)})
        return sorted(listed, key=lambda group: -group["size"])

    def apart(self, one: int, other: int) -> dict:
        """What speaks for and against two photos being takes of one motif."""
        prints = [self.prints.get(i) for i in (one, other)]
        return {"distance": None if any(p is None for p in prints) else round(float(np.linalg.norm(prints[0] - prints[1])), 3),
                "seconds": abs(self.by_id[one]["creation_date"] - self.by_id[other]["creation_date"])}


class Marks:
    """What a person said about which photos belong together, in a file. A mark is the pairs of photos,
    by asset guid, that are to be in one motif and those that are not: right when all of them are."""

    def __init__(self, path: Path, library: Library):
        self._path, self._library = path, library
        self._lock = threading.Lock()
        self._marks = json.loads(path.read_text()) if path.exists() else []

    def add(self, together: list, apart: list) -> None:
        guids = lambda pairs: [[self._library.by_id[i]["asset_guid"] for i in pair] for pair in pairs]
        mark = {"at": time.time(), "together": guids(together), "apart": guids(apart)}
        if mark["together"] or mark["apart"]:
            with self._lock:
                self._write(self._marks + [mark])

    def remove(self, at: float) -> None:
        with self._lock:
            self._write([mark for mark in self._marks if mark["at"] != at])

    def _write(self, marks: list) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        part = self._path.with_suffix(".part")
        part.write_text(json.dumps(marks, indent=1))
        part.replace(self._path)
        self._marks = marks

    def judged(self, rule: MotifRule) -> list[dict]:
        """Every mark with whether *rule* gets it right, the wrong ones first, then the newest."""
        motifs, id_of, judged = self._library.motifs(rule), self._library.id_of, []
        for mark in self._marks:
            known = {kind: [[id_of[guid] for guid in pair] for pair in mark[kind] if all(guid in id_of for guid in pair)]
                     for kind in ("together", "apart")}
            if not known["together"] and not known["apart"]:
                continue        # the photos have left the index
            right = (all(motifs[a] == motifs[b] for a, b in known["together"])
                     and all(motifs[a] != motifs[b] for a, b in known["apart"]))
            judged.append({"at": mark["at"], "right": right, **known})
        return sorted(judged, key=lambda mark: (mark["right"], -mark["at"]))


class Tuner:
    """What the page asks for."""

    def __init__(self, library: Library, marks: Marks):
        self.library, self.marks = library, marks
        self._lock = threading.Lock()       # one grouping at a time

    def start(self) -> dict:
        return {"shipped": asdict(MotifRule()),
                "photos": {p["id"]: [p["creation_date"], p["persons"] or "", p["pretty_score"], p["family_importance_score"]]
                           for p in self.library.photos}}

    def group(self, asked: dict) -> dict:
        rule, baseline, order = rule_of(asked["rule"]), rule_of(asked["baseline"]), asked["order"]
        with self._lock:
            started = time.monotonic()
            tiles = self.library.tiles(rule, order)
            changes = self.library.changes(baseline, rule, order)
            marks, before = self.marks.judged(rule), self.marks.judged(baseline)
        return {"tiles": tiles[:TILES_SHOWN], "changes": changes[:CHANGES_SHOWN], "marks": marks,
                "right": sum(mark["right"] for mark in marks), "right_before": sum(mark["right"] for mark in before),
                "merged": sum(change["merged"] for change in changes), "changed": len(changes), "total": len(tiles),
                "photos": len(self.library.photos), "folded": sum(len(ids) > 1 for ids in tiles),
                "biggest": max(map(len, tiles), default=0), "ms": round((time.monotonic() - started) * 1000)}

    def mark(self, asked: dict) -> dict:
        self.marks.add(asked.get("together", []), asked.get("apart", []))
        return {}

    def unmark(self, asked: dict) -> dict:
        self.marks.remove(asked["at"])
        return {}

    def pair(self, asked: dict) -> dict:
        return self.library.apart(*asked["ids"])


def rule_of(values: dict) -> MotifRule:
    return MotifRule(**{field.name: float(values[field.name]) for field in fields(MotifRule)})


def handler(tuner: Tuner, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    asked_for = {"/group": tuner.group, "/mark": tuner.mark, "/unmark": tuner.unmark, "/pair": tuner.pair}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def answer(self, status: int, data: bytes, kind: str = "application/json", keep: str = "no-store"):
            self.send_response(status)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(data))), ("Cache-Control", keep)):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def foreign(self) -> bool:
            """Another site's page in this browser, under a name of its own or through a form."""
            return self.headers.get("Host") not in hosts or (
                self.command == "POST" and self.headers.get("Content-Type") != "application/json")

        def do_GET(self):
            if self.foreign():
                return self.answer(403, b"{}")
            if self.path == "/":
                return self.answer(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/start":
                return self.answer(200, json.dumps(tuner.start()).encode())
            number = self.path.removeprefix("/thumb/")
            path = tuner.library.thumbnails.get(int(number)) if number.isdigit() else None
            if path is None or not path.is_file():
                return self.answer(404, b"{}")
            self.answer(200, path.read_bytes(), "image/jpeg", "private, max-age=3600")

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.foreign() or self.path not in asked_for:
                return self.answer(403, b"{}")
            try:
                self.answer(200, json.dumps(asked_for[self.path](json.loads(body))).encode())
            except (KeyError, ValueError, TypeError) as e:
                self.answer(400, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database", type=Path, default=ROOT / "floxy.db")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    arguments = parser.parse_args()
    library = Library.read(arguments.database, DATA_DIR / "prints.npz")
    serve(Tuner(library, Marks(DATA_DIR / "marks.json", library)), arguments.port, not arguments.no_browser)
    return 0


def serve(tuner: Tuner, port: int, browser: bool) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(tuner, port))
    print(f"{len(tuner.library.photos)} photos on http://127.0.0.1:{port} — Ctrl-C ends it", flush=True)
    if browser:
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    sys.exit(main())
