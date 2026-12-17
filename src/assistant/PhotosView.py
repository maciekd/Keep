"""What a screen shows of the indexed photos: a page of them in an order and a range, or what a question finds.

The app's Photos tab (`GET /app/photos`, `docs/plans/APP_PHOTOS_PLAN.md`) is the screen. Without a
question the index is paged through (`FloxyDatabase.get_motifs_paginated`). A question goes to the
assistant's own search: the photos with every word of it, or where no photo has them all, those with
any. Its `SEARCH_LIMIT` best in the range are the whole answer: all by date would bury the photo that
was meant. `BEST` is the search's own order, the one the assistant sees: the match, and of photos that
match alike the prettier.

The takes of one motif are one entry in every list: the best of them, with how many there are as
`alike`. `alike()` is all of them, for the strip under an opened photo. A take the user marked as a
favorite goes before any other, whatever the scores say.

Where there is nothing to show, `state` says why and `text` says it in words. The fields are a
contract with the apps. Everybody who uses the app sees the photos; only turning them on is the
owner's, so `ask` is sent to the owner alone."""
import time
from pathlib import Path
from typing import Optional

from assistant.integration import PhotoLibrary
from assistant.integration.Integration import IntegrationState
from assistant.integration.IntegrationMonitor import IntegrationMonitor, MacOnlyIntegration
from common.ConfigManager import config
from common.FloxyDatabase import FloxyDatabase
from common.logging import info, trace
from common.vault.Redactor import mask_for_display

BEST, NEW, PRETTY, FAMILY = "best", "new", "pretty", "family"
# Each order as the index is browsed by it, and as a question is asked by it. Without a question
# nothing is the best match, and the newest come first.
BROWSED_BY = {BEST: "creation_date", NEW: "creation_date", PRETTY: "pretty_score", FAMILY: "family_importance_score"}
SEARCHED_BY = {BEST: "relevance", NEW: "relevance", PRETTY: "pretty", FAMILY: "family"}
# Which of a motif's takes stands for it.
COVERED_BY = {BEST: "pretty_score", NEW: "pretty_score", PRETTY: "pretty_score", FAMILY: "family_importance_score"}
RANGE_DAYS = {"week": 7, "month": 30, "year": 365, "all": None}
ALL = "all"

PAGE, MAX_PAGE = 100, 500
SEARCH_LIMIT = 200
TAKES_SEARCHED = 5      # matches asked for per entry of an answer, which folds them

OK, OFF, MAC_ONLY, EMPTY = "ok", "off", "mac_only", "empty"
SETUP_REQUEST = "Set up the Photos integration, so I can look through and search our photos in the app."
PITCH = ("Keep can go through your Photos library and describe every photo and video, so you can find any of them "
         "by who is in it, where it was or what it shows.")
NEEDS_A_MAC = "Photos needs Keep to run on a Mac: it reads the Photos library there."
GOING_THROUGH = "Keep is going through the library. The photos appear here as it does."
HELD_UP = "Photos is on, but Keep cannot go through the library yet. Ask Keep what it needs."
STANDSTILL = (IntegrationState.NOT_CONFIGURED, IntegrationState.ERROR, IntegrationState.RATE_LIMITED,
              IntegrationState.NEEDS_2FA)


class PhotosView:
    """The lists and the files of the Photos tab, over the index and the library that is on."""

    def page(self, question: str = "", order: str = NEW, span: str = ALL, offset: int = 0, limit: int = 0,
             owner: bool = True) -> dict:
        """One page, JSON-ready. `order` and `span` are keys of `BROWSED_BY` and `RANGE_DAYS`;
        `next` is the offset of the page after it, None at the end and for a question."""
        state, text = self._state(owner)
        page = {"state": state, "text": text, "ask": SETUP_REQUEST if state == OFF and owner else None,
                "photos": [], "next": None}
        if state != OK:
            trace(f"Photos view: nothing to show ({state})")
            return page
        days = RANGE_DAYS[span]
        since = None if days is None else time.time() - days * 86400
        question, favorites = question.strip(), self._favorites()
        if question and question != "*":
            rows = self._found(question, order, since, favorites)
        else:
            size = min(limit, MAX_PAGE) if limit > 0 else PAGE
            # One more than the page: whether there is a next one.
            rows = FloxyDatabase.get_instance().get_motifs_paginated(
                offset, size + 1, BROWSED_BY[order], COVERED_BY[order], since, favorites)
            if len(rows) > size:
                rows, page["next"] = rows[:size], offset + size
        page["photos"] = [self._photo(row, favorites) for row in rows]
        # What was asked for is the user's own and stays out of the log.
        trace(f"Photos view: {len(rows)} photo(s) " + ("found" if question else f"from {offset}")
              + f", {order}, range {span}" + (", more left" if page["next"] is not None else ""))
        return page

    def alike(self, photo_id: int, order: str = NEW) -> list[dict]:
        """The takes of the photo's motif, itself among them, the favorites first and then best first;
        none of one that is not indexed."""
        if PhotoLibrary.current() is None:
            return []
        favorites = self._favorites()
        rows = FloxyDatabase.get_instance().get_motif_photos(photo_id, COVERED_BY[order], favorites)
        trace(f"Photos view: {len(rows)} take(s) of the motif of {photo_id}, {order}")
        return [self._photo(row, favorites) for row in rows]

    def thumbnail(self, photo_id: int) -> Optional[Path]:
        library = PhotoLibrary.current()
        return library.thumbnail(photo_id) if library else None

    def file(self, photo_id: int) -> Optional[Path]:
        """What opens when a photo is tapped: the picture, or a video's clip."""
        library = PhotoLibrary.current()
        row = FloxyDatabase.get_instance().get_photo_by_id(photo_id) if library else None
        if row is None:
            return None
        return library.video(photo_id) if self._is_video(row) else library.picture(photo_id)

    @staticmethod
    def _favorites() -> set[str]:
        library = PhotoLibrary.current()
        return library.favorites() if library else set()

    @staticmethod
    def _found(question: str, order: str, since: Optional[float], favorites: set[str]) -> list[dict]:
        """The search has no range, so with one it is asked for everything and cut afterwards. A
        motif stands where the first of its takes the search names does, and is that take or the
        first favorite among those it names."""
        database = FloxyDatabase.get_instance()
        limit = SEARCH_LIMIT * TAKES_SEARCHED if since is None else database.get_photo_count()
        rows = database.search_photos(question, limit=limit, sort_by=SEARCHED_BY[order])
        # The search puts them first. Decided before the range, which may hold none of them.
        if rows and rows[0]["every_word"]:
            rows = [row for row in rows if row["every_word"]]
        rows = [row for row in rows if since is None or row["creation_date"] >= since]
        motifs = database.get_motif_sizes([row["id"] for row in rows])
        entries = {}
        for row in rows:
            row["motif"], row["alike"] = motifs.get(row["id"], (row["id"], 1))
            first = entries.setdefault(row["motif"], row)
            if row["asset_guid"] in favorites and first["asset_guid"] not in favorites:
                entries[row["motif"]] = row
        rows = list(entries.values())[:SEARCH_LIMIT]
        if order == NEW:
            rows.sort(key=lambda row: row["creation_date"], reverse=True)
        return rows

    @staticmethod
    def _state(owner: bool) -> tuple[str, Optional[str]]:
        integrations = IntegrationMonitor.get_instance().contract_integrations(PhotoLibrary.PhotoLibrary)
        if any(isinstance(i, MacOnlyIntegration) for i in integrations):
            return MAC_ONLY, NEEDS_A_MAC
        if IntegrationMonitor.get_instance().contract_enabled(PhotoLibrary.PhotoLibrary) is False:
            return OFF, PITCH if owner else f"{PITCH} {config.get_owner_name()} can turn it on."
        if FloxyDatabase.get_instance().get_photo_count():
            return OK, None     # whatever troubles the integration, what is indexed is shown
        held_up = [i for i in integrations if i.state in STANDSTILL]
        if held_up:
            info(f"Photos view: nothing indexed, and {held_up[0].name} is {held_up[0].state.value}")
        return EMPTY, HELD_UP if held_up else GOING_THROUGH

    @staticmethod
    def _is_video(row: dict) -> bool:
        # A clip the index passed over (too long, too large) has only its length to tell it by.
        return (row["photo_type"] or "").startswith("video") or bool(row["duration_seconds"])

    @classmethod
    def _photo(cls, row: dict, favorites: set[str]) -> dict:
        video = cls._is_video(row)
        passed_over = row["photo_type"] == "skipped"
        return {"id": row["id"], "kind": "video" if video else "photo", "at": row["creation_date"],
                "seconds": row["duration_seconds"] if video else None, "motif": row["motif"], "alike": row["alike"],
                "favorite": row["asset_guid"] in favorites,
                "caption": "" if passed_over else mask_for_display(row["short_description"])}
