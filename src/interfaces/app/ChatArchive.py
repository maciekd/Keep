"""The closed chats of one list of the app, kept for good in a SQLite file with an index of
their words (`docs/plans/APP_CHATS_PLAN.md`, "Kept forever" and "Searched").

A chat is written here once, when it is archived, and nothing of it changes again: its items
as they were, each under its `order` — which a list never hands out twice —, and in the same
step what a search reads of each (`said`, the transport's reading of an item) as folded words
in an FTS5 table. So the index is never behind the chats and there is nothing to rebuild; it
is written anew from the items only when `VERSION` says it would hold something else.

No Quart, no hub, no transcript. A connection per call, so any thread may ask."""
import json
import sqlite3
from pathlib import Path
from typing import Callable, Optional

from common.logging import error, info, trace
from interfaces.app import ChatSearch
from interfaces.app.ChatSearch import Query

FILE_NAME = "chats.db"
VERSION = 1     # of what the index holds of an item
_SCHEMA = ('CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, items INTEGER NOT NULL)',
           'CREATE TABLE IF NOT EXISTS items ("order" INTEGER PRIMARY KEY, chat TEXT NOT NULL, body TEXT NOT NULL)',
           'CREATE INDEX IF NOT EXISTS items_chat ON items(chat)',
           # The words arrive folded (`ChatSearch.words`): the tokenizer is left nothing to fold.
           "CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(words, tokenize = 'unicode61 remove_diacritics 0')")
_BATCH = 500    # orders in one question, under SQLite's limit on its parameters


class ChatArchive:
    """The archived chats of one list and the index a search of them reads."""

    def __init__(self, path: Path, said: Callable[[dict], str], name: str = "App chat archive"):
        self._path = Path(path)
        self._said = said
        self._name = name
        self._check_index()

    def add(self, chat_id: str, items: list[dict]) -> bool:
        """Writes a chat's items and their words in one step. Whatever stood under the chat
        or at its orders goes first, so a chat written twice is there once. False when it
        could not be written: nothing of it is there then."""
        orders = [item["order"] for item in items]
        span = (min(orders), max(orders)) if orders else (-1, -1)
        try:
            conn = self._open(create=True)
            try:
                with conn:
                    stale = 'SELECT "order" FROM items WHERE chat = ? OR "order" BETWEEN ? AND ?'
                    conn.execute(f"DELETE FROM search WHERE rowid IN ({stale})", (chat_id, *span))
                    conn.execute('DELETE FROM items WHERE chat = ? OR "order" BETWEEN ? AND ?', (chat_id, *span))
                    for item in items:
                        conn.execute('INSERT INTO items("order", chat, body) VALUES (?, ?, ?)',
                                     (item["order"], chat_id, json.dumps(item, ensure_ascii=False)))
                        self._index(conn, item)
                    conn.execute("INSERT OR REPLACE INTO chats(id, items) VALUES (?, ?)", (chat_id, len(items)))
            finally:
                conn.close()
        except (sqlite3.Error, OSError, TypeError, ValueError) as e:
            error(f"{self._name}: chat {chat_id[:8]} could not be written to {self._path}: {e!r}")
            return False
        trace(f"{self._name}: chat {chat_id[:8]} written with {len(items)} item(s)")
        return True

    def items(self, chat_id: str) -> Optional[list[dict]]:
        """The items of a chat, in order; None for a chat that was never written here, and
        when the file cannot be read."""
        def read(conn):
            if conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone() is None:
                return None
            rows = conn.execute('SELECT body FROM items WHERE chat = ? ORDER BY "order"', (chat_id,))
            return [json.loads(body) for body, in rows]
        return self._read(read, None)

    def all_items(self) -> list[dict]:
        """Every item of every chat."""
        return self._read(lambda conn: [json.loads(body) for body, in conn.execute("SELECT body FROM items")], [])

    def top(self) -> int:
        """The highest order held; 0 for an archive with nothing in it."""
        return self._read(lambda conn: conn.execute('SELECT MAX("order") FROM items').fetchone()[0], None) or 0

    def find(self, query: Query) -> list[int]:
        """The orders of the items that answer *query*."""
        return self._read(lambda conn: [order for order, in conn.execute(
            "SELECT rowid FROM search WHERE search MATCH ?", (query.match,))], [])

    def at(self, orders: list[int]) -> dict[int, dict]:
        """The items at *orders*, by order."""
        def read(conn):
            found = {}
            for start in range(0, len(orders), _BATCH):
                batch = orders[start:start + _BATCH]
                rows = conn.execute(f'SELECT "order", body FROM items WHERE "order" IN ({",".join("?" * len(batch))})',
                                    batch)
                found.update({order: json.loads(body) for order, body in rows})
            return found
        return self._read(read, {})

    def _index(self, conn: sqlite3.Connection, item: dict) -> None:
        heard = ChatSearch.words(self._said(item))
        if heard:
            conn.execute("INSERT INTO search(rowid, words) VALUES (?, ?)", (item["order"], " ".join(heard)))

    def _check_index(self) -> None:
        """An index written by another `VERSION` is written anew from the items."""
        try:
            conn = self._open()
            if conn is None:
                trace(f"{self._name}: no {self._path.name} yet")
                return
            try:
                written = conn.execute("PRAGMA user_version").fetchone()[0]
                if written == VERSION:
                    return
                with conn:
                    conn.execute("DELETE FROM search")
                    bodies = conn.execute("SELECT body FROM items").fetchall()
                    for body, in bodies:
                        self._index(conn, json.loads(body))
                    conn.execute(f"PRAGMA user_version = {VERSION}")
                info(f"{self._name}: the index was version {written}, written anew from {len(bodies)} item(s)")
            finally:
                conn.close()
        except (sqlite3.Error, OSError, ValueError) as e:
            error(f"{self._name}: the index of {self._path} could not be checked: {e!r}")

    def _read(self, ask: Callable[[sqlite3.Connection], object], nothing):
        """What *ask* reads from the file; *nothing* when there is no file or it cannot be read."""
        try:
            conn = self._open()
            if conn is None:
                return nothing
            try:
                return ask(conn)
            finally:
                conn.close()
        except (sqlite3.Error, OSError, ValueError) as e:
            error(f"{self._name}: {self._path} could not be read: {e!r}")
            return nothing

    def _open(self, create: bool = False) -> Optional[sqlite3.Connection]:
        """A connection to the file; None for a file that is not there and not to be made."""
        new = not self._path.is_file()
        if new and not create:
            return None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path)
        if create:
            with conn:
                for statement in _SCHEMA:
                    conn.execute(statement)
                if new:
                    conn.execute(f"PRAGMA user_version = {VERSION}")
        if new:
            info(f"{self._name}: {self._path.name} started")
        return conn
