import random
import threading
from collections import deque

from common.Language import language_code
from common.Paths import RES_DIR
from common.logging import info, trace


class SpokenFillers:
    """Picks the short phrase a spoken request says while a lookup runs ("Let me check...").

    The lists are `res/fillers/<lang>.txt`, one phrase a line, each written in its own
    language rather than translated. A language without a list has no filler: silence is
    better than a phrase in the wrong language."""

    DIR = RES_DIR / "fillers"
    # Languages written under more than one subtag, by the list they read.
    ALIASES = {"nb": "no", "nn": "no"}
    # How many of a language's latest phrases a pick leaves out, so none is heard twice in a row.
    RECENT = 3

    _lock = threading.Lock()
    _lists: dict[str, list[str]] = {}
    _recent: dict[str, deque] = {}

    @classmethod
    def pick(cls, lang: str | None) -> str | None:
        """A phrase in the request's language (a BCP 47 tag; None is the configured one),
        or None when that language has no list."""
        code = language_code(lang)
        code = cls.ALIASES.get(code, code)
        with cls._lock:
            phrases = cls._phrases(code)
            if not phrases:
                return None
            recent = cls._recent.setdefault(code, deque(maxlen=min(cls.RECENT, len(phrases) - 1)))
            phrase = random.choice([p for p in phrases if p not in recent])
            recent.append(phrase)
            return phrase

    @classmethod
    def _phrases(cls, code: str) -> list[str]:
        if code not in cls._lists:
            path = cls.DIR / f"{code}.txt"
            # The code is part of a file name and comes from the request.
            if not code.isalpha() or not path.is_file():
                info(f"No spoken fillers for language {code!r} — its lookups stay silent")
                cls._lists[code] = []
            else:
                lines = path.read_text(encoding="utf-8").splitlines()
                cls._lists[code] = [line.strip() for line in lines if line.strip()]
                trace(f"Read {len(cls._lists[code])} spoken fillers for {code!r}")
        return cls._lists[code]
