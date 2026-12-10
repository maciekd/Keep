"""What a search of the app's chats asks for and how a text answers it: the words of the
question, whether a text has them all, and the stretch of it to show with the hits marked.

A word of the question is found where a word of the text begins with it, whatever the case
and the accents: "forsak" finds "Försäkringen". Every word has to be found. The archive's
index holds a text as `words` reads it (`ChatArchive`) and the items still in the log are read
by `Query.finds`, so a message is found alike before and after its chat is archived.

No database and no transcript in here."""
import re
import unicodedata

MIN_CHARS = 2           # a question with fewer letters and digits finds nothing
SNIPPET_CHARS = 140
LEAD_CHARS = 40         # of a snippet, at most this much stands in front of its first hit
ELLIPSIS = "…"
_WORD = re.compile(r"[^\W_]+")
# Letters that are one to whoever types without them and that Unicode does not take apart.
_PLAIN = str.maketrans("łøđ", "lod")


def fold(text: str) -> str:
    """*text* as it is compared: lower case, without its accents."""
    # Lowered once the letters are apart: № is "No" and ™ "TM" only then.
    apart = unicodedata.normalize("NFKD", text).lower()
    return "".join(char for char in apart if not unicodedata.combining(char)).translate(_PLAIN)


def words(text: str) -> list[str]:
    """The words of *text*, folded: what the index holds of it."""
    return _WORD.findall(fold(text))


class Query:
    """A question typed into the search field."""

    def __init__(self, text: str):
        asked = list(dict.fromkeys(words(text)))
        self.words = asked if sum(map(len, asked)) >= MIN_CHARS else []

    def __bool__(self) -> bool:
        return bool(self.words)

    @property
    def match(self) -> str:
        """The question in FTS5's syntax, over an index of folded words."""
        return " ".join(f'"{word}"*' for word in self.words)

    def finds(self, text: str) -> bool:
        there = words(text)
        return bool(self.words) and all(any(word.startswith(asked) for word in there) for asked in self.words)

    def snippet(self, text: str) -> list[dict]:
        """A stretch of *text* around its first hit, as spans in order — `{"text": …}`, with
        `"hit": True` on what a word of the question found. An end that is cut says so with
        an ellipsis. A text without a hit is shown from its start."""
        text = unicodedata.normalize("NFC", " ".join(text.split()))
        hits = [(found.start(), found.start() + reach) for found in _WORD.finditer(text)
                if (reach := self._reach(found.group()))]
        first, first_end = hits[0] if hits else (0, 0)
        # No further in than the hit asks for, and never so far that room is left unused at the end.
        start = max(0, min(first - LEAD_CHARS, len(text) - SNIPPET_CHARS))
        if start > 0:
            space = text.find(" ", start, first)
            start = space + 1 if space != -1 else start
        end = min(len(text), start + SNIPPET_CHARS)
        if end < len(text):
            space = text.rfind(" ", max(first_end, start + 1), end)
            end = space if space != -1 else end
        spans, at = [], start
        for hit_start, hit_end in hits:
            if hit_start >= end:
                break
            if hit_start > at:
                spans.append({"text": text[at:hit_start]})
            spans.append({"text": text[hit_start:min(hit_end, end)], "hit": True})
            at = min(hit_end, end)
        if at < end:
            spans.append({"text": text[at:end]})
        if start > 0:
            spans.insert(0, {"text": ELLIPSIS})
        if end < len(text):
            spans.append({"text": ELLIPSIS})
        return spans

    def _reach(self, word: str) -> int:
        """How many characters of *word* the question found at its start; 0 for none."""
        folded = fold(word)
        asked = max((asked for asked in self.words if folded.startswith(asked)), key=len, default="")
        if not asked:
            return 0
        taken = 0
        for count, char in enumerate(word, 1):
            taken += len(fold(char))
            if taken >= len(asked):
                return count
        return len(word)
