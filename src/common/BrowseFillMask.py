"""Keeps what a `browse_act` call types into a page out of the log: a fill is shown as its length.

The vault masks only the values it holds, and a card's expiry and security code are too short
for it. Which field a value goes to is known only once the browser tool has looked at the page,
so every place that writes the call itself — the reply as the model wrote it, the command line,
the labels the browser tool names an action by — shows no typed value at all; the tool's own
`fill [n] = …` line shows the ones that are no card or credential field.

The call is known in every syntax a command format writes it in: `browse_act(…)`, and the markup
of the qwen, dsml and invoke formats, where the spec is the body of a parameter block that may
run over several lines."""
import re

CALL = "browse_act("
# The call as a line may show it: as written, or as the label `browse_act (…)` a note names it by.
_CALL_RE = re.compile(r'browse_act ?\(')
# An argument that is an action of its own: a fill of the index it opens with.
_FILL_RE = re.compile(r'\s*\d+\s*=')
MASK = "•••"
# A batch is split only where an index follows, so a ';' inside a typed value stays in it.
_BATCH_SPLIT_RE = re.compile(r';\s*(?=\d+\s*(?:=|;|$))')
_QUOTES = "\"'"
# The call written with two arguments, where to type and what, as a line shows it: `71, 12/29`
# or, between the call's outer quotes, `71", "12/29`. The first is an index, or whatever else a
# call that is refused was written with: a field's name, a batch.
_TWO_ARGUMENTS_RE = re.compile(r'([^=,]*?)\s*["\']?\s*,\s*["\']?(.*)', re.DOTALL)
NAME = CALL.rstrip("(")
# The call named in markup: `<function=browse_act>` (qwen), `invoke name="browse_act"` (dsml, invoke),
# and the spellings of an invoke that carry the name in the tag, which `InvokeFormat` reads and
# runs too: `<invoke browse_act>`, closed as any invoke, and the fused `<invoke_browse_act>` /
# `<invoke-browse_act>`, closed by the fused tag again.
_MARKUP_CALL_RE = re.compile(r'(?:<function=|invoke\s+(?:name=["\']?)?|<invoke[_-])' + NAME + r'\b')
_MARKUP_CALL_END_RE = re.compile(r'</[^<>\n]*(?:function|invoke(?:[_-][\w-]+)?)\s*>')
# A parameter block: its opening tag, the body, and what ends it — its closing tag, or the end
# of a call cut off inside it.
_PARAMETER_RE = re.compile(r'(<[^<>/\n]*parameter[^<>\n]*>)(.*?)(</[^<>\n]*parameter\s*>|\Z)', re.DOTALL)


def split_batch(spec: str) -> list[str]:
    """The actions of a spec: `<index>` or `<index>=<value>`, ';' between them."""
    return [part.strip() for part in _BATCH_SPLIT_RE.split(spec) if part.strip()]


def join_arguments(args) -> str | None:
    """The one spec a call's arguments make, None when they make none. One argument is the spec
    as written. An index and a second argument are a fill of that index, whatever the value
    holds. A first argument that is a fill already had a comma in its value split off by the
    parser, and gets it back — but a later argument that is a fill itself is the next action
    of a batch, never text for the field before it (`"10=Marcus", "11=<card number>"` typed the
    card number into the name field), and one that is an index alone may be either, so it is
    not guessed at. Nor is anything else — three indices, say."""
    args = list(args)
    if len(args) <= 1:
        return args[0] if args else ""
    first = args[0].strip()
    if "=" in first:
        if any(later.strip().isdigit() for later in args[1:]):
            return None
        spec = args[0]
        for later in args[1:]:
            spec += f"; {later.strip()}" if _FILL_RE.match(later) else f", {later}"
        return spec
    if first.isdigit() and len(args) == 2:
        return f"{first}={args[1]}"
    return None


def spec_label(spec: str) -> str:
    """*spec* as a log line or a note may show it: every index, and of a typed value its length."""
    return "; ".join(_action_label(action) for action in split_batch(spec or ""))


def _action_label(action: str) -> str:
    index, typed, value = action.partition("=")
    if not typed:
        return action
    value = value.strip()
    if value.startswith(MASK):      # masked already: a line may pass here more than once
        return f"{index.strip()}={value}"
    return f"{index.strip()}={_typed_label(value)}"


def mask_fills(text: str) -> str:
    """*text* with the typed values of every `browse_act` call in it masked. A call runs to
    where the next one is named, and in that stretch to the last ')' of the first line that
    closes it — its own line, or a later one for a value typed over several: a value may hold a
    ')', and masking too much costs a few words of a log line where masking too little leaves a
    card's code in it. A call nothing closes is masked to the end of its stretch."""
    if NAME not in text:
        return text
    if _MARKUP_CALL_RE.search(text):
        text = _mask_markup(text)
    calls = list(_CALL_RE.finditer(text))
    if not calls:
        return text
    out = [text[:calls[0].end()]]
    for call, following in zip(calls, calls[1:] + [None]):
        stretch = text[call.end():following.start() if following else len(text)]
        out.append(_mask_call(stretch))
        if following:
            out.append(following[0])
    return "".join(out)


def _mask_markup(text: str) -> str:
    """*text* with the parameter bodies of every `browse_act` call written as markup masked: from
    the tag that names the call to the one that closes it — to the end of the text for a call
    that was cut off, where masking too much is again the safe side."""
    out, at = [], 0
    for call in _MARKUP_CALL_RE.finditer(text):
        if call.end() < at:
            continue
        closing = _MARKUP_CALL_END_RE.search(text, call.end())
        end = closing.start() if closing else len(text)
        out.append(text[at:call.end()])
        out.append(_mask_parameters(text[call.end():end]))
        at = end
    out.append(text[at:])
    return "".join(out)


def _mask_parameters(call: str) -> str:
    """The parameter blocks of one markup call masked: the first is the spec, and one after it
    is what the call types (`join_arguments`), so nothing of it is shown."""
    seen = 0

    def masked(block: re.Match) -> str:
        nonlocal seen
        seen += 1
        opening, body, closing = block.groups()
        value = body.strip()
        lead = body[:len(body) - len(body.lstrip())]
        trail = body[len(body.rstrip()):] if value else ""
        label = spec_label(value) if seen == 1 else _typed_label(value) if value else ""
        return f"{opening}{lead}{label}{trail}{closing}"

    return _PARAMETER_RE.sub(masked, call)


def _typed_label(value: str) -> str:
    return f"{MASK} ({len(value)} chars)"


def _mask_call(stretch: str) -> str:
    """What follows one call's opening parenthesis, its typed values masked."""
    end = _call_end(stretch)
    spec, rest = stretch[:end], stretch[end:]
    inner = spec.strip()
    quote = inner[0] if inner[:1] in _QUOTES and inner else ""
    if quote:
        inner = inner[1:-1] if inner.endswith(quote) and len(inner) > 1 else inner[1:]
    two = _TWO_ARGUMENTS_RE.fullmatch(inner)
    label = spec_label(f"{two[1]}={two[2]}" if two else inner)
    if not two and label == inner:      # nothing typed: a click stays as written
        return stretch
    return f"{quote}{label}{quote}{rest}"


def _call_end(stretch: str) -> int:
    """Where the spec of the call *stretch* opens with ends: at the last closing parenthesis of
    the first line that has one — behind the quote the spec opened with, when a line has that —
    or at the end of a call that is never closed."""
    opening = stretch.lstrip()[:1]
    if opening in _QUOTES and opening:
        closings = list(re.finditer(re.escape(opening) + r'[ \t]*\)', stretch))
        if closings:
            line_end = stretch.find("\n", closings[0].end())
            line_end = len(stretch) if line_end < 0 else line_end
            return [closing.end() - 1 for closing in closings if closing.end() <= line_end][-1]
    at = 0
    for line in stretch.split("\n"):
        if ")" in line:
            return at + line.rfind(")")
        at += len(line) + 1
    return len(stretch)
