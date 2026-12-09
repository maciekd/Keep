"""Qwen4's `<tool_call>` syntax: the `<function=name>` block of Qwen 3.x, taught in Qwen4's own words and read in the other shapes Qwen4 writes a call in.

Qwen4 was trained on the block `QwenFormat` reads, but with Keep's declarations spread over
the prompt as JSON schema lines it writes the call as JSON inside the block about every other
time (Qwen4-35B-A3B on the prompt suite, 2026-12-04: 127 unread blocks in 712 replies, and not
one from Qwen 3.8). This format reads what it wrote, so the call runs:

- a JSON body — `{"name": …, "arguments": {…}}`, the same under `"function"`, `"parameters"`
  for `"arguments"`, the arguments beside the name, several objects or a list of them; the
  keys of the schema it echoed (`type`, `properties`, `required`) are no arguments;
- a native invoke whose arguments stand as one JSON object under a `parameters` or
  `arguments` parameter — how it calls a function that takes none;
- a native invoke that lost its `<function=` opener (`<tool_call>load_toolkit>`), for a
  command that exists, or that ends in `</function_call>`;
- a block the reply ends in without `</tool_call>`, when all of it is a call (about eleven
  of 178 replies once the instructions were Qwen4's own). The stream is never read that way
  while it may still grow.

`rewritten` stores every such block as the native one, so the history shows the model nothing
but the syntax the prompt teaches.

Its main use is as a rescue (`RescueFormat.RESCUES`): a Qwen runs in Keep's own syntax, and
the block it slips into now and then is read by this class. As the format of a tier
(`command_format: qwen4`) it passed 84.8 % of the suite against 71.9 % for `qwen` and 93.8 %
for Keep's syntax (temperature 1.0; 90.6 %, 63.3 % and 96.1 % at 0.2): in its trained block
Qwen4 mostly writes one call and stops, where Keep's syntax gets the whole reply.
"""
import json
import re

from common.logging import info, trace

from .NamedParameterFormat import argument_text
from .QwenFormat import CLOSE, OPEN, QwenFormat, _PARAMETER_RE, render_call

# Qwen4's chat template (`encoding_qwen4.py`, `_render_tools_block`) without the `<tools>`
# listing — Keep's functions are declared throughout the prompt and the toolkits — and with
# the two points the template leaves to its listing: every declaration is a tool, and the
# schema is how a function is declared, never how it is called.
INSTRUCTIONS = """\
# Tools

You may call one or more functions to assist with the user query.

Your functions are declared throughout this prompt and in every toolkit you load, each as a JSON function schema \
line. There is one set of functions: a function declared in a `<tools>` block, one declared further down in this \
prompt and one declared in a toolkit you loaded are all equally available to you and are all called in exactly the \
same format. Never say that a capability is missing because a function was not listed in a `<tools>` block, and \
never load a toolkit to look for a function that is already declared in front of you.

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>

A schema line declares a function; a call is never written as JSON. A function that takes no parameters is called \
with no <parameter> block at all.

A function runs the moment you write its <tool_call> block, so never write one you do not mean to run. To merely \
mention a function, write its name as a plain word; a name on its own never runs."""

_WRAPPERS = ("arguments", "parameters")
_SCHEMA_KEYS = {"type", "properties", "required"}
# A body that opens as JSON: it is JSON or no call at all.
_JSON_BODY_RE = re.compile(r"\s*(?:\{|\[\s*[{\]])")
_LOOSE_RE = re.compile(r"\s*[<\[]?(?:function[=\s]\s*)?([A-Za-z_]\w*)\s*>(.*)", re.S)
_JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_INVOKE_CLOSE, _WRONG_INVOKE_CLOSE = "</function>", "</function_call>"


class Qwen4Format(QwenFormat):
    """Qwen's `<tool_call>` syntax as Qwen4 writes it: the native invoke, and the JSON and
    opener-less bodies it writes in its place."""

    name = "qwen4"

    def instructions(self) -> str:
        return INSTRUCTIONS

    # --- parsing ---------------------------------------------------------------------------

    def _invokes(self, block: str) -> list[tuple[str, list[tuple[str, str]]]]:
        # JSON first: a `<function=…>` inside a JSON body is text one of its arguments quotes.
        if calls := self._json_calls(block):
            trace(f"Qwen4 format: {len(calls)} call(s) read from a JSON <tool_call> body: {', '.join(name for name, _ in calls)}")
            return calls
        if _JSON_BODY_RE.match(block):
            trace(f"Qwen4 format: a <tool_call> body that opens as JSON and reads as no call — not scanned for "
                  f"<function=…>, which it could only quote: {block[:120]!r}")
            return []
        native = QwenFormat._invokes(block.replace(_WRONG_INVOKE_CLOSE, _INVOKE_CLOSE))
        if native:
            return [(name, self._unwrapped(name, arguments)) for name, arguments in native]
        calls = self._loose(block)
        if calls:
            trace(f"Qwen4 format: {len(calls)} call(s) read from a <tool_call> block that is no <function=…> invoke: "
                  f"{', '.join(name for name, _ in calls)}")
        return calls

    def _unwrapped(self, name: str, arguments: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """The arguments of a native invoke, a lone `parameters` / `arguments` parameter the
        command does not declare opened into the JSON object it holds."""
        if len(arguments) != 1 or arguments[0][0] not in _WRAPPERS or arguments[0][0] in (self._names_of(name) or ()):
            return arguments
        try:
            inner = json.loads(arguments[0][1])
        except ValueError:
            return arguments
        if not isinstance(inner, dict):
            return arguments
        info(f"Qwen4 format: {name} wrote its arguments as one JSON object under <parameter={arguments[0][0]}>, opened")
        return self._pairs(name, inner)

    def _json_calls(self, block: str) -> list[tuple[str, list[tuple[str, str]]]]:
        """The calls of a body that is JSON: one object, several in a row or a list of them."""
        calls = [self._json_call(entry) for entry in self._json_entries(block) or ()]
        return calls if calls and all(calls) else []

    @staticmethod
    def _json_entries(block: str) -> list | None:
        """The values of a body that is JSON from end to end, None for any other."""
        text, at, entries = block.strip(), 0, []
        decoder = json.JSONDecoder()
        while at < len(text):
            try:
                value, at = decoder.raw_decode(text, at)
            except ValueError:
                return None
            entries += value if isinstance(value, list) else [value]
            while at < len(text) and text[at] in " \t\r\n,":
                at += 1
        return entries

    def _json_call(self, entry) -> tuple[str, list[tuple[str, str]]] | None:
        if not isinstance(entry, dict):
            return None
        function = entry.get("function")
        if isinstance(function, dict):
            entry = function
        name = entry.get("name") or (function if isinstance(function, str) else None)
        if not isinstance(name, str) or not name.strip():
            return None
        name = name.strip().lower()
        wrapper = next((key for key in _WRAPPERS if key in entry), None)
        if wrapper is None:
            arguments = {key: value for key, value in entry.items()
                         if key not in ("name", "function") and not (key == "type" and value == "function")}
        else:
            wrapped = entry[wrapper]
            arguments = self.arguments_dict(wrapped) if isinstance(wrapped, (str, dict)) else {}
        return name, self._pairs(name, arguments)

    def _pairs(self, name: str, arguments: dict) -> list[tuple[str, str]]:
        """A JSON arguments object as `(parameter, value text)` pairs, without the keys of an
        echoed schema that the command does not declare."""
        declared = self._names_of(name) or ()
        return [(key, argument_text(value)) for key, value in arguments.items()
                if key in declared or key not in _SCHEMA_KEYS | {"id"}]

    def _loose(self, block: str) -> list[tuple[str, list[tuple[str, str]]]]:
        """A native invoke without its `<function=` opener, when the name is a command."""
        match = _LOOSE_RE.match(block)
        if not match or match.group(1).lower() not in self.possible_commands:
            return []
        return [(match.group(1).lower(), [(p.group(1), p.group(2)) for p in _PARAMETER_RE.finditer(match.group(2))])]

    # --- a block the reply ends in ---------------------------------------------------------

    def _closed(self, text: str) -> str:
        """The text with the closer its last block lacks, when everything after the opener is
        a call: JSON to the end, or invokes with nothing after the last one."""
        start = text.rfind(OPEN)
        if start < 0 or text.find(CLOSE, start) >= 0:
            return text
        body = text[start + len(OPEN):].strip()
        whole = body.startswith(("{", "[")) or body.endswith((_INVOKE_CLOSE, _WRONG_INVOKE_CLOSE))
        return text.rstrip() + "\n" + CLOSE if whole and self._invokes(body) else text

    def _close_at(self, buffer: str, start: int, streaming: bool = False) -> int:
        """A JSON body ends at the closer its JSON ends in front of: the `</tool_call>` an
        argument quotes closes nothing, or the text behind it would be read as the block's
        rest and the invoke quoted in front of it as the call. A JSON body that ends at no
        closer is still being written while the stream runs; once it has ended it is a block
        up to the first one, which `_invokes` reads no call from."""
        first = at = buffer.find(CLOSE, start)
        body = start + len(OPEN)
        if first < 0 or not _JSON_BODY_RE.match(buffer, body):
            return first
        while at >= 0:
            if self._json_entries(buffer[body:at]) is not None:
                if at > first:
                    trace(f"Qwen4 format: a JSON <tool_call> body quoting {buffer.count(CLOSE, first, at)} closer(s) "
                          f"in its values — the block ends at the closer behind its JSON")
                return at
            at = buffer.find(CLOSE, at + 1)
        if streaming:
            return -1
        trace("Qwen4 format: a JSON <tool_call> body whose JSON ends at none of its closers — a block up to the first")
        return first

    def _block_spans(self, text: str) -> list[tuple[int, int]]:
        """Every closed block of the text in order, as `(where it opens, where its closer stands)`."""
        spans, at = [], 0
        while (start := text.find(OPEN, at)) >= 0 and (close := self._close_at(text, start)) >= 0:
            spans.append((start, close))
            at = close + len(CLOSE)
        return spans

    def complete(self, buffer: str, streaming: bool = False) -> bool:
        return super().complete(buffer if streaming else self._closed(buffer), streaming)

    def extract(self, buffer: str) -> tuple[tuple[str, list[str], str] | None, str | None]:
        return super().extract(self._closed(buffer))

    def extract_all(self, text: str) -> list[tuple[str, list[str]]]:
        return super().extract_all(self._closed(text))

    def call_end(self, buffer: str) -> int:
        end = super().call_end(self._closed(buffer))
        return min(end, len(buffer))

    def unterminated(self, buffer: str) -> str | None:
        if name := super().unterminated(buffer):
            return name
        stripped = buffer.strip()
        match = _JSON_NAME_RE.search(stripped) if stripped.startswith(OPEN) else None
        return match.group(1).lower() if match else None

    def blocks(self, text: str) -> list[tuple[int, int, list[tuple[str, list[tuple[str, str]]]]]]:
        """Every block of the text in order as `(start, end, invokes)`, the invokes as
        `(name, [(parameter, value text)])` — what `RescueFormat` renders in the active syntax."""
        closed = self._closed(text)
        return [(start, min(close + len(CLOSE), len(text)), self._invokes(closed[start + len(OPEN):close]))
                for start, close in self._block_spans(closed)]

    def _cut_block(self, block: str, keep: int) -> str:
        """The block's first `keep` calls under the closer again: as written when they are
        native invokes, as native invokes when the body was JSON — which has no call to cut at."""
        block = self._closed(block)
        start = block.find(OPEN)
        end = self._close_at(block, start) if start >= 0 else -1
        calls = self._json_calls(block[start + len(OPEN):end]) if end >= 0 else []
        if not calls:
            return super()._cut_block(block, keep)
        if len(calls) <= keep:
            return block
        info(f"Qwen4 format: a block of {len(calls)} JSON calls cut to the {keep} that ran, stored as <function=…> invokes")
        return block[:start] + "\n".join(render_call(name, arguments) for name, arguments in calls[:keep])

    # --- the stored turn -------------------------------------------------------------------

    def rewritten(self, text: str) -> str:
        """The text with every block that is no native invoke written as one, a block per call."""
        closed, out, at, rewrote = self._closed(text), [], 0, 0
        for start, close in self._block_spans(closed):
            body = closed[start + len(OPEN):close]
            if (QwenFormat._invokes(body) and not self._json_calls(body)) or not (calls := self._invokes(body)):
                continue
            out += [closed[at:start], "\n".join(render_call(name, arguments) for name, arguments in calls)]
            at, rewrote = close + len(CLOSE), rewrote + len(calls)
        if rewrote:
            info(f"Stored turn rewritten: {rewrote} call(s) Qwen4 wrote as JSON or without the opener, as <function=…> invokes")
        return "".join(out) + closed[at:]
