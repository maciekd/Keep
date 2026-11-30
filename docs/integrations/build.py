"""Builds the integrations page: docs/integrations/out/index.html, every integration of the tree with the name and
the two texts the console's Catalog tab shows for it. Standard library only, so CI runs it without the venv.

    python3 docs/integrations/build.py [--out PATH]

Nothing is listed by hand: an integration is a class that descends from `Integration`, its name is its constant
`name`, and its texts are the first two paragraphs of its docstring (`Integration.description()` / `details()`), all
read from the source without importing it. The cards stand in groups, the class's constant `category`, in the order of
`GROUPS`. Exits 1 when one of them has no constant name, no description or no group of that list; `problems()` is
the same check for the unit test."""
import argparse
import ast
import html
import re
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
SOURCE_URL = "https://github.com/maciekd/Keep/tree/master/"

BASE = "Integration"
FEED = "Feed"
# The base class and the monitor's stand-ins for a disabled or unbuilt integration: no integrations themselves.
FRAMEWORK = "assistant/integration"
FOLDERS = "integrations"
# What a card is tagged with, each with what the tag means (the tooltip and the legend).
TAGS = {"feed": "what arrives there lands in Keep's history by itself",
        "private data": "messages, mail, calendars, photos or cameras",
        "needs macOS": "left out on a Linux server"}
# The groups an integration's `category` names, in the order the page shows them.
GROUPS = ("Home", "Cameras", "Cars", "Music", "Mail & calendar", "Messages", "Photos & files", "Everyday", "Web",
          "Voices", "Keep itself")

CLASS_HEAD = re.compile(r"^class (\w+)\(([^)]*)\)", re.M)


class Entry(NamedTuple):
    """One integration as the page shows it; `name` is None when the class has no constant one."""
    name: str | None
    cls: str
    description: str
    details: str
    tags: tuple[str, ...]
    file: str       # relative to the repository
    category: str = ""

    @property
    def source(self) -> str:
        """What the card links to: the integration's folder under src/integrations, else its file."""
        parts = Path(self.file).parts
        return "/".join(parts[:-1]) if FOLDERS in parts[:-2] else self.file


def _bases(text: str) -> dict[str, list[str]]:
    """The classes a source text defines, each with the bare names of its bases."""
    return {name: [b.strip().rsplit(".", 1)[-1] for b in bases.split(",") if b.strip() and "=" not in b]
            for name, bases in CLASS_HEAD.findall(text)}


def _descendants(bases: dict[str, list[str]]) -> set[str]:
    found = {BASE}
    while True:
        more = {name for name, of in bases.items() if name not in found and found.intersection(of)}
        if not more:
            return found - {BASE}
        found |= more


def _paragraphs(doc: str | None) -> list[str]:
    """As `Integration._paragraphs`: the docstring's paragraphs, each on one line."""
    return [" ".join(part.split()) for part in re.split(r"\n\s*\n", doc or "") if part.strip()]


def _constant(node: ast.ClassDef, attribute: str, module: ast.Module):
    """The constant a class body gives `attribute` — assigned, or returned by a property that names it or a
    constant of the module; None when the class does not set it."""
    for statement in node.body:
        if isinstance(statement, ast.Assign) and any(getattr(t, "id", None) == attribute for t in statement.targets) \
                or isinstance(statement, ast.AnnAssign) and getattr(statement.target, "id", None) == attribute:
            if isinstance(statement.value, ast.Constant):
                return statement.value.value
        if isinstance(statement, ast.FunctionDef) and statement.name == attribute:
            returned = [n.value for n in ast.walk(statement) if isinstance(n, ast.Return)]
            if len(returned) == 1 and isinstance(returned[0], ast.Constant):
                return returned[0].value
            if len(returned) == 1 and isinstance(returned[0], ast.Name):
                return next((s.value.value for s in module.body if isinstance(s, ast.Assign)
                             and isinstance(s.value, ast.Constant)
                             and any(getattr(t, "id", None) == returned[0].id for t in s.targets)), None)
    return None


def catalog(src: Path = SRC) -> list[Entry]:
    """Every integration under `src`, by name."""
    texts = {path: path.read_text(encoding="utf-8") for path in sorted(src.rglob("*.py"))}
    bases: dict[str, list[str]] = {}
    for text in texts.values():
        bases.update(_bases(text))
    wanted = _descendants(bases)

    classes: dict[str, tuple[Path, ast.ClassDef, ast.Module]] = {}
    for path, text in texts.items():
        if wanted.intersection(_bases(text)):
            module = ast.parse(text)
            classes.update({node.name: (path, node, module) for node in module.body
                            if isinstance(node, ast.ClassDef) and node.name in wanted})

    def inherited(cls: str, attribute: str):
        """The class's own value, else the first one a base gives, in the order Python would look."""
        if cls not in classes:
            return None
        _, node, module = classes[cls]
        value = _constant(node, attribute, module)
        return value if value is not None else next(
            (v for v in (inherited(base, attribute) for base in bases[cls]) if v is not None), None)

    def is_a(cls: str, ancestor: str) -> bool:
        return ancestor in bases.get(cls, ()) or any(is_a(base, ancestor) for base in bases.get(cls, ()))

    entries = []
    for cls, (path, node, _) in classes.items():
        relative = path.relative_to(src)
        if relative.parent.as_posix() == FRAMEWORK:
            continue
        paragraphs = _paragraphs(ast.get_docstring(node, clean=False))
        tags = [tag for tag, on in (("feed", is_a(cls, FEED)), ("private data", inherited(cls, "sensitive")),
                                    ("needs macOS", inherited(cls, "mac_only"))) if on]
        entries.append(Entry(inherited(cls, "name"), cls, next(iter(paragraphs), ""), next(iter(paragraphs[1:]), ""),
                             tuple(tags), path.relative_to(src.parent).as_posix(), inherited(cls, "category") or ""))
    return sorted(entries, key=lambda e: (e.name or e.cls).lower())


def problems(entries: list[Entry]) -> list[str]:
    """What keeps the page from being built: an integration it could not name or has nothing to say about."""
    found = [f"{e.cls} has no constant `name`: return a string, or a module constant, from its name property"
             for e in entries if not e.name]
    found += [f"{e.cls} has no description: open its docstring with what it is, in a few words"
              for e in entries if not e.description]
    found += [f"{e.cls} has no group: give it a constant `category`, one of {', '.join(GROUPS)}"
              for e in entries if e.category not in GROUPS]
    names = [e.name for e in entries if e.name]
    found += [f"two integrations are named {name}" for name in sorted({n for n in names if names.count(n) > 1})]
    return found


def _text(text: str) -> str:
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text, quote=False))


def _card(entry: Entry) -> str:
    tags = "".join(f'<li title="{html.escape(TAGS[tag])}">{html.escape(tag)}</li>' for tag in entry.tags)
    return (f'<article class="card" id="{html.escape(_slug(entry.name))}">'
            f"<h3>{html.escape(entry.name)}</h3>"
            f'<p class="what">{_text(entry.description)}</p>'
            + (f'<p class="does">{_text(entry.details)}</p>' if entry.details else "")
            + f'<footer><ul class="tags">{tags}</ul>'
            f'<a href="{SOURCE_URL}{html.escape(entry.source)}">source</a></footer></article>')


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _group(name: str, entries: list[Entry]) -> str:
    return (f'<section class="group" id="{_slug(name)}"><h2>{html.escape(name)} <span>{len(entries)}</span></h2>'
            '<div class="grid">\n' + "\n".join(_card(entry) for entry in entries) + "\n</div></section>")


def render(entries: list[Entry]) -> str:
    legend = "".join(f"<li><b>{html.escape(tag)}</b> {html.escape(meaning)}</li>" for tag, meaning in TAGS.items())
    template = (HERE / "template.html").read_text(encoding="utf-8")
    grouped = {name: [e for e in entries if e.category == name] for name in GROUPS}
    grouped = {name: cards for name, cards in grouped.items() if cards}
    return (template.replace("__COUNT__", str(len(entries))).replace("__LEGEND__", legend)
            .replace("__NAV__", "".join(f'<a href="#{_slug(name)}">{html.escape(name)}</a>' for name in grouped))
            .replace("__CARDS__", "\n".join(_group(name, cards) for name, cards in grouped.items())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "out" / "index.html")
    args = parser.parse_args()
    entries = catalog()
    found = problems(entries)
    for p in found:
        print(f"integrations: {p}", file=sys.stderr)
    if found:
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(entries), encoding="utf-8")
    print(f"integrations: {len(entries)} integrations → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
