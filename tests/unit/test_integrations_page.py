"""The integrations page (docs/integrations) is built by CI without the venv, so it reads the tree instead of
importing it: what it says of an integration has to be what the running server says, and a class it cannot name
stops the build instead of leaving a card out."""
import hashlib
import importlib
import importlib.util
import textwrap
from pathlib import Path

import pytest

from assistant.integration.Feed import Feed
from assistant.integration.bootstrap import integration_classes
from assistant.tools.WebAccess import WebAccess
from common.Paths import REPO_DIR


@pytest.fixture(scope="module")
def page():
    spec = importlib.util.spec_from_file_location("integrations_page", REPO_DIR / "docs" / "integrations" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CATALOG_KEY = "keep/integrations_page_catalog"


def _sources(page) -> str:
    """What the catalog is read from, as it stands: every source file with its size and the time it was written."""
    files = [Path(page.__file__), *sorted(page.SRC.rglob("*.py"))]
    stats = [(str(path), stat.st_size, stat.st_mtime_ns) for path in files for stat in [path.stat()]]
    return hashlib.sha1(repr(stats).encode()).hexdigest()


@pytest.fixture(scope="module")
def entries(page, request):
    """The catalog of the real tree. Reading it parses every integration's source — 170 ms, in each worker that
    has one of these tests — so it is kept in pytest's cache and read again only when a source file has changed."""
    cache, sources = getattr(request.config, "cache", None), _sources(page)
    kept = cache.get(CATALOG_KEY, None) if cache else None
    if kept and kept.get("sources") == sources:
        return [page.Entry(*entry[:4], tuple(entry[4]), *entry[5:]) for entry in kept["entries"]]
    found = page.catalog()
    if cache:
        cache.set(CATALOG_KEY, {"sources": sources, "entries": found})
    return found


def _class(entry):
    module = importlib.import_module(entry.file.removeprefix("src/").removesuffix(".py").replace("/", "."))
    return getattr(module, entry.cls)


def test_the_tree_builds_a_page(page, entries):
    assert page.problems(entries) == []


def test_a_card_says_what_the_class_says_of_itself(entries):
    for entry in entries:
        cls = _class(entry)
        said = (cls.config_name(), cls.description(), cls.details(),
                issubclass(cls, Feed), bool(cls.sensitive), bool(cls.mac_only), cls.category)
        read = (entry.name, entry.description, entry.details,
                "feed" in entry.tags, "private data" in entry.tags, "needs macOS" in entry.tags, entry.category)
        assert read == said, entry.cls


def test_every_discovered_integration_has_a_card(entries):
    listed = {entry.cls for entry in entries}
    assert {cls.__name__ for cls in integration_classes() + [WebAccess]} <= listed


def _tree(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return tmp_path / "src"


FRAMEWORK = '''
    class Integration(ABC):
        """The base."""
        mac_only: bool = False

    class DisabledIntegration(Integration):
        """A stand-in."""
'''


def test_a_subclass_of_an_integration_is_one_with_what_it_inherits(page, tmp_path):
    src = _tree(tmp_path, {
        "assistant/integration/Integration.py": FRAMEWORK,
        "integrations/boat/BoatIntegration.py": '''
            NAME = "Boat"

            class BoatIntegration(Integration, Feed):
                """Where the boat is.

                Follows the boat's position.

                Notes for the reader of the code."""
                mac_only = True

                @property
                def name(self):
                    return NAME
        ''',
        "interfaces/dinghy/Dinghy.py": '''
            class Dinghy(
                    boats.BoatIntegration,
                    metaclass=Meta):
                """The boat's boat."""
                name = "Dinghy"
        '''})

    boat, dinghy = page.catalog(src)

    assert (boat.name, boat.description, boat.details) == ("Boat", "Where the boat is.", "Follows the boat's position.")
    assert boat.source == "src/integrations/boat"
    assert (dinghy.name, dinghy.tags, dinghy.details) == ("Dinghy", ("feed", "needs macOS"), "")
    assert dinghy.source == "src/interfaces/dinghy/Dinghy.py"


def test_an_integration_the_page_cannot_name_or_describe_stops_the_build(page, tmp_path):
    src = _tree(tmp_path, {
        "assistant/integration/Integration.py": FRAMEWORK,
        "integrations/boat/BoatIntegration.py": '''
            class BoatIntegration(Integration):
                """Where the boat is."""
                category = "Cars"

                @property
                def name(self):
                    return self._config["name"]

            class RaftIntegration(Integration):
                name = "Raft"
                category = "Boats"
        '''})

    found = page.problems(page.catalog(src))

    assert len(found) == 3
    assert any("BoatIntegration" in p and "name" in p for p in found)
    assert any("RaftIntegration" in p and "description" in p for p in found)
    assert any("RaftIntegration" in p and "group" in p for p in found)


def test_the_cards_stand_under_their_groups_in_the_groups_order_and_an_empty_group_is_left_out(page):
    first, last = page.GROUPS[0], page.GROUPS[-1]
    entries = [page.Entry("Raft", "RaftIntegration", "A raft.", "", (), "src/x/Raft.py", last),
               page.Entry("Boat", "BoatIntegration", "A boat.", "", (), "src/x/Boat.py", first)]

    main = page.render(entries).split("<main", 1)[1]

    assert main.index(first) < main.index("Boat") < main.index(last) < main.index("Raft")
    assert not any(f">{group} <span>" in main for group in page.GROUPS[1:-1])


def test_a_docstring_cannot_write_markup_into_the_page(page):
    entry = page.Entry("Boat <script>", "BoatIntegration", "Sails <b>fast</b> with `tack`.", "", (), "src/x/Boat.py",
                       page.GROUPS[0])

    html = page.render([entry])

    assert "<script>" not in html.split("<main", 1)[1].split("</main>", 1)[0]
    assert "<b>fast</b>" not in html
    assert "<code>tack</code>" in html
