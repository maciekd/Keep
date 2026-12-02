"""docs/site.py builds the Pages site for CI and previews it locally: one page's failure must fail the build without
taking the other pages with it, and the preview has to notice exactly the files a page is made from."""
import importlib.util
import os
from types import SimpleNamespace

import pytest

from common.Paths import REPO_DIR

from .git_sandbox import empty_repo, spawn


@pytest.fixture(scope="module")
def site():
    spec = importlib.util.spec_from_file_location("docs_site", REPO_DIR / "docs" / "site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDER = "import sys, pathlib\nout = pathlib.Path(sys.argv[2])\nout.parent.mkdir(parents=True)\nout.write_text('built')\n"


def test_every_page_has_its_builder(site):
    assert [name for name in site.PAGES if not (REPO_DIR / "docs" / name / "build.py").is_file()] == []


def test_every_media_file_is_in_the_repository_and_starts_a_pages_build(site):
    workflow = (REPO_DIR / ".github" / "workflows" / "pages.yml").read_text()

    assert [source for source in site.MEDIA.values() if not (REPO_DIR / source).is_file()] == []
    assert [source for source in site.MEDIA.values() if f'"{source}"' not in workflow] == []


def test_the_build_puts_the_media_at_the_root_and_fails_without_a_file_of_it(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "PAGES", {})
    monkeypatch.setattr(site, "MEDIA", {"sails.mp4": "docs/images/sails_recording.mp4"})
    (tmp_path / "docs" / "images").mkdir(parents=True)

    assert site.build(tmp_path / "out", tmp_path / "docs") is False

    (tmp_path / "docs" / "images" / "sails_recording.mp4").write_bytes(b"frames")
    assert site.build(tmp_path / "out", tmp_path / "docs") is True
    assert (tmp_path / "out" / "sails.mp4").read_bytes() == b"frames"


@pytest.mark.parametrize("asked, answered", [
    ("", (0, 99)), ("bytes=0-", (0, 99)), ("bytes=10-19", (10, 19)), ("bytes=90-500", (90, 99)),
    ("bytes=-10", (90, 99)), ("bytes=40-", (40, 99)),
    ("bytes=200-300", (0, 99)), ("bytes=30-20", (0, 99)), ("bytes=0-1,5-9", (0, 99)), ("bytes=-", (0, 99)),
    ("bytes=-500", (0, 99)), ("lines=1-2", (0, 99))])
def test_a_range_is_the_bytes_asked_for_and_the_whole_file_when_it_makes_no_sense(site, asked, answered):
    assert site.span(asked, 100) == answered


def test_a_page_that_fails_fails_the_build_and_the_others_are_still_built(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "MEDIA", {})
    monkeypatch.setattr(site, "PAGES", {"broken": "", "fine": ""})
    for name, text in (("broken", "import sys\nsys.exit(1)\n"), ("fine", BUILDER)):
        (tmp_path / "docs" / name).mkdir(parents=True)
        (tmp_path / "docs" / name / "build.py").write_text(text)

    assert site.build(tmp_path / "out", tmp_path / "docs") is False
    assert (tmp_path / "out" / "fine" / "index.html").read_text() == "built"

    monkeypatch.setattr(site, "PAGES", {"fine": ""})
    assert site.build(tmp_path / "again", tmp_path / "docs") is True


def test_the_preview_notices_a_source_and_not_what_a_build_wrote(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "PAGES", {"boats": ""})
    monkeypatch.setattr(site, "MEDIA", {})
    source, template, built, compiled = (tmp_path / "src" / "Boat.py", tmp_path / "docs" / "boats" / "template.html",
                                         tmp_path / "docs" / "boats" / "out" / "index.html",
                                         tmp_path / "src" / "__pycache__" / "Boat.pyc")
    for path in (source, template, built, compiled):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    before = site.snapshot(tmp_path)
    for path in (source, built, compiled):
        os.utime(path, ns=(1, 1))
    template.unlink()

    assert site.changed(before, site.snapshot(tmp_path)) == sorted([source, template])


def test_a_page_is_served_with_the_reload_and_nothing_outside_the_site_is(site, tmp_path):
    root = tmp_path / "site"
    (root / "boats").mkdir(parents=True)
    (root / "boats" / "index.html").write_text("<body>Boats</body>")
    (root / "boats" / "chart.json").write_text("{}")
    (tmp_path / "secret.html").write_text("<body>Elsewhere</body>")

    served = site.page(root, "/boats/")
    assert "Boats" in served and site.VERSION_PATH in served
    assert served.index(site.VERSION_PATH) < served.index("</body>")
    assert all(f'href="{name}/"' in site.page(root, "/") for name in site.PAGES)
    assert site.page(root, "/boats/chart.json") is None
    assert site.page(root, "/../secret.html") is None


def test_markdown_is_rendered_the_way_github_treats_it(site):
    rendered = site.render_markdown(
        "## Try it out!\n\n"
        "> [!TIP]\n> Ask **Keep**.\n\n"
        '<p style="color:red" align="center">Centred</p>\n\n'
        f"[every integration]({site.SITE_URL}integrations/)\n\n"
        "<script>alert(1)</script>\n")

    assert '<h2 id="try-it-out">' in rendered
    assert "markdown-alert-tip" in rendered and "[!TIP]" not in rendered and "<blockquote>" not in rendered
    assert "<strong>Keep</strong>" in rendered
    assert 'align="center"' in rendered and "style=" not in rendered and "alert(1)" not in rendered
    assert 'href="/integrations/"' in rendered


def test_only_what_a_push_would_publish_is_served_from_the_checkout(site, tmp_path, monkeypatch):
    # Nine `git ls-files`: each through the sandbox's spawn, and the repository written without a process.
    monkeypatch.setattr(site, "subprocess", SimpleNamespace(run=lambda command, **_: spawn(command)))
    empty_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("memory/\nconfig.yaml\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "memory").mkdir()
    for name, text in (("ReadMe.md", "# The boat"), ("docs/sails.md", "About sails"), ("memory/bank.md", "Marcus's notes"),
                       ("config.yaml", "token: x"), ("install.sh", "echo boat")):
        (tmp_path / name).write_text(text)

    front, front_type = site.repo_file(tmp_path, "")
    assert "The boat" in front.decode() and front_type.startswith("text/html")
    assert "About sails" in site.repo_file(tmp_path, "docs/sails.md")[0].decode()
    assert site.repo_file(tmp_path, "install.sh") == (b"echo boat", "text/plain; charset=utf-8")
    for private in ("memory/bank.md", "config.yaml", "memory", "../" + tmp_path.name + "/config.yaml", "missing.md"):
        assert site.repo_file(tmp_path, private) is None, private
