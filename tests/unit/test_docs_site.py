"""docs/site.py builds the Pages site for CI and previews it locally: one page's failure must fail the build without
taking the other pages with it, and the preview has to notice exactly the files a page is made from."""
import html
import importlib.util
import io
import os
import re
from email.message import Message
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from assistant import Telemetry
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


def _one_page(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "PAGES", {"harbour": "The harbour."})
    monkeypatch.setattr(site, "MEDIA", {})
    monkeypatch.setattr(site, "POSTHOG_PROJECT_KEY", "phc_fictional")
    builder = tmp_path / "docs" / "harbour" / "build.py"
    builder.parent.mkdir(parents=True)
    builder.write_text("import sys, pathlib\nout = pathlib.Path(sys.argv[2])\nout.parent.mkdir(parents=True)\n"
                       "out.write_text('<html><head><title>Harbour</title></head><body>boats</body></html>')\n")
    return tmp_path / "out" / "harbour" / "index.html"


def test_a_published_page_carries_the_analytics_tag_in_its_head(site, tmp_path, monkeypatch):
    page = _one_page(site, tmp_path, monkeypatch)

    assert site.build(tmp_path / "out", tmp_path / "docs", published=True) is True

    head = page.read_text().split("</head>")[0]
    assert "https://eu-assets.i.posthog.com/static/array.js" in head and 'posthog.init("phc_fictional"' in head
    assert page.read_text().endswith("<body>boats</body></html>")


def test_the_visits_go_to_the_project_the_telemetry_goes_to(site):
    assert (site.POSTHOG_HOST, site.POSTHOG_PROJECT_KEY) == (Telemetry.POSTHOG_HOST, Telemetry.POSTHOG_PROJECT_KEY)


def test_the_preview_and_a_site_without_a_key_are_not_counted(site, tmp_path, monkeypatch):
    page = _one_page(site, tmp_path, monkeypatch)

    assert site.build(tmp_path / "out", tmp_path / "docs") is True
    assert "posthog" not in page.read_text()

    monkeypatch.setattr(site, "POSTHOG_PROJECT_KEY", "")
    assert site.build(tmp_path / "again", tmp_path / "docs", published=True) is True
    assert "posthog" not in (tmp_path / "again" / "harbour" / "index.html").read_text()


def test_the_published_root_leaves_for_the_repository_once_the_visit_is_sent(site, tmp_path, monkeypatch):
    _one_page(site, tmp_path, monkeypatch)

    assert site.build(tmp_path / "out", tmp_path / "docs", published=True) is True

    root = (tmp_path / "out" / "index.html").read_text()
    assert root.index("posthog.init(") < root.index("posthog.capture('$pageview'") < root.index("; go() }")
    assert 'onerror="go()"' in root
    assert f'location.replace("{site.REPOSITORY}#readme")' in root
    assert root.count("http-equiv") == 1 and "<noscript><meta http-equiv" in root   # or it leaves before the visit is sent


def test_the_root_without_a_key_redirects_at_once_and_the_preview_has_no_redirect(site, tmp_path, monkeypatch):
    _one_page(site, tmp_path, monkeypatch)
    assert site.build(tmp_path / "out", tmp_path / "docs") is True
    assert not (tmp_path / "out" / "index.html").exists()

    monkeypatch.setattr(site, "POSTHOG_PROJECT_KEY", "")
    assert site.build(tmp_path / "again", tmp_path / "docs", published=True) is True
    root = (tmp_path / "again" / "index.html").read_text()
    assert "posthog" not in root and "setTimeout" not in root
    assert f'content="0; url={site.REPOSITORY}#readme"' in root


def test_every_counted_link_of_the_readme_has_its_page_and_leads_to_a_file_that_exists(site):
    readme = next(path for path in REPO_DIR.iterdir() if path.name.lower() == "readme.md").read_text()
    files = [target.removeprefix(site.DOCUMENTS_URL) for target in site.LINKS.values()
             if target.startswith(site.DOCUMENTS_URL)]

    assert set(re.findall(re.escape(site.SITE_URL) + r"go/([^/)\"]+)/", readme)) == set(site.LINKS)
    assert [file for file in files if not (REPO_DIR / file).is_file()] == []


def test_a_counted_document_is_a_plain_link_of_the_readme_and_ends_in_its_own_image(site):
    readme = next(path for path in REPO_DIR.iterdir() if path.name.lower() == "readme.md").read_text()

    for name, file in site.COUNTED_DOCUMENTS.items():
        images = re.findall(re.escape(site.COUNTER_URL) + r"([^\"]+)\.gif", (REPO_DIR / file).read_text())
        assert images == [name], file
        assert f"]({file})" in readme, file      # the GitHub app follows it without leaving for the browser
    assert site.COUNTER_URL not in readme


def test_the_preview_of_a_counted_document_fetches_no_counting_image(site):
    pytest.importorskip("markdown_it")
    text = (REPO_DIR / site.COUNTED_DOCUMENTS["features"]).read_text()

    assert site.COUNTER_URL in text and site.COUNTER_URL not in site.render_markdown(text)


def test_a_readme_link_is_counted_by_its_name_and_then_followed(site, tmp_path, monkeypatch):
    _one_page(site, tmp_path, monkeypatch)
    monkeypatch.setattr(site, "LINKS", {"sails": site.DOCUMENTS_URL + "docs/sails.md"})

    assert site.build(tmp_path / "out", tmp_path / "docs", published=True) is True

    link = (tmp_path / "out" / "go" / "sails" / "index.html").read_text()
    leaves = link.index("; go() }")
    assert link.index("posthog.capture('readme_link', {\"link\": \"sails\"}") < leaves
    assert link.index("posthog.capture('$pageview'") < leaves    # Web analytics lists the paths of pageviews alone
    assert f'location.replace("{site.REPOSITORY}/blob/master/docs/sails.md")' in link


def test_the_reminder_is_counted_and_opens_one_email_with_the_readmes_install_command(site, tmp_path, monkeypatch):
    _one_page(site, tmp_path, monkeypatch)
    assert site.build(tmp_path / "out", tmp_path / "docs", published=True) is True

    page = (tmp_path / "out" / "go" / "remind" / "index.html").read_text()
    opened = re.search(r'location\.replace\("(mailto:[^"]+)"\)', page)[1]
    button = html.unescape(re.search(r'href="(mailto:[^"]+)"', page)[1])
    body = parse_qs(urlsplit(opened).query)["body"][0]
    command = next(line for line in body.splitlines() if line.startswith("curl"))
    readme = next(path for path in REPO_DIR.iterdir() if path.name.lower() == "readme.md").read_text()

    assert page.index("posthog.capture('readme_link', {\"link\": \"remind\"}") < page.index("; go() }")
    assert f"```bash\n{command}\n```" in readme
    assert button == opened
    assert "if (!gone)" in page     # the timeout fires after the count too: a second draft over the first


def test_a_readme_link_in_the_preview_stays_on_this_machine_uncounted(site, tmp_path, monkeypatch):
    _one_page(site, tmp_path, monkeypatch)
    monkeypatch.setattr(site, "LINKS", {"sails": site.DOCUMENTS_URL + "docs/sails.md",
                                        "film": site.SITE_URL + "sails.mp4"})

    assert site.build(tmp_path / "out", tmp_path / "docs") is True

    sails, film = ((tmp_path / "out" / "go" / name / "index.html").read_text() for name in ("sails", "film"))
    assert 'location.replace("/repo/docs/sails.md")' in sails and 'location.replace("/sails.mp4")' in film
    assert "posthog" not in sails + film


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


def get(site, root, path, asked=None):
    """What the preview answers a GET of `path` with — status, headers, body — without a socket."""
    handler = site.Preview.__new__(site.Preview)
    handler.directory, handler.path, handler.headers = str(root), path, Message()
    if asked:
        handler.headers["Range"] = asked
    handler.command, handler.request_version, handler.requestline = "GET", "HTTP/1.1", f"GET {path} HTTP/1.1"
    handler.client_address, handler.wfile = ("127.0.0.1", 0), io.BytesIO()
    handler.do_GET()
    head, _, body = handler.wfile.getvalue().partition(b"\r\n\r\n")
    status, *headers = head.decode().split("\r\n")
    return int(status.split()[1]), dict(line.split(": ", 1) for line in headers), body


@pytest.fixture
def recording(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "MEDIA", {"sails.mp4": "docs/images/sails_recording.mp4"})
    (tmp_path / "sails.mp4").write_bytes(bytes(range(100)))
    return tmp_path


@pytest.mark.parametrize("asked, first, last", [("bytes=10-19", 10, 19), ("bytes=-10", 90, 99), ("bytes=40-", 40, 99)])
def test_the_preview_answers_a_range_of_a_video_with_that_part_alone(site, recording, asked, first, last):
    """Safari plays a video only from a server that does: the part, where it lies in the whole, and its own length."""
    status, headers, body = get(site, recording, "/sails.mp4", asked)

    assert status == 206
    assert body == bytes(range(first, last + 1))
    assert headers["Content-Range"] == f"bytes {first}-{last}/100"
    assert int(headers["Content-Length"]) == len(body)
    assert headers["Content-Type"] == "video/mp4"


@pytest.mark.parametrize("asked", [None, "bytes=0-", "bytes=200-300", "bytes=0-1,5-9"])
def test_the_preview_answers_with_the_whole_video_when_no_part_of_it_is_asked_for(site, recording, asked):
    status, headers, body = get(site, recording, "/sails.mp4", asked)

    assert status == 200
    assert body == bytes(range(100))
    assert "Content-Range" not in headers
    assert headers["Accept-Ranges"] == "bytes"


def test_the_preview_has_no_media_the_build_did_not_write(site, recording):
    (recording / "sails.mp4").unlink()

    assert get(site, recording, "/sails.mp4")[0] == 404


def test_the_preview_answers_a_range_of_a_repository_file_too(site, tmp_path, monkeypatch):
    repo = empty_repo(tmp_path / "repo")
    (repo / "harbour.bin").write_bytes(b"0123456789")
    monkeypatch.setattr(site, "REPO", repo)

    status, headers, body = get(site, tmp_path, site.REPO_PATH + "harbour.bin", "bytes=2-5")

    assert (status, body, headers["Content-Range"]) == (206, b"2345", "bytes 2-5/10")


def test_the_preview_notices_a_new_recording_and_one_that_is_not_there_yet_is_no_change(site, tmp_path, monkeypatch):
    monkeypatch.setattr(site, "PAGES", {})
    monkeypatch.setattr(site, "MEDIA", {"sails.mp4": "docs/images/sails_recording.mp4"})
    video = tmp_path / "docs" / "images" / "sails_recording.mp4"
    video.parent.mkdir(parents=True)

    missing = site.snapshot(tmp_path)
    assert site.changed(missing, site.snapshot(tmp_path)) == []

    video.write_bytes(b"frames")
    recorded = site.snapshot(tmp_path)
    os.utime(video, ns=(1, 1))
    assert site.changed(missing, recorded) == [video]
    assert site.changed(recorded, site.snapshot(tmp_path)) == [video]
