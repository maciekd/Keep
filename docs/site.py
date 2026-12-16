"""Builds the GitHub Pages site (keep-ai.dev) and previews it on this machine. Standard library only.

    python3 docs/site.py                # preview: build, serve on localhost, open the browser
    python3 docs/site.py --out _site    # build alone, as the Pages workflow does

`PAGES` is the one list of the site's pages: each is a folder of docs/ whose build.py writes the page, served
under the folder's name. `MEDIA` is the files of the repository the site holds as they are. `LINKS` is the readme's
links that are counted: GitHub runs no script of ours, so each leads to a page here that counts the click and goes on.
A link to a document of the repository is not one of them — the GitHub app would leave for the browser — and the
document carries a counting image instead (`COUNTED_DOCUMENTS`).
The preview builds them into a temporary folder and builds again whenever a file a page is made from changes — the
source tree, the texts, a builder or its template — and the open tab reloads by itself. A build that fails prints what
is wrong and leaves the page as it last was.

The preview also shows the repository's Markdown the way GitHub lays it out, under /repo/: the readme at /repo/ and
every other document at its path, so the links between them and to the pages above lead somewhere. That part needs
markdown-it-py, which the venv has; the build needs nothing. Only what a push would publish is served there (tracked,
or new and not ignored): the checkout also holds an install's config, memory and logs."""
import argparse
import html
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

PAGES = {"atlas": "The Keep Atlas: a zoomable map of the server's architecture.",
         "integrations": "Every integration, with what it is and what it does."}
# Files of the repository at the site's root, under the name on the left. A video the readme links to plays from
# here: GitHub's page of a file shows none this large, and its raw address is a download.
MEDIA = {"voice.mp4": "docs/images/voice_interface.mp4"}
# What the pages are made from, beside their own folders: the builders read the tree, never import it.
SOURCES = ("src", "res")
SOURCE_SUFFIXES = {".py", ".sh", ".md", ".html"}
# The Markdown the preview renders and what it is shown beside, watched for the reload.
DOCUMENT_SUFFIXES = {".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".mp4"}
REPO_PATH = "/repo/"
SITE_URL = "https://keep-ai.dev/"
GITHUB_CSS = "https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.8.1/github-markdown.min.css"
ALERT = re.compile(r"\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*")
# PostHog counts the visits of the published pages, in the project the telemetry goes to (assistant/Telemetry.py has
# the same two values; the key is write-only and public). Cookieless: nothing is stored in the visitor's browser, and
# PostHog drops every event unless the project has "Enable cookieless tracking" on. The preview's pages carry no tag.
POSTHOG_HOST = "https://eu.i.posthog.com"
POSTHOG_PROJECT_KEY = "phc_nvbSSUXHLCDv5oDic5ULNwQXTJT2Xk4SrdMSQbMGjyCk"
POSTHOG_OPTIONS = {"defaults": "2026-08-30", "cookieless_mode": "always", "person_profiles": "never",
                   "disable_session_recording": True, "disable_surveys": True}
REPOSITORY = "https://github.com/maciekd/Keep"
DOCUMENTS_URL = REPOSITORY + "/blob/master/"
INSTALL_COMMAND = "curl -fsSL https://raw.githubusercontent.com/maciekd/Keep/release/install.sh | bash"
# The email a reader on a phone sends themselves. The tag on its link tells PostHog who came back through it.
REMINDER = "mailto:?subject=" + quote("Install Keep on my computer") + "&body=" + quote(
    f"Open Terminal on your Mac or Linux machine and paste this:\r\n\r\n{INSTALL_COMMAND}\r\n\r\n"
    f"About Keep: {SITE_URL}?utm_source=reminder\r\n", safe="")
# Where /go/<name>/ leads. A click is the event `readme_link` with the name as its `link`, and a pageview, the only
# event PostHog's Web analytics lists the paths of.
LINKS = {"app": "https://testflight.apple.com/join/mxRZAfM4",
         "voice": SITE_URL + "voice.mp4",
         "remind": REMINDER}
# The documents whose views are counted, each ending in the image COUNTER_URL + "<name>.gif": the event `doc_view`
# with the name as its `doc`, sent by the Worker of tools/view_counter, which answers for these names alone.
COUNTER_URL = "https://count.keep-ai.dev/"
COUNTED_DOCUMENTS = {"manual-install": "docs/manual-install.md",
                     "local-ai": "docs/local-ai.md",
                     "features": "docs/features.md"}
COUNTING_IMAGE = re.compile(r"<img src=\"%s[^>]*>\n?" % re.escape(COUNTER_URL))
# How long the root waits for PostHog's script before it redirects uncounted.
REDIRECT_WITHOUT_ANALYTICS_MS = 1500
DEFAULT_PORT = 8765
POLL_SECONDS = 0.5
VERSION_PATH = "/__version"
# Asks which build the server holds and loads the page again when the answer changes.
RELOAD = """<script>(() => { let seen; setInterval(async () => { try {
  const now = await (await fetch('%s', {cache: 'no-store'})).text();
  if (seen !== undefined && now !== seen) location.reload();
  seen = now; } catch {} }, 500); })()</script>""" % VERSION_PATH


def build(out: Path, docs: Path = HERE, published: bool = False) -> bool:
    """Every page into `out`, each by its own builder in a process of its own; whether all of them were built.
    A `published` build is the one visitors get: its pages are counted, and its root is the redirect to the
    repository where the preview has a front page of its own."""
    built = True
    for name in PAGES:
        page = out / name / "index.html"
        done = subprocess.run([sys.executable, str(docs / name / "build.py"), "--out", str(page)])
        built = built and done.returncode == 0
        if published and done.returncode == 0 and POSTHOG_PROJECT_KEY:
            page.write_text(counted(page.read_text(encoding="utf-8")), encoding="utf-8")
    if published:
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(redirect(REPOSITORY + "#readme", {"$pageview": {}}), encoding="utf-8")
    for name, target in LINKS.items():
        page = out / "go" / name / "index.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        leads = reminder if target.startswith("mailto:") else redirect
        page.write_text(leads(target, {"$pageview": {}, "readme_link": {"link": name}}) if published
                        else leads(previewed(target)), encoding="utf-8")
    for name, source in MEDIA.items():
        out.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(docs.parent / source, out / name)
        except OSError as error:
            print(f"site: {name} not built: {error}")
            built = False
    return built


def analytics(then: str = "", otherwise: str = "", **options) -> str:
    """The tag that loads PostHog and starts it; `then` is JavaScript to run once it has started, `otherwise` when
    the script cannot be loaded."""
    script = POSTHOG_HOST.replace(".i.posthog.com", "-assets.i.posthog.com") + "/static/array.js"
    start = json.dumps({"api_host": POSTHOG_HOST, **POSTHOG_OPTIONS, **options})
    failed = f' onerror="{otherwise}"' if otherwise else ""
    return (f"<script>function countVisit() {{ posthog.init({json.dumps(POSTHOG_PROJECT_KEY)}, {start}); {then} }}</script>"
            f'<script async src="{script}" onload="countVisit()"{failed}></script>')


def counted(text: str) -> str:
    """The page with the analytics tag in it."""
    return text.replace("</head>", analytics() + "</head>", 1) if "</head>" in text else text + analytics()


def previewed(target: str) -> str:
    """Where a link leads in the preview: to this machine's copy of what the site or the repository holds."""
    return target.replace(DOCUMENTS_URL, REPO_PATH).replace(SITE_URL, "/")


def redirect(target: str, events: dict[str, dict] | None = None) -> str:
    """A page that goes straight on to `target`, sending `events` (each name with its properties) on the way."""
    head = ('<!doctype html><meta charset="utf-8"><title>Keep</title>\n'
            '<meta name="color-scheme" content="light dark">\n'
            f'<link rel="canonical" href="{target.partition("#")[0]}">\n')
    if not (events and POSTHOG_PROJECT_KEY):
        return head + f'<meta http-equiv="refresh" content="0; url={target}">\n' + leaving(target)
    return head + f'<noscript><meta http-equiv="refresh" content="0; url={target}"></noscript>\n' + leaving(target, events)


def reminder(target: str, events: dict[str, dict] | None = None) -> str:
    """The page that opens the email `target`. It stays on screen behind the mail app, so unlike a redirect it has
    something to show, and a button for a browser that opens no app without a tap."""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Install Keep on your computer</title>\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<meta name="color-scheme" content="light dark"><meta name="robots" content="noindex">\n'
            '<style>body{font:17px/1.5 system-ui,sans-serif;max-width:420px;margin:18vh auto;padding:0 24px;text-align:center}'
            'h1{font-size:26px;line-height:1.25}.mail{display:block;margin:28px 0;padding:14px;border-radius:12px;'
            'background:#0969da;color:#fff;font-weight:600;text-decoration:none}</style></head>\n'
            '<body><h1>Send Keep to your computer</h1>'
            '<p>An email with the install command opens now. Send it to yourself.</p>'
            f'<a class="mail" href="{html.escape(target)}">Open the email</a>'
            f'<a href="{REPOSITORY}#readme">Back to the readme</a>\n' + leaving(target, events) + '</body></html>')


def leaving(target: str, events: dict[str, dict] | None = None) -> str:
    """The scripts that go on to `target`, once, after `events` are sent."""
    if not (events and POSTHOG_PROJECT_KEY):
        return f'<script>location.replace("{target}")</script>\n'
    # Sent as beacons, past PostHog's queue: the requests outlive the page, so the redirect need not wait for them.
    visit = "".join(f"posthog.capture('{event}', {json.dumps(properties)}, "
                    "{send_instantly: true, transport: 'sendBeacon'}); " for event, properties in events.items()) + "go()"
    tag = analytics(visit, "go()", capture_pageview=False, capture_pageleave=False, autocapture=False,
                    advanced_disable_flags=True)
    return (f'<script>let gone; function go() {{ if (!gone) {{ gone = true; location.replace("{target}") }} }}\n'
            f'setTimeout(go, {REDIRECT_WITHOUT_ANALYTICS_MS})</script>\n{tag}\n')


def snapshot(repo: Path = REPO) -> dict[Path, int]:
    """When each file a page is made from was last written."""
    found = [*repo.glob("*.py"), *repo.glob("*.sh"), *(repo / source for source in MEDIA.values())]
    for folder in (*SOURCES, *(f"docs/{name}" for name in PAGES)):
        found += (path for path in (repo / folder).rglob("*") if path.suffix in SOURCE_SUFFIXES and "out" not in path.parts)
    stamps = {}
    for path in found:
        try:
            stamps[path] = path.stat().st_mtime_ns
        except OSError:     # gone between the listing and the look
            pass
    return stamps


def documents(repo: Path = REPO) -> dict[Path, int]:
    """When the Markdown of the repository and the pictures beside it were last written."""
    found = [*repo.glob("*.md"), *(path for path in (repo / "docs").rglob("*")
                                   if path.suffix in DOCUMENT_SUFFIXES and "out" not in path.parts)]
    stamps = {}
    for path in found:
        try:
            stamps[path] = path.stat().st_mtime_ns
        except OSError:
            pass
    return stamps


def changed(before: dict[Path, int], after: dict[Path, int]) -> list[Path]:
    return sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))


def index() -> str:
    """The preview's front page. The published site has none: its root redirects to the repository."""
    rows = f'<li><a href="{REPO_PATH.lstrip("/")}">readme</a> The repository\'s front page, as GitHub lays it out.</li>'
    rows += "".join(f'<li><a href="{name}/">{name}/</a> {html.escape(what)}</li>' for name, what in PAGES.items())
    return ('<!doctype html><meta charset="utf-8"><title>keep-ai.dev, local preview</title>'
            '<meta name="color-scheme" content="light dark">'
            '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:640px;margin:12vh auto;padding:0 20px}'
            'li{margin:8px 0}a{font-weight:600;margin-right:8px}small{opacity:.6}</style>'
            f'<body><h1>keep-ai.dev</h1><ul>{rows}</ul>'
            '<small>Local preview. The published root redirects to the repository.</small></body>')


def page(root: Path, path: str) -> str | None:
    """The HTML the preview answers `path` with, the reload script in it; None for what is no page of the site."""
    if path == "/":
        text = index()
    else:
        file = root / path.lstrip("/")
        file = file / "index.html" if path.endswith("/") else file
        if file.suffix != ".html" or not file.is_file() or root not in file.resolve().parents:
            return None
        text = file.read_text(encoding="utf-8")
    return with_reload(text)


def with_reload(text: str) -> str:
    return text.replace("</body>", RELOAD + "</body>") if "</body>" in text else text + RELOAD


def public(repo: Path, path: str) -> Path | None:
    """The file of the repository `path` names, when a push would publish it: tracked, or new and not ignored.
    An empty path is the readme."""
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "-co", "--exclude-standard", "--",
                             path or ":(icase)readme.md"], capture_output=True, text=True).stdout.splitlines()
    return repo / listed[0] if len(listed) == 1 and (not path or listed[0] == path) else None


def _slug(heading: str) -> str:
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading.lower()).strip())


def render_markdown(text: str) -> str:
    """Markdown as GitHub shows it, near enough to judge a layout: tables, raw HTML, the `[!NOTE]` alerts and a
    heading's anchor — without the `style` attributes and the scripts GitHub removes, and with the site's own
    address leading to this preview."""
    from markdown_it import MarkdownIt
    from markdown_it.token import Token

    markdown = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    tokens = markdown.parse(COUNTING_IMAGE.sub("", text))     # a preview is no view
    out = []
    for i, token in enumerate(tokens):
        out.append(token)
        if token.type == "heading_open":
            token.attrSet("id", _slug(tokens[i + 1].content))
        alert = token.type == "blockquote_open" and tokens[i + 2].type == "inline" and ALERT.match(tokens[i + 2].content)
        if alert:
            kind, inline = alert.group(1).lower(), tokens[i + 2]
            close = next(t for t in tokens[i:] if t.type == "blockquote_close" and t.level == token.level)
            token.tag = close.tag = "div"
            token.attrSet("class", f"markdown-alert markdown-alert-{kind}")
            inline.content = inline.content[alert.end():]
            inline.children = markdown.parseInline(inline.content)[0].children
            title = Token("html_block", "", 0)
            title.content = f'<p class="markdown-alert-title">{kind.capitalize()}</p>\n'
            out.append(title)
    rendered = markdown.renderer.render(out, markdown.options, {})
    rendered = re.sub(r"<(script|style)\b.*?</\1>", "", rendered, flags=re.S | re.I)
    rendered = re.sub(r"""\sstyle=("[^"]*"|'[^']*')""", "", rendered, flags=re.I)
    return rendered.replace(f'href="{SITE_URL}', 'href="/')


def document(name: str, text: str) -> str:
    """A Markdown file as a page: GitHub's stylesheet, in a box as wide as the readme's on the repository's page."""
    try:
        body = render_markdown(text)
    except ImportError:
        body = "<p>Rendering Markdown needs markdown-it-py: run the preview with the venv's Python.</p>"
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(name)}</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            f'<link rel="stylesheet" href="{GITHUB_CSS}">'
            '<style>body{margin:0;padding:24px 16px;background:#fff}'
            '@media (prefers-color-scheme: dark){body{background:#0d1117}}'
            '.file{max-width:896px;margin:0 auto;border:1px solid #d1d9e0b3;border-radius:6px}'
            '@media (prefers-color-scheme: dark){.file{border-color:#3d444db3}}'
            '.file>header{padding:12px 16px;border-bottom:1px solid;border-color:inherit;font:600 14px system-ui,sans-serif;color:#1f2328}@media (prefers-color-scheme: dark){.file>header{color:#f0f6fc}}'
            '.file>header a{color:inherit;text-decoration:none;opacity:.6;font-weight:400}'
            '.markdown-body{padding:32px;border-radius:0 0 6px 6px}</style></head><body>'
            f'<div class="file"><header><a href="/">local preview</a> / {html.escape(name)}</header>'
            f'<article class="markdown-body">{body}</article></div></body></html>')


def repo_file(repo: Path, path: str) -> tuple[bytes, str] | None:
    """What /repo/<path> answers with, and its content type: Markdown rendered, a picture as it is, any other file
    as text; None for what a push would not publish."""
    file = public(repo, path)
    if file is None:
        return None
    if file.suffix == ".md":
        return with_reload(document(file.relative_to(repo).as_posix(), file.read_text(encoding="utf-8"))).encode(), \
            "text/html; charset=utf-8"
    if file.suffix in DOCUMENT_SUFFIXES:
        return file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return file.read_bytes(), "text/plain; charset=utf-8"


def span(asked: str, size: int) -> tuple[int, int]:
    """The first and the last byte a Range header asks for of `size` bytes: all of them for none, and for one that
    is not a single range inside the file. Safari plays a video only from a server that answers these."""
    found = re.fullmatch(r"bytes=(\d*)-(\d*)", asked.strip())
    if not found or not any(found.groups()):
        return 0, size - 1
    if not found[1]:
        first, last = size - int(found[2]), size - 1
    else:
        first, last = int(found[1]), min(int(found[2] or size - 1), size - 1)
    return (first, last) if 0 <= first <= last else (0, size - 1)


class Preview(SimpleHTTPRequestHandler):
    """Serves the built site; `version` names the build the pages on screen ask about."""
    version = "0"

    def do_GET(self):
        path = urlsplit(self.path).path
        root = Path(self.directory).resolve()
        if path == VERSION_PATH:
            return self._answer(Preview.version.encode(), "text/plain")
        if path.startswith(REPO_PATH):
            found = repo_file(REPO, unquote(path[len(REPO_PATH):]))
            return self._answer(*found) if found else self.send_error(404, "Not a file a push would publish")
        if path.lstrip("/") in MEDIA and (root / path.lstrip("/")).is_file():
            return self._answer((root / path.lstrip("/")).read_bytes(), mimetypes.guess_type(path)[0])
        if (root / path.lstrip("/")).is_dir() and not path.endswith("/"):
            self.send_response(301)
            self.send_header("Location", path + "/")
            return self.end_headers()
        text = page(root, path)
        if text is None:
            return super().do_GET()
        self._answer(text.encode(), "text/html; charset=utf-8")

    def _answer(self, body: bytes, content_type: str):
        first, last = span(self.headers.get("Range", ""), len(body))
        if (first, last) == (0, len(body) - 1):
            self.send_response(200)
        else:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
            body = body[first:last + 1]
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _server(port: int, root: Path) -> ThreadingHTTPServer:
    """On `port`, or on a free one when that is taken."""
    handler = partial(Preview, directory=str(root))
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:
        print(f"site: port {port} is taken, using a free one")
        return ThreadingHTTPServer(("127.0.0.1", 0), handler)


def _under_the_venv():
    """Starts the preview again under the venv's Python when this one cannot render Markdown."""
    venv = REPO / ".venv" / "bin" / "python"
    if importlib.util.find_spec("markdown_it") is None and venv.is_file() and Path(sys.executable) != venv:
        os.execv(str(venv), [str(venv), *sys.argv])


def preview(port: int, open_browser: bool) -> int:
    _under_the_venv()
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # a kill leaves no temporary folder behind either
    with tempfile.TemporaryDirectory(prefix="keep-site-") as folder:
        out = Path(folder)
        build(out)
        Preview.version = str(time.time_ns())
        server = _server(port, out)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://localhost:{server.server_address[1]}/"
        print(f"site: {url}   (Ctrl-C stops; a change to the source or a document rebuilds and reloads)")
        if open_browser:
            webbrowser.open(url)
        seen, shown = snapshot(), documents()
        try:
            while True:
                time.sleep(POLL_SECONDS)
                now, showing = snapshot(), documents()
                files = changed(seen, now)
                if files:
                    print(f"site: {files[0].relative_to(REPO)}{f' and {len(files) - 1} more' if len(files) > 1 else ''} changed")
                    build(out)
                if files or showing != shown:
                    seen, shown = now, showing
                    Preview.version = str(time.time_ns())
        except KeyboardInterrupt:
            print()
        server.shutdown()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="build the site into this folder and stop")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    if args.out:
        return 0 if build(args.out, published=True) else 1
    return preview(args.port, not args.no_open)


if __name__ == "__main__":
    sys.exit(main())
