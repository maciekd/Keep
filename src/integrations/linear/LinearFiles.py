"""The files of a Linear text: a shelf id in a description or a comment uploaded on the way out, an issue's images put on the shelf on the way in.

Out, a Markdown link whose address is a shelf id — `![alt](file#7)` for a picture,
`[name](file#7)` for any other file — stands where the file goes. `attached` finds them and
refuses an id that names nothing before anything is sent; `uploaded` asks Linear for a signed
address per file (`fileUpload`), PUTs the bytes there and puts the asset's address in place of
the id. Linear documents no size limit: nothing over the shelf's own cap can be named, and a
file Linear refuses fails the command with Linear's reason.

In, `shelved` fetches the pictures an issue's description and comments show and rewrites each
link to the same notation, so what `read_linear_issue` prints can be handed to `view_file`,
`send_file` or the next issue. Only an address in Linear's own storage is fetched
(`LinearClient.is_asset`): any other picture link stays as it was written."""
import re
from pathlib import PurePosixPath
from typing import Callable
from urllib.parse import urlsplit

from assistant.FileShelf import FileShelf, KIND_IMAGE, KIND_VIDEO, ShelfFile
from common.logging import info, trace
from integrations.linear.LinearClient import LinearClient, LinearError, is_asset

IMAGES_PER_READ = 8
FILE_UPLOAD = """mutation FileUpload($contentType: String!, $filename: String!, $size: Int!) {
  fileUpload(contentType: $contentType, filename: $filename, size: $size) {
    success uploadFile { uploadUrl assetUrl headers { key value } }
  }
}"""
_FILE_LINK = re.compile(r"(!?)\[([^\]\n]*)\]\(\s*<?([A-Za-z]+#\d+)>?\s*\)")
_IMAGE_LINK = re.compile(r"!\[([^\]\n]*)\]\(\s*<?(https://[^\s)>]+)>?(?:\s+\"[^\"\n]*\")?\s*\)")
_FILE_NAME = re.compile(r"^[^/\\]+\.\w{2,5}$")


def _key(target: str) -> str:
    prefix, number = target.split("#")
    return f"{prefix.lower()}#{int(number)}"


def attached(text: str) -> dict[str, ShelfFile]:
    """The files the links of *text* name, by id; `LinearError` with the shelf's sentence for an id that names none."""
    shelf = FileShelf.shared()
    files: dict[str, ShelfFile] = {}
    for match in _FILE_LINK.finditer(text or ""):
        key = _key(match.group(3))
        if key in files or not shelf.refs(key):
            continue
        found, problem = shelf.resolve(key)
        if problem:
            info(f"Linear: a text names {key}, which the shelf does not have")
            raise LinearError(problem)
        files[key] = found[0]
    return files


def uploaded(text: str, files: dict[str, ShelfFile], client: LinearClient) -> str:
    """*text* with every file of `attached` uploaded and its Linear address in the id's place."""
    if not files:
        return text
    addresses = {file.ref: _upload(file, client) for file in {f.ref: f for f in files.values()}.values()}

    def swap(match: re.Match) -> str:
        file = files.get(_key(match.group(3)))
        if file is None:
            return match.group(0)
        # Linear shows a picture or a video in place; anything else is a link whatever was written.
        shown = "!" if match.group(1) and file.kind in (KIND_IMAGE, KIND_VIDEO) else ""
        return f"{shown}[{match.group(2).strip() or file.name}]({addresses[file.ref]})"
    return _FILE_LINK.sub(swap, text)


def _upload(file: ShelfFile, client: LinearClient) -> str:
    try:
        data = file.data()
        content_type = file.mime_type or "application/octet-stream"
        payload = client.run(FILE_UPLOAD, {"contentType": content_type, "filename": file.name,
                                           "size": len(data)}).get("fileUpload")
        target = payload.get("uploadFile") if isinstance(payload, dict) and payload.get("success") else None
        if not isinstance(target, dict) or not target.get("uploadUrl") or not target.get("assetUrl"):
            raise LinearError("Linear handed out no address to upload to")
        headers = {str(h["key"]): str(h.get("value", "")) for h in target.get("headers") or []
                   if isinstance(h, dict) and h.get("key")}
        client.upload(target["uploadUrl"], data, content_type, headers)
    except OSError as e:
        info(f"Linear: {file.ref} could not be read from the shelf ({type(e).__name__})")
        raise LinearError(f"{file.label()} could not be read")
    except LinearError as e:
        info(f"Linear: {file.ref} was not uploaded — {e}")
        raise LinearError(f"{file.label()} was not uploaded: {e}")
    info(f"Linear: uploaded {file.label()}")
    return target["assetUrl"]


def _name(alt: str, url: str) -> str:
    """A file name for a picture: what it is captioned with when that is one, else the address's
    last part when that is one — Linear's addresses are ids, so mostly neither."""
    for candidate in (alt.strip(), PurePosixPath(urlsplit(url).path).name):
        if _FILE_NAME.match(candidate):
            return candidate
    return ""


class _Reading:
    """One read of an issue: the pictures fetched so far, each address once, `IMAGES_PER_READ` at most."""

    def __init__(self, origin: str, fetch: Callable[[str], tuple[bytes, str]]):
        self._origin = origin
        self._fetch = fetch
        self._refs: dict[str, str] = {}

    def _ref(self, url: str, alt: str) -> str:
        """The shelf id of the picture at *url*, "" when it was not fetched or not kept."""
        if url in self._refs:
            return self._refs[url]
        if len(self._refs) >= IMAGES_PER_READ:
            trace(f"Linear: {self._origin} has more than {IMAGES_PER_READ} pictures — the rest stay links")
            return ""
        try:
            data, content_type = self._fetch(url)
        except LinearError as e:
            info(f"Linear: a picture of {self._origin} was not fetched — {e}")
            self._refs[url] = ""
            return ""
        file = FileShelf.shared().put(data, _name(alt, url), content_type, self._origin)
        if file is None:
            info(f"Linear: a picture of {self._origin} ({len(data)} bytes) was not kept on the shelf")
        self._refs[url] = file.ref if file else ""
        return self._refs[url]

    def rewritten(self, text, limit: int) -> str:
        """*text* with each picture in Linear's storage as `![alt](file#N)` — those of the first
        *limit* characters, the part that is shown."""
        text = str(text or "").strip()
        saved = 0

        def swap(match: re.Match) -> str:
            nonlocal saved
            alt, url = match.group(1), match.group(2)
            if match.start() - saved >= limit:
                return match.group(0)
            if not is_asset(url):
                trace(f"Linear: a picture of {self._origin} is not in Linear's storage — left as a link")
                return match.group(0)
            ref = self._ref(url, alt)
            if not ref:
                return match.group(0)
            link = f"![{alt}]({ref})"
            saved += len(match.group(0)) - len(link)
            return link
        return _IMAGE_LINK.sub(swap, text)


def shelved(issue: dict, fetch: Callable[[str], tuple[bytes, str]], description_limit: int, comment_limit: int) -> dict:
    """*issue* with the pictures of its description and of its comments, oldest comment first,
    on the shelf and named by id. *fetch* reads one address of Linear's storage or raises `LinearError`."""
    reading = _Reading(f"the Linear issue {issue.get('identifier', '?')}", fetch)
    result = {**issue, "description": reading.rewritten(issue.get("description"), description_limit)}
    comments = issue.get("comments")
    if isinstance(comments, dict) and isinstance(comments.get("nodes"), list):
        nodes = [node for node in comments["nodes"] if isinstance(node, dict)]
        bodies = {id(node): reading.rewritten(node.get("body"), comment_limit)
                  for node in sorted(nodes, key=lambda c: str(c.get("createdAt") or ""))}
        result["comments"] = {**comments, "nodes": [{**node, "body": bodies[id(node)]} for node in nodes]}
    return result
