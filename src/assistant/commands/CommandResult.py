"""What a command handed back for the model, taken apart for a screen that shows it.

A result is a text, or a block list of texts and images (`Commands.background_command`). The
app's chat keeps one behind its command row and an autonomous check's record behind its own:
both keep the text as a file and the pictures as files, never the result in the row."""
import base64
import io

from common.logging import info, trace
from common.vault.Redactor import redact_for_storage

# The most of a result's text a screen is shown.
RESULT_CHARS = 100_000
RESULT_CUT = "\n\n[… cut here: the whole result is {chars:,} characters]"


def parts(result) -> tuple[str, list[bytes]]:
    """The text and the pictures of a result: a text as it is, a block list's texts with a
    blank line between them and its images as their bytes."""
    if isinstance(result, str):
        return result.strip(), []
    if not isinstance(result, list):
        if result is not None:
            trace(f"Command result: neither text nor blocks ({type(result).__name__}), not kept")
        return "", []
    texts, pictures = [], []
    for block in result:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image":
            data = base64.b64decode(block.get("source", block).get("data", ""))
            if data:
                pictures.append(data)
            else:
                trace("Command result: an image without bytes, left out")
        elif block.get("text", "").strip():
            texts.append(block["text"].strip())
    return "\n\n".join(texts), pictures


def stored_text(text: str) -> bytes:
    """A result's text as its file holds it: every vault value as its placeholder, and cut
    where it is longer than a screen is shown."""
    text = redact_for_storage(text)
    if len(text) > RESULT_CHARS:
        info(f"Command result: {len(text)} chars are kept as their first {RESULT_CHARS}")
        text = text[:RESULT_CHARS] + RESULT_CUT.format(chars=len(text))
    return text.encode("utf-8")


def picture_facts(data: bytes) -> tuple[str, int, int]:
    """The file extension and the size of a picture, so a screen can lay it out before the
    bytes arrive; a JPEG of unknown size when it cannot be read."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as picture:
            extension = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp"}.get(picture.format or "")
            if extension:
                return extension, picture.width, picture.height
            trace(f"Command result: a picture in the format {picture.format}, served as it is")
            return "jpg", picture.width, picture.height
    except Exception as e:
        info(f"Command result: could not read a picture's size ({e}), kept without one")
        return "jpg", 0, 0
