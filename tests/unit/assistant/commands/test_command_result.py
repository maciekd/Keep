"""A command's result taken apart for the screens that keep it (`commands/CommandResult`) — the
shapes the app chat's tests, which run through it, do not hand it."""
import base64
import io

import pytest
from PIL import Image

from assistant.commands import CommandResult

pytestmark = pytest.mark.unit


def picture(image_format: str, size=(6, 4)) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", size, "red").save(data, image_format)
    return data.getvalue()


def test_an_image_block_is_read_in_either_shape_and_what_is_no_block_is_passed_over():
    first, second = picture("PNG"), picture("JPEG")
    encoded = [base64.b64encode(data).decode() for data in (first, second)]
    result = [{"type": "text", "text": " The driveway: "},
              "a stray string",
              {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded[0]}},
              {"type": "image", "data": encoded[1]},
              {"type": "image", "source": {"data": ""}},
              {"type": "text", "text": "  "},
              {"type": "text", "text": "Nobody there."}]
    text, pictures = CommandResult.parts(result)
    assert text == "The driveway:\n\nNobody there."
    assert pictures == [first, second]


@pytest.mark.parametrize("result", [None, 7, {"type": "text", "text": "not a list"}])
def test_what_is_neither_a_text_nor_blocks_is_nothing_to_keep(result):
    assert CommandResult.parts(result) == ("", [])


def test_a_picture_in_a_format_the_screens_have_no_name_for_keeps_its_size():
    extension, width, height = CommandResult.picture_facts(picture("BMP", (9, 5)))
    assert (width, height) == (9, 5)
    assert extension in {"jpg", "png", "gif", "webp"}

