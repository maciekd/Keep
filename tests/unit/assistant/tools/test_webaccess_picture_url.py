"""open_url of a URL that answers with a picture hands the picture over — shelved, and as a
block the model sees — instead of reading it as a page that turned out empty."""
import base64
import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from assistant.tools.WebAccess import WebAccess

PICTURE_URL = "https://img.example/media/Kq3xPicture?format=jpg&name=large"


def _wa():
    return WebAccess.__new__(WebAccess)


def _jpeg(size=(40, 30)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(out, format="JPEG")
    return out.getvalue()


def _response(body: bytes, content_type: str, status: int = 200):
    response = MagicMock(status_code=status, headers={"Content-Type": content_type})
    response.iter_content.return_value = [body[:10], body[10:]]
    return response


def _answering(response):
    return patch("assistant.tools.WebAccess.cffi_requests.get", return_value=response)


class TestIsImageUrl:
    @pytest.mark.parametrize("url", [
        "https://img.example/media/a.jpg?name=orig",
        "https://img.example/a/b/PHOTO.PNG",
        PICTURE_URL,
    ])
    def test_an_extension_or_a_format_parameter_names_a_picture(self, url):
        assert WebAccess._is_image_url(url)

    @pytest.mark.parametrize("url", [
        "https://example.com/article",
        "https://example.com/export?format=csv",
        "https://example.com/jpg/gallery",
    ])
    def test_a_page_is_not_named_like_a_picture(self, url):
        assert not WebAccess._is_image_url(url)


class TestFetchImage:
    def test_a_picture_is_shelved_and_shown(self, shelf):
        body = _jpeg()
        with _answering(_response(body, "image/jpeg")):
            text, image = _wa()._fetch_image(PICTURE_URL)
        kept = shelf.files()[0]
        assert kept.data() == body and kept.kind == "image"
        assert kept.ref in text["text"]
        shown = Image.open(io.BytesIO(base64.b64decode(image["source"]["data"])))
        assert shown.size == (40, 30)

    def test_a_name_without_extension_gets_the_type_s(self, shelf):
        with _answering(_response(_jpeg(), "image/jpeg; charset=binary")):
            _wa()._fetch_image(PICTURE_URL)
        assert shelf.files()[0].name == "Kq3xPicture.jpg"

    @pytest.mark.parametrize("content_type, status", [
        ("text/html; charset=utf-8", 200), ("image/svg+xml", 200), ("image/jpeg", 403)])
    def test_anything_else_is_left_to_the_page_reader(self, shelf, content_type, status):
        with _answering(_response(b"<html>a page, not a picture</html>", content_type, status)):
            assert _wa()._fetch_image(PICTURE_URL) is None
        assert shelf.files() == []

    def test_a_failed_request_is_left_to_the_page_reader(self, shelf):
        with patch("assistant.tools.WebAccess.cffi_requests.get", side_effect=OSError("no route")):
            assert _wa()._fetch_image(PICTURE_URL) is None

    def test_a_picture_over_the_shelf_s_limit_is_an_error_and_not_kept(self, shelf):
        with _answering(_response(_jpeg(), "image/jpeg")), patch("assistant.tools.WebAccess.FILE_MAX_BYTES", 20):
            result = _wa()._fetch_image(PICTURE_URL)
        assert isinstance(result, str) and result.startswith("ERROR")
        assert shelf.files() == []

    def test_bytes_that_do_not_decode_are_kept_and_named_without_a_picture(self, shelf):
        with _answering(_response(b"not a picture at all, whatever the header says", "image/jpeg")), \
                patch("assistant.tools.ImageAnalyzer.convert_to_jpeg", return_value=None):
            result = _wa()._fetch_image(PICTURE_URL)
        assert isinstance(result, str) and shelf.files()[0].ref in result


class TestOpenUrlOfAPicture:
    def test_a_url_named_like_a_picture_never_reaches_the_browser(self, shelf):
        wa = _wa()
        with _answering(_response(_jpeg(), "image/jpeg")), patch.object(wa, "_fetch_via_chrome") as chrome:
            result = wa.fetch_webpage(PICTURE_URL)
        chrome.assert_not_called()
        assert [block["type"] for block in result] == ["text", "image"]

    def test_a_picture_behind_a_url_that_does_not_say_so_is_found_after_the_empty_page(self, shelf):
        wa = _wa()
        wrapper = '<html><head><title>chart (40×30)</title></head><body><img src="https://img.example/chart"></body></html>'
        with _answering(_response(_jpeg(), "image/png")), patch.object(wa, "_fetch_via_chrome", return_value=wrapper), \
                patch.object(wa, "_fetch_via_cloudscraper") as cloudscraper:
            result = wa.fetch_webpage("https://img.example/chart")
        cloudscraper.assert_not_called()
        assert result[1]["type"] == "image"

    def test_a_page_named_like_a_picture_is_read_as_a_page(self, shelf):
        wa = _wa()
        page = "<html><body><p>" + "The file's own page, with words about the picture. " * 3 + "</p></body></html>"
        with _answering(_response(b"<html></html>", "text/html")), patch.object(wa, "_fetch_via_chrome", return_value=page), \
                patch.object(wa, "_async_tab_labels", new=MagicMock()), patch.object(wa, "_async_extract_iframe_texts", new=MagicMock()):
            wa._loop_thread = MagicMock(**{"submit.return_value": None})
            wa._tab = None
            result = wa.fetch_webpage("https://example.com/wiki/File:Harbour.jpg")
        assert "words about the picture" in result
