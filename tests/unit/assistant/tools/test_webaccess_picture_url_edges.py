"""open_url of a picture's URL where something goes wrong on the way: the download breaks, the
bytes will not convert, the URL only looks like a picture's and the site blocks the browser."""
from unittest.mock import patch

import pytest

from .test_webaccess_picture_url import PICTURE_URL, _answering, _jpeg, _response, _wa

pytestmark = pytest.mark.unit

PAGE = "<html><body><p>" + "The harbour at dusk, described at some length. " * 3 + "</p></body></html>"


class TestADownloadThatBreaks:
    def test_a_connection_lost_mid_picture_leaves_the_url_to_the_page_reader_and_keeps_nothing(self, shelf):
        response = _response(_jpeg(), "image/jpeg")
        response.iter_content.side_effect = ConnectionError("reset by peer")
        with _answering(response):
            assert _wa()._fetch_image(PICTURE_URL) is None
        assert shelf.files() == []

    @pytest.mark.parametrize("content_type, body", [("image/jpeg", _jpeg()), ("text/html", b"<html></html>")])
    def test_the_connection_is_given_back_whatever_the_url_answered(self, shelf, content_type, body):
        response = _response(body, content_type)
        with _answering(response):
            _wa()._fetch_image(PICTURE_URL)
        response.close.assert_called_once()

    def test_a_converter_that_gives_up_on_the_bytes_still_leaves_the_file_to_send_on(self, shelf):
        with _answering(_response(_jpeg(), "image/jpeg")), \
                patch("assistant.tools.ImageAnalyzer.resize_to_jpeg", side_effect=ValueError("truncated")):
            result = _wa()._fetch_image(PICTURE_URL)
        (kept,) = shelf.files()
        assert isinstance(result, str) and kept.ref in result, "no block the model cannot see, and the file by its id"


class TestTheNameOfTheFile:
    def test_a_name_written_for_a_url_is_kept_as_a_person_reads_it(self, shelf):
        with _answering(_response(_jpeg(), "image/jpeg")):
            _wa()._fetch_image("https://img.example/media/sommar%20i%20sk%C3%A4rg%C3%A5rden.jpg")
        assert shelf.files()[0].name == "sommar i skärgården.jpg"

    def test_a_name_with_an_extension_keeps_it_whatever_the_type_says(self, shelf):
        with _answering(_response(_jpeg(), "image/webp")):
            _wa()._fetch_image("https://img.example/media/harbour.jpg")
        assert shelf.files()[0].name == "harbour.jpg"

    def test_a_url_that_ends_in_a_slash_still_names_its_picture(self, shelf):
        with _answering(_response(_jpeg(), "image/png")):
            _wa()._fetch_image("https://img.example/latest/")
        name = shelf.files()[0].name
        assert name.endswith(".png") and len(name) > len(".png")


class TestAUrlThatOnlyLooksLikeAPictures:
    def test_it_is_asked_for_a_picture_once_and_then_read_through_every_tier_a_page_is(self, shelf):
        """A site that answers the picture's request with its block page and blocks the browser
        too: the tiers behind the browser still get their turn, and the picture is not asked
        for a second time on the way to them."""
        wa = _wa()
        with _answering(_response(b"<html>blocked</html>", "text/html", 403)) as asked, \
                patch.object(wa, "_fetch_via_chrome", return_value=None), \
                patch.object(wa, "_fetch_via_cloudscraper", return_value=PAGE) as cloudscraper, \
                patch.object(wa, "_is_blocked_response", return_value=False):
            result = wa.fetch_webpage("https://example.com/wiki/File:Harbour.jpg")
        assert asked.call_count == 1
        cloudscraper.assert_called_once()
        assert "harbour at dusk" in result

    def test_a_page_the_browser_could_not_read_is_asked_for_a_picture_before_the_slower_tiers(self, shelf):
        wa = _wa()
        with _answering(_response(b"<html></html>", "text/html")) as asked, \
                patch.object(wa, "_fetch_via_chrome", return_value=None), \
                patch.object(wa, "_fetch_via_cloudscraper", return_value=PAGE), \
                patch.object(wa, "_is_blocked_response", return_value=False):
            result = wa.fetch_webpage("https://example.com/harbour")
        assert asked.call_count == 1 and "harbour at dusk" in result
        assert shelf.files() == []

    def test_a_picture_too_large_to_keep_is_said_so_and_not_read_as_a_page(self, shelf):
        wa = _wa()
        with _answering(_response(_jpeg(), "image/jpeg")), patch("assistant.tools.WebAccess.FILE_MAX_BYTES", 20), \
                patch.object(wa, "_fetch_via_chrome") as chrome:
            result = wa.fetch_webpage(PICTURE_URL)
        chrome.assert_not_called()
        assert isinstance(result, str) and shelf.files() == []
