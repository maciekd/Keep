"""What a read email carries of its attachments: PDF text, a description of a real image or
video, nothing for signatures and pixels — and each file it names is on the file shelf under
the id its line carries."""
import re
from datetime import datetime, timezone
from unittest.mock import patch, Mock

import pytest

from assistant.integration.mail.ImapMailAccount import ImapMailAccount
from assistant.integration.mail.MailAccount import (_is_junk_media, _analyze_media, _attachment_kind, KIND_PDF,
                                                    INLINE_MIN_BYTES)
from assistant.tools import PdfExtractor


def _make_minimal_pdf(text: str) -> bytes:
    """Create a minimal valid PDF with extractable text (no external libs needed)."""
    content_stream = f"BT /F1 12 Tf 100 700 Td ({text}) Tj ET"
    stream_bytes = content_stream.encode("latin-1")
    lines = [
        b"%PDF-1.4",
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj",
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj",
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
        b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj",
        b"4 0 obj<</Length " + str(len(stream_bytes)).encode() + b">>stream\n"
        + stream_bytes + b"\nendstream\nendobj",
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj",
    ]
    body = b"\n".join(lines)
    xref_offset = len(body) + 1
    xref = b"\nxref\n0 6\n"
    xref += b"0000000000 65535 f \n"
    offset = len(b"%PDF-1.4\n")
    for line in lines[1:]:
        xref += f"{offset:010d} 00000 n \n".encode()
        offset += len(line) + 1
    trailer = b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n" + str(xref_offset).encode() + b"\n%%EOF"
    return body + xref + trailer


def _make_attachment(filename="file.pdf", content_type="application/pdf",
                     payload=b"data", size=50000, content_disposition="attachment",
                     content_id=""):
    att = Mock()
    att.filename = filename
    att.content_type = content_type
    att.payload = payload
    att.size = size
    att.content_disposition = content_disposition
    att.content_id = content_id
    return att


def _make_message(uid="123", from_="sender@example.com", to=("m@mlab.test",),
                  subject="Test", date=None, text="Body", html="",
                  attachments=None):
    msg = Mock()
    msg.uid = uid
    msg.from_ = from_
    msg.to = to
    msg.subject = subject
    msg.date = date or datetime(2024, 3, 15, 10, 30, tzinfo=timezone.utc)
    msg.text = text
    msg.html = html
    msg.attachments = attachments or []
    return msg


@pytest.fixture
def account():
    return ImapMailAccount("Gmail", "GM", lambda: ("m@mlab.test", "pw"), preset="gmail")


@pytest.mark.unit
class TestIsJunkImage:

    def test_small_image_is_junk(self):
        att = _make_attachment(content_type="image/png", size=5000)
        assert _is_junk_media(att) is True

    def test_inline_with_content_id_is_junk(self):
        att = _make_attachment(
            content_type="image/jpeg", size=20000,
            content_disposition="inline", content_id="<img001>"
        )
        assert _is_junk_media(att) is True

    def test_unsupported_image_type_is_junk(self):
        att = _make_attachment(content_type="image/svg+xml", size=20000)
        assert _is_junk_media(att) is True

    def test_large_attached_jpeg_is_not_junk(self):
        att = _make_attachment(
            content_type="image/jpeg", size=500000,
            content_disposition="attachment", content_id=""
        )
        assert _is_junk_media(att) is False

    def test_inline_without_content_id_is_not_junk(self):
        att = _make_attachment(
            content_type="image/png", size=50000,
            content_disposition="inline", content_id=""
        )
        assert _is_junk_media(att) is False

    def test_video_attachment_is_not_junk(self):
        att = _make_attachment(content_type="video/quicktime", size=500000)
        assert _is_junk_media(att) is False

    @pytest.mark.parametrize("size,junk", [(INLINE_MIN_BYTES - 1, True), (INLINE_MIN_BYTES, False)])
    def test_an_inline_image_is_junk_below_the_size_of_a_pasted_screenshot(self, size, junk):
        att = _make_attachment(content_type="image/png", size=size, content_disposition="inline", content_id="<img001>")
        assert _is_junk_media(att) is junk

    def test_an_inline_video_is_junk_whatever_its_size(self):
        att = _make_attachment(content_type="video/mp4", size=INLINE_MIN_BYTES * 10,
                               content_disposition="inline", content_id="<clip>")
        assert _is_junk_media(att) is True


@pytest.mark.unit
class TestAnalyzeMedia:

    @patch("assistant.integration.mail.MailAccount.media_analyzer")
    def test_video_attachment_uses_video_label(self, mock_accessor):
        mock_ma = mock_accessor.return_value
        mock_ma.describe_bytes.return_value = "Video description: [A dog] A dog runs."

        result = _analyze_media(b"mp4", "video/mp4", "clip.mp4")
        assert result == "Video description: [A dog] A dog runs."
        kwargs = mock_ma.describe_bytes.call_args[1]
        assert kwargs["mime_type"] == "video/mp4"
        assert kwargs["context"] == "Video attached to an email, filename: clip.mp4"
        assert kwargs["fallback"] == "[Video]"


@pytest.mark.unit
class TestFormatEmailBodyWithAttachments:

    @patch("assistant.integration.mail.MailAccount.PdfExtractor")
    def test_pdf_attachment_included(self, mock_pdf, account):
        mock_pdf.extract_text.return_value = "--- Page 1 ---\nHello from PDF"
        att = _make_attachment(filename="report.pdf", content_type="application/pdf",
                               payload=b"pdf_bytes", size=100000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "report.pdf" in result
        assert "Hello from PDF" in result
        mock_pdf.extract_text.assert_called_once_with(b"pdf_bytes")

    @patch("assistant.integration.mail.MailAccount._is_junk_media")
    def test_junk_image_skipped(self, mock_junk, account):
        mock_junk.return_value = True
        att = _make_attachment(filename="logo.png", content_type="image/png", size=3000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "logo.png" not in result

    @patch("assistant.integration.mail.MailAccount._analyze_media")
    def test_video_attachment_analyzed(self, mock_analyze, account):
        mock_analyze.return_value = "Video description: [A dog] A dog runs on a beach."
        att = _make_attachment(filename="clip.mp4", content_type="video/mp4",
                               payload=b"mp4_bytes", size=300000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "clip.mp4" in result
        assert "A dog runs on a beach." in result
        mock_analyze.assert_called_once_with(b"mp4_bytes", "video/mp4", "clip.mp4")

    def test_unsupported_attachment_is_named_as_not_read(self, account):
        att = _make_attachment(filename="data.zip", content_type="application/zip", size=500000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "data.zip" in result and "not read: type application/zip" in result

    def test_octet_stream_pdf_is_extracted_by_extension(self, account):
        """A booking system's invoice arrives as application/octet-stream; the .pdf name decides."""
        pdf_bytes = _make_minimal_pdf("Invoice INV_A_000123 total 4 990 SEK")
        att = _make_attachment(filename="INV_A_000123.pdf", content_type="application/octet-stream",
                               payload=pdf_bytes, size=len(pdf_bytes))
        msg = _make_message(subject="Booking confirmation ABC123", attachments=[att])
        result = account._format_email_body(msg)
        assert "INV_A_000123.pdf (PDF" in result
        assert "Invoice INV_A_000123 total 4 990 SEK" in result
        assert "not read" not in result

    @patch("assistant.integration.mail.MailAccount._analyze_media")
    def test_octet_stream_image_is_analyzed_by_extension(self, mock_analyze, account):
        mock_analyze.return_value = "A ski slope at dawn."
        att = _make_attachment(filename="slope.jpg", content_type="application/octet-stream",
                               payload=b"jpg_bytes", size=300000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "slope.jpg" in result
        assert "A ski slope at dawn." in result
        mock_analyze.assert_called_once_with(b"jpg_bytes", "application/octet-stream", "slope.jpg")

    def test_octet_stream_without_telling_extension_is_named_as_not_read(self, account):
        att = _make_attachment(filename="payload.bin", content_type="application/octet-stream", size=500000)
        msg = _make_message(attachments=[att])
        result = account._format_email_body(msg)
        assert "payload.bin" in result and "not read: type application/octet-stream" in result


def _shelved(result: str, shelf) -> list:
    """The files a read mail's text names, as the shelf answers for the ids in it."""
    return [shelf.get(ref) for ref in re.findall(r"file#\d+", result)]


@pytest.mark.unit
class TestAttachmentsOnTheShelf:

    def test_every_kind_of_attachment_is_named_by_an_id_that_holds_its_bytes(self, account, shelf):
        pdf = _make_minimal_pdf("Invoice 4 990 SEK")
        attachments = [
            _make_attachment(filename="invoice.pdf", content_type="application/pdf", payload=pdf, size=len(pdf)),
            _make_attachment(filename="slope.jpg", content_type="image/jpeg", payload=b"jpeg" * 5000, size=20000),
            _make_attachment(filename="budget.xlsx", content_type="application/vnd.ms-excel", payload=b"sheet", size=5),
        ]
        with patch("assistant.integration.mail.MailAccount._analyze_media", return_value="A ski slope at dawn."):
            result = account._format_email_body(_make_message(from_="alice@example.com", attachments=attachments), "GM-AB")
        files = _shelved(result, shelf)
        assert [f.name for f in files] == ["invoice.pdf", "slope.jpg", "budget.xlsx"]
        assert [f.data() for f in files] == [pdf, b"jpeg" * 5000, b"sheet"]
        # The origin is what the approval card shows of a file about to leave again.
        assert all("GM-AB" in f.origin and "alice@example.com" in f.origin for f in files)
        assert "Invoice 4 990 SEK" in result and "A ski slope at dawn." in result and "not read" in result

    def test_the_same_mail_read_twice_names_the_same_ids(self, account, shelf):
        att = _make_attachment(filename="budget.xlsx", content_type="application/vnd.ms-excel", payload=b"sheet", size=5)
        first = account._format_email_body(_make_message(attachments=[att]), "GM-AB")
        again = account._format_email_body(_make_message(attachments=[att]), "GM-AB")
        assert re.findall(r"file#\d+", first) == re.findall(r"file#\d+", again) != []

    @patch("assistant.integration.mail.MailAccount._analyze_media")
    def test_a_large_inline_image_is_listed_with_its_id_and_never_described(self, mock_analyze, account, shelf):
        pasted = b"\x89PNG" + b"p" * INLINE_MIN_BYTES
        att = _make_attachment(filename="image001.png", content_type="image/png", payload=pasted, size=len(pasted),
                               content_disposition="inline", content_id="<image001>")
        result = account._format_email_body(_make_message(attachments=[att]), "GM-AB")
        mock_analyze.assert_not_called()
        (file,) = _shelved(result, shelf)
        assert file.data() == pasted
        assert "not described" in result

    @patch("assistant.integration.mail.MailAccount._analyze_media")
    def test_a_small_inline_image_is_neither_listed_nor_shelved(self, mock_analyze, account, shelf):
        banner = b"\x89PNG" + b"b" * (INLINE_MIN_BYTES - 100)
        att = _make_attachment(filename="banner.png", content_type="image/png", payload=banner, size=len(banner),
                               content_disposition="inline", content_id="<banner>")
        result = account._format_email_body(_make_message(attachments=[att]), "GM-AB")
        mock_analyze.assert_not_called()
        assert "banner.png" not in result and shelf.files() == []

    def test_a_shelf_that_takes_nothing_costs_the_mail_none_of_its_text(self, account, shelf):
        pdf = _make_minimal_pdf("Invoice 4 990 SEK")
        pasted = b"\x89PNG" + b"p" * INLINE_MIN_BYTES
        attachments = [
            _make_attachment(filename="invoice.pdf", content_type="application/pdf", payload=pdf, size=len(pdf)),
            _make_attachment(filename="slope.jpg", content_type="image/jpeg", payload=b"jpeg", size=20000),
            _make_attachment(filename="budget.xlsx", content_type="application/vnd.ms-excel", payload=b"sheet", size=5),
            _make_attachment(filename="image001.png", content_type="image/png", payload=pasted, size=len(pasted),
                             content_disposition="inline", content_id="<image001>"),
        ]
        with patch.object(shelf, "put", return_value=None), \
                patch("assistant.integration.mail.MailAccount._analyze_media", return_value="A ski slope at dawn."):
            result = account._format_email_body(_make_message(attachments=attachments), "GM-AB")
        assert "file#" not in result
        assert "Invoice 4 990 SEK" in result and "A ski slope at dawn." in result
        assert all(name in result for name in ("invoice.pdf", "slope.jpg", "budget.xlsx", "image001.png"))

    def test_read_hands_the_listed_id_to_the_origin(self, account, shelf):
        att = _make_attachment(filename="budget.xlsx", content_type="application/vnd.ms-excel", payload=b"sheet", size=5)
        message = _make_message(from_="alice@example.com", attachments=[att])
        with patch.object(account, "_fetch", return_value=message):
            result = account.read("AB")
        (file,) = _shelved(result, shelf)
        assert file.origin == "the mail GM-AB from alice@example.com"


@pytest.mark.unit
class TestAttachmentKind:

    def test_pdf_mime_wins_over_a_misleading_name(self):
        assert _attachment_kind(_make_attachment(filename="scan.dat", content_type="application/pdf")) == KIND_PDF

    @pytest.mark.parametrize("content_type", ["application/octet-stream", "", None, "binary/octet-stream"])
    def test_generic_type_falls_back_on_pdf_extension(self, content_type):
        assert _attachment_kind(_make_attachment(filename="Invoice.PDF", content_type=content_type)) == KIND_PDF

    def test_generic_type_falls_back_on_image_extension(self):
        assert _attachment_kind(_make_attachment(filename="photo.heic", content_type="application/octet-stream")) == "image"

    def test_generic_type_falls_back_on_video_extension(self):
        assert _attachment_kind(_make_attachment(filename="clip.mov", content_type="")) == "video"

    def test_specific_foreign_type_is_not_second_guessed_by_extension(self):
        """A .pdf name under a real non-PDF type (a zip, a calendar) is the type, not the name."""
        assert _attachment_kind(_make_attachment(filename="archive.pdf", content_type="application/zip")) is None

    def test_unnamed_generic_attachment_is_unknown(self):
        assert _attachment_kind(_make_attachment(filename=None, content_type="application/octet-stream")) is None


@pytest.mark.unit
class TestPdfExtractor:

    def test_extract_from_valid_pdf(self):
        pdf_bytes = _make_minimal_pdf("Hello from test PDF")
        result = PdfExtractor.extract_text(pdf_bytes)
        assert "Hello from test PDF" in result
        assert "Page 1" in result

    def test_empty_pdf_returns_error(self):
        result = PdfExtractor.extract_text(b"not a pdf")
        assert result.startswith("ERROR:")

    def test_oversized_pdf_rejected(self):
        huge = b"x" * (PdfExtractor.MAX_PDF_SIZE + 1)
        result = PdfExtractor.extract_text(huge)
        assert "too large" in result.lower()
