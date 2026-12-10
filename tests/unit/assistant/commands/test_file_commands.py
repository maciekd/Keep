"""view_file and send_file: a file on the shelf shown to the model, or sent to the chat that asked."""
import base64
import io
import re
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from assistant.ChannelProfile import profile_for
from assistant.commands import Toolkits
from assistant.commands.Commands import Commands
from assistant.FileShelf import ShelfFile
from common.Paths import RES_DIR

PDF = b"%PDF-1.7 invoice 4711"
RESIZE = "assistant.tools.ImageAnalyzer.resize_to_jpeg"
ZIP = b"PK\x03\x04 the archive"


def picture(width: int = 40, height: int = 30, colour=(120, 200, 80)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def commands():
    processor = Mock()
    processor.command_reply = None
    processor.command_reply_contains_error = False
    return Commands(processor)


@pytest.fixture
def chat():
    """The notifier a command sends through, taking everything it is handed."""
    chat = Mock()
    with patch("assistant.Notifier._notifier", chat):
        yield chat


@pytest.mark.unit
class TestViewFile:
    def test_a_picture_reaches_the_model_as_an_image_under_its_label(self, commands, shelf):
        put = shelf.put(picture(3000, 1500), "garden.png", "image/png", "a chat")
        text, image = commands._view_files(put.ref)
        assert text == {"type": "text", "text": put.label()}
        assert image["source"]["media_type"] == "image/jpeg"
        with Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))) as seen:
            assert max(seen.size) < 3000, "the model gets the vision size, not the file as it was put"
            assert seen.size[0] == 2 * seen.size[1]

    def test_a_pdf_is_its_text(self, commands, shelf):
        put = shelf.put(PDF, "invoice.pdf", "application/pdf")
        with patch("assistant.tools.PdfExtractor.extract_text", return_value="Invoice 4711, 1 250 kr") as extract:
            result = commands._view_files(put.ref)
        extract.assert_called_once_with(PDF)
        assert put.label() in result and "Invoice 4711, 1 250 kr" in result

    def test_a_text_file_is_its_text_cut_at_the_limit(self, commands, shelf, monkeypatch):
        monkeypatch.setattr(Commands, "VIEWED_TEXT_MAX_CHARS", 20)
        put = shelf.put("Mjölk, bröd och ägg. Glöm inte kaffe!".encode(), "list.txt")
        result = commands._view_files(put.ref)
        assert "Mjölk, bröd och ägg." in result and "kaffe" not in result
        assert "20" in result, "a text that was cut says so"

    def test_a_video_is_described_by_the_analyzer(self, commands, shelf):
        put = shelf.put(b"\x00\x00\x00\x18ftypmp42 the clip", "door.mp4", "video/mp4")
        analyzer = Mock()
        analyzer.describe_bytes.return_value = "A courier leaves a parcel at the door."
        with patch("assistant.tools.MediaAnalyzer.media_analyzer", return_value=analyzer):
            result = commands._view_files(put.ref)
        assert analyzer.describe_bytes.call_args.args[0] == put.data()
        assert analyzer.describe_bytes.call_args.kwargs["mime_type"] == "video/mp4"
        assert put.label() in result and "A courier leaves a parcel" in result

    def test_a_type_without_a_reader_says_so_and_that_it_can_still_be_sent(self, commands, shelf):
        put = shelf.put(ZIP, "photos.zip", "application/zip")
        result = commands._view_files(put.ref)
        assert put.label() in result and "sent" in result
        assert "archive" not in result, "the bytes of an unreadable file are not dumped on the model"

    def test_a_picture_that_does_not_decode_is_text_not_a_broken_image(self, commands, shelf):
        put = shelf.put(b"\x89PNG not really", "broken.png", "image/png")
        with patch(RESIZE, return_value=None):
            result = commands._view_files(put.ref)
        assert isinstance(result, str) and put.ref in result

    def test_a_truncated_picture_is_answered_and_does_not_fail_the_command(self, commands, shelf):
        put = shelf.put(b"\x89PNG cut short", "cut.png", "image/png")
        with patch(RESIZE, side_effect=OSError("image file is truncated")):
            result = commands._view_files(put.ref)
        assert isinstance(result, str) and put.ref in result

    def test_several_files_come_back_together_in_the_order_asked(self, commands, shelf):
        note = shelf.put(b"Call Charlotte back", "note.txt")
        photo = shelf.put(picture(), "garden.png")
        blocks = commands._view_files(f"{photo.ref} {note.ref}")
        assert [b["type"] for b in blocks] == ["text", "image", "text"]
        assert blocks[0]["text"] == photo.label() and "Call Charlotte back" in blocks[2]["text"]

    def test_an_id_that_names_nothing_fails_the_command_with_the_reason(self, commands, shelf):
        result = commands._view_files("file#41")
        assert result.startswith("view_file failed") and "file#41" in result

    def test_ids_given_as_separate_arguments_are_one_list(self, commands, shelf):
        with patch.object(commands, "background_command") as background:
            commands.run("view_file", ["file#1", " file#2"])
        function, params = background.call_args.args
        assert function == commands._view_files and params == ("file#1 file#2",)

    def test_the_prompt_names_every_stop_and_wait_command_it_documents_itself(self):
        """`view_file` waits for its result like a load: the sentence of res/prompt.md that
        names those commands and the code's list must be the same set."""
        prompt = (RES_DIR / "prompt.md").read_text()
        sentence = re.search(r"^Commands that fetch data — (.*?) and the ones each toolkit lists", prompt, re.M).group(1)
        assert set(re.findall(r"`([a-z_]+)`", sentence)) == set(Toolkits.LOADS)
        assert Commands.is_stop_and_wait("view_file") and not Commands.is_stop_and_wait("send_file")


@pytest.mark.unit
class TestSendFile:
    def test_a_spoken_request_is_refused_before_anything_is_sent(self, commands, shelf, chat):
        put = shelf.put(picture(), "garden.png")
        commands._current_profile = profile_for("VoiceToVoice")
        result = commands._run_send_file(put.ref, "look at this")
        assert "voice" in result
        assert chat.mock_calls == []

    def test_a_picture_goes_out_as_a_jpeg_at_the_sending_size_with_its_caption(self, commands, shelf, chat):
        put = shelf.put(picture(4000, 2000), "garden.png", "image/png")
        assert commands._run_send_file(put.ref, "  here you go  ") == ""
        data, name, mime_type = chat.send_file.call_args.args
        assert chat.send_file.call_args.kwargs == {"caption": "here you go"}
        assert (name, mime_type) == ("garden.jpg", "image/jpeg")
        with Image.open(io.BytesIO(data)) as sent:
            assert sent.format == "JPEG" and max(sent.size) == Commands.SENT_PICTURE_MAX_DIMENSION

    def test_the_file_answers_the_chat_the_request_came_from(self, commands, shelf, chat):
        """The route is captured at dispatch and travels with the background command, so the
        file lands in the requester's chat and not on the route of a push."""
        put = shelf.put(PDF, "invoice.pdf", "application/pdf")
        commands._current_context = Mock(source="TextChat", conversation=222)
        with patch.object(commands, "background_command") as background:
            commands.run("send_file", [put.ref, "the invoice"])
        function, params = background.call_args.args
        commands._current_context = Mock(source="Console", conversation="tui")   # another request by now
        assert function(*params) == ""
        chat.send_file.assert_called_once_with(PDF, "invoice.pdf", "application/pdf", caption="the invoice",
                                               source="TextChat", conversation=222)

    def test_a_file_that_is_no_picture_goes_out_as_it_was_put(self, commands, shelf, chat):
        put = shelf.put(ZIP, "photos.zip", "application/zip")
        assert commands._run_send_file(put.ref) == ""
        chat.send_file.assert_called_once_with(ZIP, "photos.zip", "application/zip", caption="")

    def test_several_pictures_go_as_one_album_under_one_caption(self, commands, shelf, chat):
        first = shelf.put(picture(colour=(200, 0, 0)), "one.png")
        second = shelf.put(picture(colour=(0, 0, 200)), "two.png")
        assert commands._run_send_file(f"{first.ref} {second.ref}", "the garden") == ""
        [album] = [call.args[0] for call in chat.send_photo_album.call_args_list]
        assert [caption for _, caption in album] == ["the garden", ""]
        assert all(Image.open(io.BytesIO(data)).format == "JPEG" for data, _ in album)
        chat.send_file.assert_not_called()

    def test_an_album_is_cut_at_the_size_a_chat_takes(self, commands, shelf, chat, monkeypatch):
        monkeypatch.setattr(Commands, "ALBUM_SIZE", 2)
        refs = [shelf.put(picture(colour=(shade, 0, 0)), f"{shade}.png").ref for shade in (10, 90, 170)]
        assert commands._run_send_file(" ".join(refs), "three of them") == ""
        albums = [call.args[0] for call in chat.send_photo_album.call_args_list]
        assert [len(album) for album in albums] == [2, 1]
        assert [caption for album in albums for _, caption in album] == ["three of them", "", ""]

    def test_pictures_and_a_document_together_put_the_caption_on_the_album_alone(self, commands, shelf, chat):
        one, two = shelf.put(picture(colour=(1, 2, 3)), "one.png"), shelf.put(picture(colour=(3, 2, 1)), "two.png")
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        assert commands._run_send_file(f"{one.ref} {invoice.ref} {two.ref}", "from the trip") == ""
        assert chat.send_photo_album.call_args.args[0][0][1] == "from the trip"
        chat.send_file.assert_called_once_with(PDF, "invoice.pdf", "application/pdf", caption="")

    def test_a_picture_that_does_not_convert_goes_out_as_it_is(self, commands, shelf, chat):
        put = shelf.put(b"\x89PNG not really", "broken.png", "image/png")
        with patch(RESIZE, return_value=None):
            assert commands._run_send_file(put.ref) == ""
        chat.send_file.assert_called_once_with(b"\x89PNG not really", "broken.png", "image/png", caption="")

    def test_a_document_no_chat_took_is_named_to_the_model_as_not_delivered(self, commands, shelf, chat):
        chat.send_file.return_value = False
        put = shelf.put(PDF, "invoice.pdf", "application/pdf")
        result = commands._run_send_file(put.ref)
        assert result.startswith("send_file failed") and "invoice.pdf" in result

    def test_the_files_that_arrived_are_not_reported_with_the_one_that_did_not(self, commands, shelf, chat):
        chat.send_file.side_effect = lambda data, name, mime_type, **route: name != "photos.zip"
        invoice, archive = shelf.put(PDF, "invoice.pdf", "application/pdf"), shelf.put(ZIP, "photos.zip", "application/zip")
        result = commands._run_send_file(f"{invoice.ref} {archive.ref}")
        assert "photos.zip" in result and "invoice.pdf" not in result

    def test_without_a_chat_interface_the_model_is_told_nothing_was_delivered(self, commands, shelf):
        put = shelf.put(picture(), "garden.png")     # the NullNotifier is installed: no chat runs
        assert "nothing was delivered" in commands._run_send_file(put.ref)

    def test_an_id_that_names_nothing_fails_the_command_and_sends_nothing(self, commands, shelf, chat):
        result = commands._run_send_file("file#41", "here")
        assert result.startswith("send_file failed") and "file#41" in result
        assert chat.mock_calls == []

    @pytest.mark.parametrize("args, files, caption", [
        (("file#1",), "file#1", ""),
        (("file#1 file#2", "Both invoices"), "file#1 file#2", "Both invoices"),
        (("file#1", "file#2", "Here", " you go"), "file#1 file#2", "Here, you go"),
        (("7", "file#9 is the other one"), "7", "file#9 is the other one"),
    ])
    def test_the_arguments_are_the_ids_and_then_the_caption_under_quoted_or_not(self, commands, shelf, args, files, caption):
        assert commands._files_and_caption(args) == (files, caption)

    def test_the_echo_names_the_files_and_not_the_caption(self, commands, shelf):
        echo = commands.describe("send_file", ["file#3", "The invoice from Alice"])
        assert "file#3" in echo and "Alice" not in echo


@pytest.mark.unit
class TestFilesThatDoNotArrive:
    def test_an_album_no_chat_took_is_reported_and_the_document_beside_it_still_goes(self, commands, shelf, chat):
        chat.send_photo_album.return_value = False
        one, two = shelf.put(picture(colour=(9, 9, 9)), "one.png"), shelf.put(picture(colour=(7, 7, 7)), "two.png")
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        result = commands._run_send_file(f"{one.ref} {two.ref} {invoice.ref}", "from the trip")
        assert result.startswith("send_file failed") and "invoice.pdf" not in result
        chat.send_file.assert_called_once()
        assert chat.send_file.call_args.args[:2] == (PDF, "invoice.pdf")

    def test_a_file_that_cannot_be_read_is_said_so_and_the_others_are_still_shown(self, commands, shelf):
        gone, notes = shelf.put(PDF, "invoice.pdf", "application/pdf"), shelf.put(b"Milk, bread and eggs.", "list.txt")
        read = ShelfFile.data

        def data(file):
            if file.name == "invoice.pdf":
                raise OSError(5, "Input/output error")
            return read(file)

        with patch.object(ShelfFile, "data", data):
            result = commands._view_files(f"{gone.ref} {notes.ref}")
        assert isinstance(result, str) and not result.startswith("view_file failed")
        assert gone.label() in result and "Milk, bread and eggs." in result
