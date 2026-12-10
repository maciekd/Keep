"""Files on their way out: `send_email` and `post_message` with files, and the approval card that names them."""
import io
from unittest.mock import MagicMock, Mock, patch

import pytest
from PIL import Image

from assistant import Destinations, Reactivation
from assistant.AssistantRequest import RequestContext
from assistant.FileShelf import ShelfFile
from assistant.commands.CommandProcessor import CommandProcessor
from assistant.commands.Commands import Commands
from assistant.commands.formats.CommandFormats import CommandFormats
from assistant.commands.formats.NamedParameterFormat import NamedParameterFormat
from assistant.integration.mail.MailAccess import MailAccess
from assistant.integration.mail.MailAccount import MailAccount

PDF = b"%PDF-1.7 invoice 4711"
ZIP = b"PK\x03\x04 the archive"
MAIL_ORIGIN = "the mail PE-AB from alice@example.com"


def picture(width: int = 40, height: int = 30) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (120, 200, 80)).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def mail():
    """The mailbox `send_email` sends through: two accounts by name, every send taken."""
    access = Mock()
    access.named.side_effect = lambda name: Mock() if name.strip().strip("'\"").lower() in ("personal", "work") else None
    access.send.return_value = ""
    access.files_problem.return_value = ""
    with patch.object(Commands, "_mail_access", return_value=access):
        yield access


@pytest.fixture
def commands():
    processor = Mock()
    processor.command_reply = None
    processor.command_reply_contains_error = False
    return Commands(processor)


@pytest.mark.unit
class TestSendEmailWithFiles:
    def test_the_files_of_the_last_argument_reach_the_mailbox_as_the_files_they_name(self, commands, mail, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf", MAIL_ORIGIN)
        assert commands.cmd_send_email("bob@example.com", "The invoice", "Here it is.", invoice.ref) == ""
        assert mail.send.call_args.args == ("bob@example.com", "The invoice", "Here it is.", "")
        assert [f.data() for f in mail.send.call_args.kwargs["files"]] == [PDF]

    @pytest.mark.parametrize("tail", [("Work", "{ref}"), ("{ref}", "Work"), ('"Work"', '"{ref}"')])
    def test_an_account_and_files_are_both_found_at_the_tail_in_either_order(self, commands, mail, shelf, tail):
        invoice = shelf.put(PDF, "invoice.pdf")
        commands.cmd_send_email("bob@example.com", "The invoice", "Here it is.", *[t.format(ref=invoice.ref) for t in tail])
        assert mail.send.call_args.args == ("bob@example.com", "The invoice", "Here it is.", "Work")
        assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [invoice.ref]

    def test_an_under_quoted_body_is_put_back_together_in_front_of_the_files(self, commands, mail, shelf):
        first, second = shelf.put(PDF, "invoice.pdf"), shelf.put(ZIP, "photos.zip")
        commands.cmd_send_email("bob@example.com", "Hi", "Bring Bob", "Carol and Dave", f"{first.ref} {second.ref}")
        assert mail.send.call_args.args[2] == "Bring Bob, Carol and Dave"
        assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [first.ref, second.ref]

    def test_a_body_that_is_an_id_and_nothing_else_stays_the_body(self, commands, mail, shelf):
        invoice = shelf.put(PDF, "invoice.pdf")
        commands.cmd_send_email("bob@example.com", "Which file", invoice.ref)
        assert mail.send.call_args.args[2] == invoice.ref
        assert "files" not in mail.send.call_args.kwargs

    def test_a_mail_without_files_is_sent_as_it_always_was(self, commands, mail):
        commands.cmd_send_email("bob@example.com", "Hi", "Hello there")
        mail.send.assert_called_once_with("bob@example.com", "Hi", "Hello there", "")

    def test_an_id_that_names_nothing_sends_no_mail(self, commands, mail):
        result = commands.cmd_send_email("bob@example.com", "The invoice", "Here it is.", "file#99")
        assert result.startswith("send_email failed") and "file#99" in result
        mail.send.assert_not_called()


@pytest.mark.unit
class TestTheCallFormats:
    """A named-parameter format hands a declared parameter left out in front of a given one
    over as an empty string: `files` without `account` arrives fifth, behind an empty fourth."""

    MAIL = [("to", "bob@example.com"), ("subject", "The invoice"), ("body", "Here it is, as promised.")]

    @staticmethod
    def _read(name: str, command: str, pairs: list) -> list[str]:
        fmt = CommandFormats.by_name(name)(Commands.command_names())
        assert isinstance(fmt, NamedParameterFormat)
        (read_name, params, _display), _rest = fmt.extract(fmt._render_block(command, [(k, v, True) for k, v in pairs]))
        assert read_name == command
        return params

    @pytest.mark.parametrize("name", ["qwen", "qwen4", "dsml", "invoke"])
    def test_send_email_gets_its_files_with_the_account_left_out(self, commands, mail, shelf, name):
        invoice = shelf.put(PDF, "invoice.pdf")
        params = self._read(name, "send_email", self.MAIL + [("files", invoice.ref)])
        assert params[3:] == ["", invoice.ref], "the account's place is kept, empty"
        assert commands.run("send_email", params) == ""
        assert mail.send.call_args.args == ("bob@example.com", "The invoice", "Here it is, as promised.", "")
        assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [invoice.ref]

    @pytest.mark.parametrize("name", ["qwen", "qwen4", "dsml", "invoke"])
    def test_send_email_gets_an_account_and_files(self, commands, mail, shelf, name):
        invoice = shelf.put(PDF, "invoice.pdf")
        params = self._read(name, "send_email", self.MAIL + [("account", "Work"), ("files", invoice.ref)])
        commands.run("send_email", params)
        assert mail.send.call_args.args[3] == "Work"
        assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [invoice.ref]

    @pytest.mark.parametrize("name", ["qwen", "qwen4", "dsml", "invoke"])
    def test_post_message_gets_its_files_with_the_text_left_out(self, commands, shelf, name):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        taken = []
        Destinations.clear()
        Destinations.register(Destinations.Destination(
            "owner", Destinations.KIND_CHAT, lambda text: True,
            send_file=lambda data, file_name, mime_type, caption: taken.append((file_name, caption)) or True))
        try:
            params = self._read(name, "post_message", [("destination", "owner"), ("files", invoice.ref)])
            assert not commands.run("post_message", params)
        finally:
            Destinations.clear()
        assert taken == [("invoice.pdf", "")]

    def test_keeps_own_format_takes_the_files_fourth_or_fifth_and_an_under_quoted_body(self, commands, mail, shelf):
        invoice = shelf.put(PDF, "invoice.pdf")
        fmt = CommandFormats.by_name("keep")(Commands.command_names())
        for call in (f'send_email("bob@example.com", "Hi", "Here it is", "{invoice.ref}")',
                     f'send_email("bob@example.com", "Hi", "Here it is", "", "{invoice.ref}")',
                     f'send_email(bob@example.com, Hi, Here it is, as promised, {invoice.ref})'):
            mail.send.reset_mock()
            (_name, params, _display), _rest = fmt.extract(call)
            commands.run("send_email", params)
            assert mail.send.call_args.args[2].startswith("Here it is"), call
            assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [invoice.ref], call


@pytest.mark.unit
class TestApprovalCard:
    def test_a_file_is_shown_by_its_name_size_and_origin_in_place_of_its_id(self, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf", MAIL_ORIGIN)
        details = Commands.approval_details(["bob@example.com", "The invoice", "Here it is.", "", invoice.ref])
        assert invoice.described() in details and MAIL_ORIGIN in details
        assert invoice.ref not in details
        assert "bob@example.com, The invoice, Here it is." in details

    def test_a_file_without_an_origin_is_still_named(self, shelf):
        invoice = shelf.put(PDF, "invoice.pdf")
        assert invoice.described() in Commands.approval_details(["bob@example.com", "Hi", "Hello", invoice.ref])

    def test_a_card_without_files_shows_the_arguments_joined_as_before(self, shelf):
        assert Commands.approval_details(["Anna", "are you home?", ""], str.upper) == "ANNA, ARE YOU HOME?, "

    def test_an_id_inside_a_text_is_left_as_written(self, shelf):
        invoice = shelf.put(PDF, "invoice.pdf")
        text = f"I attached {invoice.ref} for you"
        assert Commands.approval_details(["bob@example.com", "Hi", text]) == f"bob@example.com, Hi, {text}"


@pytest.mark.unit
class TestTheGateWithFiles:
    @staticmethod
    def _gate(params, mail_access, decision="approve"):
        processor = CommandProcessor(test_suite_mode=False)
        ran = []
        processor.commands.run = lambda command, params: (ran.append((command, params)) or "")
        asked = []
        bot = MagicMock()
        bot.request_approval = lambda title, details="", **_: asked.append(details) or decision
        dm = Mock()
        dm.is_killed = False
        dm.web_request_handler.wait_so_that_response_timing_is_natural = Mock(return_value=True)
        dm.web_request_handler.ctx = Mock(source="TextChat", conversation=4242, guest=False)
        try:
            with patch("assistant.Notifier._notifier", bot), \
                    patch("assistant.commands.CommandProcessor.LOCAL_DEVELOPMENT_MODE", False), \
                    patch.object(Commands, "_mail_access", return_value=mail_access):
                processor.invoke_command("send_email", params, dm)
                processor.command_queue.join()
        finally:
            processor.kill()
        return processor, ran, asked

    def test_the_owner_approves_a_card_that_names_the_file_and_where_it_came_from(self, mail, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf", MAIL_ORIGIN)
        params = ["bob@example.com", "The invoice", "Here it is.", invoice.ref]
        _, ran, asked = self._gate(params, mail)
        assert len(asked) == 1 and invoice.described() in asked[0] and MAIL_ORIGIN in asked[0]
        assert ran == [("send_email", params)]

    def test_a_file_that_is_not_kept_refuses_the_mail_before_anybody_is_asked(self, mail, shelf):
        processor, ran, asked = self._gate(["bob@example.com", "The invoice", "Here it is.", "file#99"], mail)
        assert asked == [] and ran == []
        assert any("file#99" in reply for reply in processor._sync_replies)

    def test_files_too_heavy_for_the_account_refuse_the_mail_before_anybody_is_asked(self, mail, shelf):
        invoice = shelf.put(PDF, "invoice.pdf")
        mail.files_problem.return_value = "the files are 23.0 MB in all, and a mail from Work carries 20.0 MB of files"
        processor, ran, asked = self._gate(["bob@example.com", "The invoice", "Here it is.", "Work", invoice.ref], mail)
        assert asked == [] and ran == []
        assert mail.files_problem.call_args.args[1] == "Work", "the limit asked is the sending account's"
        assert any("23.0 MB" in reply for reply in processor._sync_replies)

    def test_a_mail_without_files_is_asked_about_as_before(self, mail):
        _, ran, asked = self._gate(["bob@example.com", "Hi", "Line one\\nLine two"], mail)
        assert asked == ["bob@example.com, Hi, Line one\nLine two"]
        assert len(ran) == 1


@pytest.mark.unit
class TestPostMessageWithFiles:
    @pytest.fixture(autouse=True)
    def registry(self):
        Destinations.clear()
        self.texts, self.files = [], []
        self.refuse = lambda mime_type: False

        def take(data, name, mime_type, caption):
            if self.refuse(mime_type):
                return False
            self.files.append((data, name, mime_type, caption))
            return True

        Destinations.register(Destinations.Destination(
            "owner", Destinations.KIND_CHAT, lambda text: self.texts.append(text) or True, send_file=take,
            serves=lambda sender: sender.conversation == "chat-marcus"))
        Destinations.register(Destinations.Destination(
            "kitchen", Destinations.KIND_VOICE, lambda text: self.texts.append(text) or True))
        yield
        Destinations.clear()

    def test_the_text_is_the_caption_of_the_file(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        assert commands.cmd_post_message("owner", "The invoice from Alice", invoice.ref) is None
        assert self.files == [(PDF, "invoice.pdf", "application/pdf", "The invoice from Alice")]
        assert self.texts == [], "the text went as the caption, not as a message of its own"

    def test_files_alone_are_a_post(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        assert commands.cmd_post_message("owner", invoice.ref) is None
        assert [(name, caption) for _, name, _, caption in self.files] == [("invoice.pdf", "")]

    def test_only_the_first_of_several_files_carries_the_caption(self, commands, shelf):
        first, second = shelf.put(PDF, "invoice.pdf", "application/pdf"), shelf.put(ZIP, "photos.zip", "application/zip")
        commands.cmd_post_message("owner", "Both, as promised", f"{first.ref} {second.ref}")
        assert [(name, caption) for _, name, _, caption in self.files] == [
            ("invoice.pdf", "Both, as promised"), ("photos.zip", "")]

    def test_a_text_too_long_for_a_caption_goes_ahead_of_the_files(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        text = "word " * 400
        commands.cmd_post_message("owner", text, invoice.ref)
        assert self.texts == [text.strip()]
        assert [caption for *_, caption in self.files] == [""]

    def test_a_picture_goes_as_send_file_sends_one(self, commands, shelf):
        garden = shelf.put(picture(2100, 30), "garden.png", "image/png")
        commands.cmd_post_message("owner", "The garden", garden.ref)
        (data, name, mime_type, _), = self.files
        assert (name, mime_type) == ("garden.jpg", "image/jpeg")
        with Image.open(io.BytesIO(data)) as sent:
            assert max(sent.size) == Commands.SENT_PICTURE_MAX_DIMENSION

    def test_the_caption_is_vault_redacted(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        with patch("assistant.commands.Commands.redact_for_storage",
                   side_effect=lambda text: text.replace("4111 1111 1111 1111", "[card:primary]")):
            commands.cmd_post_message("owner", "paid with 4111 1111 1111 1111", invoice.ref)
        assert self.files[0][3] == "paid with [card:primary]"

    def test_a_destination_that_takes_no_files_refuses_the_post_whole(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        result = commands.cmd_post_message("kitchen", "The invoice is here", invoice.ref)
        assert result.startswith("post_message failed") and "kitchen" in result
        assert self.texts == [] and self.files == [], "not even the text is said"

    def test_a_file_the_chat_cannot_show_is_named_in_the_failure(self, commands, shelf):
        self.refuse = lambda mime_type: not mime_type.startswith("image/")
        garden, invoice = shelf.put(picture(), "garden.png", "image/png"), shelf.put(PDF, "invoice.pdf", "application/pdf")
        result = commands.cmd_post_message("owner", "Two files", f"{garden.ref} {invoice.ref}")
        assert result.startswith("post_message failed") and "invoice.pdf" in result and "garden" not in result
        assert [name for _, name, _, _ in self.files] == ["garden.jpg"]

    def test_an_id_that_names_nothing_posts_nothing(self, commands):
        result = commands.cmd_post_message("owner", "The invoice", "file#99")
        assert result.startswith("post_message failed") and "file#99" in result
        assert self.texts == [] and self.files == []

    def test_a_post_with_files_counts_as_writing_and_as_the_answer_like_one_with_text(self, commands, shelf):
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        asking = RequestContext(conversation="chat-marcus")
        commands._current_context = asking
        with patch.object(Reactivation, "assistant_wrote") as wrote:
            commands.cmd_post_message("owner", "Here it is", invoice.ref)
        wrote.assert_called_once()
        assert asking.answered_by_post

    def test_a_refused_post_with_files_is_neither(self, commands, shelf):
        self.refuse = lambda mime_type: True
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        asking = RequestContext(conversation="chat-marcus")
        commands._current_context = asking
        with patch.object(Reactivation, "assistant_wrote") as wrote:
            assert commands.cmd_post_message("owner", "Here it is", invoice.ref).startswith("post_message failed")
        wrote.assert_not_called()
        assert not asking.answered_by_post


class _Account(MailAccount):
    """An account that keeps what it was told to send."""
    FILES_MAX_BYTES = 1000

    def __init__(self, name: str):
        super().__init__()
        self._name = name
        self.sent = []

    name = property(lambda self: self._name)
    id_prefix = property(lambda self: self._name[:2].upper())
    address = property(lambda self: f"{self._name.lower()}@mlab.test")

    def _list(self, folder, unread_only): return []
    def _search(self, search_string): return []
    def _fetch(self, uid, folder): return None
    def _folders(self): return []
    def _move(self, uid, source, dest_folder): pass
    def _set_seen(self, uids, folder, seen): return set()
    def _recent_from(self, sender_contains, limit): return []
    def check(self): return True

    def _send(self, msg, recipients):
        self.sent.append(msg)
        return ""


@pytest.mark.unit
class TestMailAccessWithFiles:
    def test_the_named_account_sends_the_files(self, shelf):
        personal, work = _Account("Personal"), _Account("Work")
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        assert MailAccess([personal, work]).send("bob@example.com", "Hi", "Hello", "Work", files=[invoice]) == ""
        assert personal.sent == []
        (attached,) = [part for part in work.sent[0].walk() if part.get_filename()]
        assert attached.get_payload(decode=True) == PDF

    def test_the_limit_asked_about_is_the_sending_accounts(self, shelf):
        roomy, tight = _Account("Personal"), _Account("Work")
        roomy.FILES_MAX_BYTES = 10_000
        big = shelf.put(b"x" * 5000, "notes.txt", "text/plain")
        access = MailAccess([roomy, tight])
        assert access.files_problem([big], "Personal") == ""
        assert "Work" in access.files_problem([big], "Work")


def unreadable(name: str):
    """The shelved file called *name* fails to read, as one on a disk that gives out; the others read."""
    read = ShelfFile.data

    def data(file):
        if file.name == name:
            raise OSError(5, "Input/output error")
        return read(file)
    return patch.object(ShelfFile, "data", data)


@pytest.fixture
def owner_chat():
    """The `owner` destination, keeping what it is handed; `texts_taken` False refuses a text."""
    chat = Mock(texts=[], files=[], texts_taken=True)

    def say(text):
        chat.texts.append(text)
        return chat.texts_taken

    Destinations.clear()
    Destinations.register(Destinations.Destination(
        "owner", Destinations.KIND_CHAT, say,
        send_file=lambda data, name, mime_type, caption: chat.files.append((name, caption)) or True))
    yield chat
    Destinations.clear()


@pytest.mark.unit
class TestIdsSplitAtTheirCommas:
    """Keep's own format splits an unquoted argument at its commas: `file#1, file#2` arrives as
    two arguments, as an under-quoted body or caption does — and `send_file` takes them so."""

    @staticmethod
    def _read(call: str) -> list[str]:
        (_name, params, _display), _rest = CommandFormats.by_name("keep")(Commands.command_names()).extract(call)
        return params

    @pytest.mark.xfail(strict=True, reason="Commands._mail_arguments takes one tail argument as the files: of ids "
                                           "split at their commas only the last is attached, and the others are "
                                           "written into the mail's body")
    def test_send_email_attaches_every_file_and_leaves_the_body_as_written(self, commands, mail, shelf):
        first, second = shelf.put(PDF, "invoice.pdf"), shelf.put(ZIP, "photos.zip")
        commands.run("send_email", self._read(
            f"send_email(bob@example.com, Both files, Here they are, {first.ref}, {second.ref})"))
        assert mail.send.call_args.args[2] == "Here they are"
        assert [f.ref for f in mail.send.call_args.kwargs["files"]] == [first.ref, second.ref]

    @pytest.mark.xfail(strict=True, reason="Commands.cmd_post_message takes its last argument alone as the files: of "
                                           "ids split at their commas only the last is posted, and the others are "
                                           "written into the caption")
    def test_post_message_posts_every_file_under_the_caption_as_written(self, commands, shelf, owner_chat):
        first, second = shelf.put(PDF, "invoice.pdf", "application/pdf"), shelf.put(ZIP, "photos.zip", "application/zip")
        commands.run("post_message", self._read(f"post_message(owner, Both files, {first.ref}, {second.ref})"))
        assert owner_chat.files == [("invoice.pdf", "Both files"), ("photos.zip", "")]


@pytest.mark.unit
class TestAPostThatCannotGo:
    def test_a_text_sent_ahead_that_the_chat_refuses_takes_no_file_with_it(self, commands, shelf, owner_chat):
        """A text too long for a caption goes first as a message of its own: when that is not
        taken, the files do not arrive alone and unexplained."""
        owner_chat.texts_taken = False
        invoice = shelf.put(PDF, "invoice.pdf", "application/pdf")
        result = commands.cmd_post_message("owner", "word " * Destinations.CAPTION_MAX_CHARS, invoice.ref)
        assert result.startswith("post_message failed")
        assert len(owner_chat.texts) == 1 and owner_chat.files == []

    def test_a_file_that_cannot_be_read_from_the_shelf_posts_nothing_of_the_post(self, commands, shelf, owner_chat):
        first, second = shelf.put(PDF, "invoice.pdf", "application/pdf"), shelf.put(ZIP, "photos.zip", "application/zip")
        with unreadable("photos.zip"):
            result = commands.cmd_post_message("owner", "Both files", f"{first.ref} {second.ref}")
        assert result.startswith("post_message failed")
        assert owner_chat.texts == [] and owner_chat.files == [], "the readable file does not go without the other"

    def test_a_refusal_hook_that_raises_leaves_the_decision_to_the_owner(self, commands):
        """`refusal` is asked before the approval card: a hook that breaks must not turn into a
        refusal nobody decided on, nor into a command that fails without its card."""
        with patch.object(Commands, "refuse_send_email", side_effect=RuntimeError("the shelf is gone")):
            assert commands.refusal("send_email", ["bob@example.com", "Hi", "Hello there"]) == ""
