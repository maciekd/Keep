"""The approval card: what an approval asks about as rows, and the cards the core's commands hand over."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from assistant.commands.ApprovalCard import ApprovalCard
from assistant.commands.Commands import Commands
from assistant.integration.mail.MailAccess import MailAccess, SEND_FROM_KEY

PDF = b"%PDF-1.7 menu"
MAIL_ORIGIN = "the mail PE-AB from bob@example.com"

MAIL = ApprovalCard(source="mail", label="Mail", heading="Dinner on Friday",
                    fields=(("From", "m@mlab.test"), ("To", "alice@example.com")), body="At seven?\n\nMarcus",
                    files=(("menu.pdf (PDF, 84 KB)", MAIL_ORIGIN), ("map.png (PNG, 2 MB)", "")),
                    approve="Send", deny="Don't send")


@pytest.fixture
def commands():
    processor = Mock()
    processor.command_reply = None
    processor.command_reply_contains_error = False
    return Commands(processor)


@contextmanager
def mailbox(*accounts, send_from=""):
    """The mailbox `send_email` sends through, over accounts that are a name and an address, with
    config.yaml's `mail.send_from` as given."""
    config = Mock()
    config.get.side_effect = lambda key, default=None: send_from if key == SEND_FROM_KEY else default
    with patch.object(Commands, "_mail_access", return_value=MailAccess(list(accounts))), \
            patch("assistant.integration.mail.MailAccess.ConfigManager.get_instance", return_value=config):
        yield


def account(name: str, address: str):
    return SimpleNamespace(name=name, address=address, id_prefix=name[:2].upper())


PERSONAL, WORK = account("Personal", "m@mlab.test"), account("Work", "marcus@example.com")


@pytest.mark.unit
class TestApprovalCard:
    def test_the_fields_of_the_card_are_a_contract_with_the_apps(self):
        """`source`, `label`, `heading`, `fields[label, value]`, `body`, `files[name, note]`,
        `approve`, `deny` — docs/plans/APP_CHAT_PLAN.md."""
        assert MAIL.as_dict() == {
            "source": "mail", "label": "Mail", "heading": "Dinner on Friday",
            "fields": [{"label": "From", "value": "m@mlab.test"}, {"label": "To", "value": "alice@example.com"}],
            "body": "At seven?\n\nMarcus",
            "files": [{"name": "menu.pdf (PDF, 84 KB)", "note": MAIL_ORIGIN}, {"name": "map.png (PNG, 2 MB)", "note": ""}],
            "approve": "Send", "deny": "Don't send"}

    def test_the_text_says_everything_the_card_shows(self):
        text = MAIL.as_text()
        for shown in ("Dinner on Friday", "m@mlab.test", "alice@example.com", "At seven?\n\nMarcus",
                      "menu.pdf (PDF, 84 KB)", MAIL_ORIGIN, "map.png (PNG, 2 MB)"):
            assert shown in text
        assert text.index("alice@example.com") < text.index("At seven?") < text.index("menu.pdf")

    def test_each_row_of_the_text_names_what_its_value_is(self):
        lines = MAIL.as_text().splitlines()
        assert any("From" in line and "m@mlab.test" in line for line in lines)
        assert any("To" in line and "alice@example.com" in line for line in lines)

    def test_a_card_of_a_body_alone_is_its_body_as_text(self):
        assert ApprovalCard(source="message", label="iMessage", body="On my way").as_text() == "On my way"

    def test_a_card_without_files_says_nothing_of_files(self):
        card = ApprovalCard(source="message", label="iMessage", fields=(("To", "Charlotte"),), body="On my way")
        assert "file" not in card.as_text().lower()

    def test_a_file_that_came_from_nowhere_is_named_without_a_dangling_origin(self):
        card = ApprovalCard(source="mail", label="Mail", files=(("map.png (PNG, 2 MB)", ""),))
        assert card.as_text().splitlines()[-1] == "map.png (PNG, 2 MB)"

    def test_a_card_that_words_no_answer_still_offers_two_different_ones(self):
        plain = ApprovalCard(source="server", label="Server").as_dict()
        assert plain["approve"] and plain["deny"] and plain["approve"] != plain["deny"]


@pytest.mark.unit
class TestTheCardOfACommand:
    def test_a_command_without_the_hook_has_no_card(self, commands):
        assert commands.approval_card("restart_server", []) is None

    def test_a_hook_that_raises_costs_the_card_and_not_the_approval(self, commands):
        with patch.object(Commands, "card_send_email", side_effect=RuntimeError("no mailbox")):
            assert commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"]) is None

    def test_arguments_that_are_one_string_reach_the_hook_as_one_argument(self, commands):
        with mailbox(PERSONAL):
            assert commands.approval_card("send_email", "alice@example.com") is None


@pytest.mark.unit
class TestTheMailCard:
    def test_the_mail_is_laid_out_as_it_will_go(self, commands):
        with mailbox(PERSONAL, WORK):
            card = commands.approval_card("send_email", ["alice@example.com", "Dinner on Friday", "At seven?\\n\\nMarcus"])
        assert card.fields == (("From", "m@mlab.test"), ("To", "alice@example.com"))
        assert card.heading == "Dinner on Friday"
        assert card.body == "At seven?\n\nMarcus", "the preview breaks its lines where the mail will"
        assert card.files == ()

    def test_mail_is_the_source_the_apps_pick_the_mark_by(self, commands):
        """`source: mail` is a contract with the apps."""
        with mailbox(PERSONAL):
            assert commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"]).source == "mail"

    def test_a_named_account_is_the_sender_shown_and_no_part_of_the_body(self, commands):
        with mailbox(PERSONAL, WORK):
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello", "work"])
        assert dict(card.fields)["From"] == "marcus@example.com"
        assert card.body == "Hello"

    def test_the_account_the_setting_names_is_the_sender_shown_when_none_is_named(self, commands):
        with mailbox(PERSONAL, WORK, send_from="Work"):
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"])
        assert dict(card.fields)["From"] == "marcus@example.com"

    def test_an_account_without_an_address_is_shown_by_its_name(self, commands):
        with mailbox(account("Shared", "")):
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"])
        assert dict(card.fields)["From"] == "Shared"

    def test_without_an_account_the_card_has_no_sender_row(self, commands):
        with mailbox():
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"])
        assert card.fields == (("To", "alice@example.com"),)

    def test_the_files_are_shown_as_what_they_are_and_where_they_came_from_never_by_id(self, commands, shelf):
        menu = shelf.put(PDF, "menu.pdf", "application/pdf", MAIL_ORIGIN)
        route = shelf.put(b"GIF89a the route", "route.gif", "image/gif")
        with mailbox(PERSONAL):
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Both attached.",
                                                         f"{menu.ref} {route.ref}"])
        assert card.files == ((menu.described(), MAIL_ORIGIN), (route.described(), ""))
        assert card.body == "Both attached."
        assert menu.ref not in card.as_text() and route.ref not in card.as_text()

    def test_arguments_too_short_for_a_mail_make_no_card(self, commands):
        with mailbox(PERSONAL):
            assert commands.approval_card("send_email", ["alice@example.com", "Hi"]) is None
            assert commands.approval_card("send_email", []) is None

    def test_the_two_answers_are_worded_as_sending(self, commands):
        with mailbox(PERSONAL):
            card = commands.approval_card("send_email", ["alice@example.com", "Hi", "Hello"])
        assert "send" in card.approve.lower() and "send" in card.deny.lower() and card.approve != card.deny


@pytest.mark.unit
class TestTheMessageCard:
    @staticmethod
    def _numbered(recipient: str) -> str:
        return f"{recipient} Example (+46701740605)"

    def test_the_addressee_is_worded_by_the_command_and_the_body_is_what_will_go(self, commands):
        card = commands.message_card("iMessage", ("Charlotte", "On my way\\nhome"), self._numbered)
        assert card.fields == (("To", "Charlotte Example (+46701740605)"),)
        assert card.body.startswith("On my way\nhome")
        assert card.body.endswith(commands.AI_MESSAGE_SUFFIX), "the footer goes out with the message, so it is shown"
        assert (card.source, card.label) == ("message", "iMessage")

    def test_the_footer_is_not_shown_when_it_will_not_be_sent(self, commands):
        import common.ConfigManager as config_module
        real_get = config_module.config.get
        with patch.object(config_module.config, "get",
                          lambda key, *a, **k: False if key == "ai_message_footer" else real_get(key, *a, **k)):
            card = commands.message_card("iMessage", ("Charlotte", "On my way"), self._numbered)
        assert card.body == "On my way"

    def test_a_body_split_on_its_commas_is_shown_whole(self, commands):
        card = commands.message_card("WhatsApp", ("Bob", "late", "sorry"), self._numbered)
        assert card.body.startswith("late, sorry")

    @pytest.mark.parametrize("args", [(), ("Charlotte",), ("", "On my way"), ("Charlotte", "  ")])
    def test_arguments_that_are_not_a_recipient_and_a_message_make_no_card(self, commands, args):
        asked = []
        assert commands.message_card("iMessage", args, lambda r: asked.append(r) or r) is None
        assert asked == [], "nobody is looked up for a message that cannot go"
