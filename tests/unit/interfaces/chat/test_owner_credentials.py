"""What the owner's private chat shows of the vault: every value but the ones that open an
account or pay — through a real vault and its redactor, whatever way the reply arrives."""
import pytest

from assistant.AssistantEvents import RoundEnd, Token
from common.vault.Redactor import Redactor
from common.vault.Vault import Vault
from interfaces.chat.ChatSession import _Request

from .fakes import FakeAssistant
from .test_chat_session import hub, session, transport  # noqa: F401 — the fixtures

pytestmark = pytest.mark.unit

VALUES = {"password": "Kx7!plum-Orchard", "card": "4111-1111-1111-1111", "api_key": "sk-keep-7f3a9c2e41b8d605",
          "phone": "+46701740605", "email": "charlotte@example.com", "plate": "KEP 47L",
          "personal_id": "19850203-1234"}
OPENS_OR_PAYS = ("password", "card", "api_key")


@pytest.fixture
def owner(session, tmp_path):
    """The owner's private chat over a vault holding one value of each kind."""
    vault = Vault(tmp_path / "vault.bin", "correct horse battery staple")
    for kind, value in VALUES.items():
        vault.add(kind, f"Charlotte's {kind}", value, id=f"charlotte-{kind}")
    session._redactor = Redactor(vault)
    return session


def reply(session, hub, *chunks: str, guest: bool = False) -> None:
    hub.assistant = FakeAssistant([*(Token(chunk) for chunk in chunks), RoundEnd(), None])
    session._reply(_Request(), "what is it?", "Marcus", None, False, guest=guest)


@pytest.mark.parametrize("kind", sorted(VALUES))
def test_the_owner_reads_every_value_but_one_that_opens_an_account_or_pays(owner, hub, transport, kind):
    reply(owner, hub, f"It is {VALUES[kind]}, as you asked.")
    assert (VALUES[kind] in transport.texts[-1]) == (kind not in OPENS_OR_PAYS)
    assert (VALUES[kind] in hub.transcript[-1][4]) == (kind not in OPENS_OR_PAYS)


@pytest.mark.parametrize("kind", OPENS_OR_PAYS)
def test_a_credential_that_arrives_in_two_chunks_is_masked_once_it_is_whole(owner, hub, transport, kind):
    value = VALUES[kind]
    reply(owner, hub, f"Her number is {VALUES['phone']} and it is {value[:7]}", f"{value[7:]}, as you asked.")
    assert value not in transport.texts[-1]
    assert value[7:-4] not in transport.texts[-1], "the second chunk's part of it, short of the digits a mask keeps"
    assert VALUES["phone"] in transport.texts[-1], "what is no credential stays as written beside it"


def test_a_number_split_over_two_chunks_reaches_the_owner_whole(owner, hub, transport):
    phone = VALUES["phone"]
    reply(owner, hub, f"Her number is {phone[:5]}", f"{phone[5:]}, call her.")
    assert phone in transport.texts[-1]


def test_two_credentials_of_one_reply_are_both_masked_though_the_first_was_masked_a_chunk_ago(owner, hub, transport):
    reply(owner, hub, f"The password is {VALUES['password']}. ", f"The card is {VALUES['card']}.")
    assert VALUES["password"] not in transport.texts[-1] and VALUES["card"] not in transport.texts[-1]


def test_a_guest_of_the_same_chat_reads_none_of_them(owner, hub, transport):
    reply(owner, hub, "They are " + ", ".join(VALUES.values()), guest=True)
    assert not [kind for kind, value in VALUES.items() if value in transport.texts[-1]]
