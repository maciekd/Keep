"""The app's users: a name is a user, and a device is the user's whose stream it last opened.
The owner is built in — whoever `owner_name` names, and every device that named nobody."""
import pytest

from interfaces.app import Users as users_module
from interfaces.app.Users import FIRST_OWNER, Users
from tests.unit.interfaces.app.household import IPAD, MACBOOK, PIXEL, TABLET


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        self.now += 1.0     # every question is a moment later than the last
        return self.now


@pytest.fixture
def users(tmp_path):
    return Users(tmp_path, clock=Clock())


@pytest.fixture
def gone(users):
    """The users that left, as whoever holds something of theirs is told."""
    left = []
    users.dropped = left.append
    return left


class TestAName:
    def test_a_name_is_the_same_user_whatever_its_case_and_spaces(self, users):
        charlotte = users.resolve("Charlotte")
        assert charlotte != FIRST_OWNER
        assert users.resolve("  charlotte ") == charlotte == users.resolve("CHARLOTTE")
        assert len(users.all()) == 1

    def test_the_name_is_kept_as_it_was_first_typed(self, users):
        ingeborg = users.resolve("Ingeborg  af Keep")
        users.resolve("ingeborg AF keep")
        assert users.name_of(ingeborg) == "Ingeborg af Keep"

    def test_two_names_are_two_users(self, users):
        assert users.resolve("Charlotte") != users.resolve("Frances")

    @pytest.mark.parametrize("name", ["", "   ", None, "Marcus", " marcus "])
    def test_no_name_and_the_owners_name_are_the_owner_who_needs_no_record(self, users, name):
        assert users.resolve(name) == FIRST_OWNER
        assert users.all() == []

    def test_the_owner_goes_by_the_configs_owner_name(self, users):
        assert users.name_of(FIRST_OWNER) == "Marcus"

    def test_whoever_holds_a_users_things_is_told_of_a_new_user_once(self, users):
        made = []
        users.created = made.append
        charlotte = users.resolve("Charlotte")
        users.resolve("charlotte")
        users.resolve("Marcus")
        assert [(user.id, user.name) for user in made] == [(charlotte, "Charlotte")]

    def test_a_user_who_left_is_somebody_new_under_the_same_name(self, users, gone):
        charlotte = users.resolve("Charlotte")
        assert users.drop(charlotte, "asked to") is True
        assert [user.id for user in gone] == [charlotte]
        assert users.resolve("Charlotte") not in (charlotte, FIRST_OWNER)

    def test_dropping_nobody_tells_nobody(self, users, gone):
        assert users.drop("no-such-user", "asked to") is False
        assert gone == []


class TestADevice:
    def test_a_device_never_linked_is_the_owners(self, users):
        users.resolve("Charlotte")
        assert users.of(IPAD) == FIRST_OWNER

    def test_a_device_is_the_user_whose_name_its_stream_last_carried(self, users):
        charlotte, frances = users.resolve("Charlotte"), users.resolve("Frances")
        assert users.link(IPAD, charlotte)
        assert users.of(IPAD) == charlotte
        assert users.link(IPAD, frances)
        assert users.of(IPAD) == frances
        assert not users.linked(charlotte)

    def test_a_device_back_under_the_owners_name_is_nobodys_but_the_owners(self, users):
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        assert users.link(IPAD, FIRST_OWNER)
        assert users.of(IPAD) == FIRST_OWNER
        assert not users.linked(charlotte)

    def test_one_user_has_several_devices(self, users):
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        users.link(MACBOOK, charlotte)
        users.link(IPAD, FIRST_OWNER)
        assert users.of(MACBOOK) == charlotte and users.linked(charlotte)

    @pytest.mark.parametrize("device", ["", None, "short", "an id/with a slash", "x" * 65])
    def test_what_is_no_device_id_is_linked_to_nobody(self, users, device):
        charlotte = users.resolve("Charlotte")
        assert users.link(device, charlotte) is False
        assert users.of(device) == FIRST_OWNER
        assert not users.linked(charlotte)

    def test_a_link_to_a_user_nobody_is_changes_nothing(self, users):
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        assert users.link(IPAD, "no-such-user") is False
        assert users.of(IPAD) == charlotte

    def test_a_user_who_leaves_gives_their_devices_back_to_the_owner(self, users):
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        users.drop(charlotte, "asked to")
        assert users.of(IPAD) == FIRST_OWNER

    def test_beyond_the_devices_remembered_the_one_linked_longest_ago_is_the_owners_again(self, users, monkeypatch):
        monkeypatch.setattr(users_module, "MAX_LINKS", 2)
        charlotte = users.resolve("Charlotte")
        for device in (IPAD, MACBOOK, PIXEL):
            users.link(device, charlotte)
        assert [users.of(device) for device in (IPAD, MACBOOK, PIXEL)] == [FIRST_OWNER, charlotte, charlotte]


class TestTheLimit:
    def test_over_the_limit_the_user_whose_devices_were_away_longest_leaves(self, users, gone, monkeypatch):
        monkeypatch.setattr(users_module, "MAX_USERS", 3)
        charlotte, frances, ingeborg = (users.resolve(name) for name in ("Charlotte", "Frances", "Ingeborg"))
        users.link(PIXEL, frances)
        users.link(TABLET, ingeborg)
        users.link(IPAD, charlotte)     # the first to be known, and the last to be here
        alice = users.resolve("Alice")
        assert [user.id for user in gone] == [frances]
        assert {user.id for user in users.all()} == {charlotte, ingeborg, alice}
        assert users.of(PIXEL) == FIRST_OWNER
        assert users.of(IPAD) == charlotte

    def test_the_one_pushed_out_is_told_of_before_the_one_who_came(self, users, monkeypatch):
        monkeypatch.setattr(users_module, "MAX_USERS", 1)
        told = []
        users.dropped = lambda user: told.append(("left", user.name))
        users.created = lambda user: told.append(("came", user.name))
        users.resolve("Charlotte")
        users.resolve("Frances")
        assert told == [("came", "Charlotte"), ("left", "Charlotte"), ("came", "Frances")]

    def test_a_new_user_never_leaves_for_themselves(self, users, gone, monkeypatch):
        monkeypatch.setattr(users_module, "MAX_USERS", 1)
        users.resolve("Charlotte")
        frances = users.resolve("Frances")
        assert [user.name for user in gone] == ["Charlotte"]
        assert [user.id for user in users.all()] == [frances]


class TestTheFile:
    def test_users_and_links_are_there_after_a_restart(self, users, tmp_path):
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        again = Users(tmp_path)
        assert again.resolve("charlotte") == charlotte
        assert again.of(IPAD) == charlotte
        assert again.name_of(charlotte) == "Charlotte"

    def test_an_unreadable_file_starts_with_the_owner_alone_and_is_written_over(self, tmp_path):
        (tmp_path / users_module.FILE_NAME).write_text("{ this is not json", encoding="utf-8")
        users = Users(tmp_path)
        assert users.all() == [] and users.of(IPAD) == FIRST_OWNER
        charlotte = users.resolve("Charlotte")
        assert Users(tmp_path).resolve("Charlotte") == charlotte

    def test_a_link_to_a_user_the_file_no_longer_holds_is_not_loaded(self, users, tmp_path):
        import json
        charlotte = users.resolve("Charlotte")
        users.link(IPAD, charlotte)
        path = tmp_path / users_module.FILE_NAME
        state = json.loads(path.read_text(encoding="utf-8"))
        state["users"] = []
        path.write_text(json.dumps(state), encoding="utf-8")
        assert Users(tmp_path).of(IPAD) == FIRST_OWNER

    def test_without_a_directory_nothing_is_written(self, tmp_path):
        users = Users()
        users.link(IPAD, users.resolve("Charlotte"))
        assert list(tmp_path.iterdir()) == []

    def test_after_a_wipe_nobody_is_known_and_nothing_is_written_any_more(self, users, tmp_path):
        users.link(IPAD, users.resolve("Charlotte"))
        users.wiped()
        assert users.all() == [] and users.of(IPAD) == FIRST_OWNER
        users.link(PIXEL, users.resolve("Frances"))
        assert list(tmp_path.iterdir()) == []
