"""The copies of config.yaml hold its credentials: which of them the folder keeps."""
import time
from calendar import timegm

import pytest

from common import ConfigBackups

NOW = timegm((2026, 12, 3, 7, 35, 0))
DAY = 86400


@pytest.fixture
def backups(tmp_path, monkeypatch):
    monkeypatch.setenv(ConfigBackups.FOLDER_ENV, str(tmp_path / "backups"))
    monkeypatch.setattr(ConfigBackups.time, "time", lambda: NOW)
    (tmp_path / "backups").mkdir()
    return tmp_path / "backups"


def _copy(folder, age_days: float, label: str = ""):
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(NOW - age_days * DAY))
    path = folder / f"config-{stamp}{'-' + label if label else ''}.yaml"
    path.write_text("owner_name: Marcus\n")
    return path


def _names(folder) -> set:
    return {p.name for p in folder.iterdir()}


@pytest.mark.unit
class TestWhatTheFolderKeeps:
    def test_the_copy_before_a_migration_outlives_any_number_of_config_sets(self, backups, monkeypatch):
        monkeypatch.setattr(ConfigBackups, "KEPT", 2)
        migration = _copy(backups, 30, ConfigBackups.MIGRATION_LABEL)
        newest = [_copy(backups, age) for age in (3, 2, 1)][1:]
        assert ConfigBackups.prune() == 1
        assert _names(backups) == {migration.name, *(p.name for p in newest)}

    def test_copies_from_migrations_do_not_push_out_the_ones_before_a_config_set(self, backups, monkeypatch):
        """2026-12-03: 78 newer copies named before-migration stood in the folder, and the next
        `config_set` would have kept ten of those and dropped the one real backup."""
        monkeypatch.setattr(ConfigBackups, "KEPT", 2)
        plain = _copy(backups, 5)
        for age in (4, 3, 2, 1):
            _copy(backups, age, ConfigBackups.MIGRATION_LABEL)
        assert ConfigBackups.prune() == 0
        assert plain.exists()

    def test_a_migrations_copy_goes_once_it_is_past_its_days(self, backups):
        old = _copy(backups, ConfigBackups.MIGRATION_DAYS + 1, ConfigBackups.MIGRATION_LABEL)
        kept = _copy(backups, ConfigBackups.MIGRATION_DAYS - 1, ConfigBackups.MIGRATION_LABEL)
        assert ConfigBackups.prune() == 1
        assert not old.exists() and kept.exists()

    def test_the_last_migrations_copy_stays_however_old(self, backups):
        only = _copy(backups, 10 * ConfigBackups.MIGRATION_DAYS, ConfigBackups.MIGRATION_LABEL)
        assert ConfigBackups.prune() == 0
        assert only.exists()

    def test_a_file_somebody_put_there_by_hand_is_left_alone(self, backups, monkeypatch):
        monkeypatch.setattr(ConfigBackups, "KEPT", 1)
        own = backups / "config.yaml.before-tips-off"
        undated = backups / f"config-mine-{ConfigBackups.MIGRATION_LABEL}.yaml"
        for path in (own, undated):
            path.write_text("owner_name: Marcus\n")
        _copy(backups, 400, ConfigBackups.MIGRATION_LABEL)
        _copy(backups, 1, ConfigBackups.MIGRATION_LABEL)
        ConfigBackups.prune()
        assert {own.name, undated.name} <= _names(backups)


@pytest.mark.unit
class TestTakingACopy:
    def test_a_copy_is_taken_and_the_folder_thinned_in_one_step(self, backups, tmp_path, monkeypatch):
        monkeypatch.setattr(ConfigBackups, "KEPT", 1)
        monkeypatch.setattr(ConfigBackups.time, "time_ns", lambda: NOW * 1_000_000_000)
        earlier = _copy(backups, 1)
        config = tmp_path / "config.yaml"
        config.write_text("owner_name: Charlotte\n")
        taken = ConfigBackups.take(config)
        assert _names(backups) == {taken.name} and not earlier.exists()
        assert taken.read_text() == "owner_name: Charlotte\n"

    def test_a_migrations_copy_is_one_the_keep_recognises(self, backups, tmp_path):
        config = tmp_path / "config.yaml"
        config.write_text("owner_name: Marcus\n")
        taken = ConfigBackups.take(config, ConfigBackups.MIGRATION_LABEL)
        assert ConfigBackups._taken_at(taken) is not None
        for age in range(1, ConfigBackups.KEPT + 3):
            _copy(backups, -age)     # newer plain copies than the keep holds
        ConfigBackups.prune()
        assert taken.exists()

    def test_the_folder_it_makes_is_the_owners_alone(self, tmp_path, monkeypatch):
        monkeypatch.setenv(ConfigBackups.FOLDER_ENV, str(tmp_path / "new" / "backups"))
        config = tmp_path / "config.yaml"
        config.write_text("owner_name: Marcus\n")
        taken = ConfigBackups.take(config)
        assert taken.parent.stat().st_mode & 0o077 == 0 and taken.stat().st_mode & 0o777 == 0o600


@pytest.mark.unit
class TestACopyWhoseNameCarriesNoDate:
    def test_one_among_the_dated_copies_stays_and_the_stale_one_after_it_still_goes(self, backups):
        """A migration's copy renamed by hand sorts in front of the dated ones: its age cannot
        be read, and neither it nor the thinning of the rest may fail for that."""
        undated = backups / f"config-2026-{ConfigBackups.MIGRATION_LABEL}.yaml"
        undated.write_text("owner_name: Marcus\n")
        stale = _copy(backups, ConfigBackups.MIGRATION_DAYS + 30, ConfigBackups.MIGRATION_LABEL)
        newest = _copy(backups, 1, ConfigBackups.MIGRATION_LABEL)
        assert ConfigBackups.prune() == 1
        assert _names(backups) == {undated.name, newest.name} and not stale.exists()

    @pytest.mark.xfail(strict=True, reason="prune() keeps the last name of the sorted list for good, and a hand-named "
                                           "config-<word>-before-migration.yaml sorts after every dated copy: the "
                                           "newest real migration copy then goes after MIGRATION_DAYS")
    def test_a_hand_named_copy_does_not_cost_the_last_migrations_copy_its_keep(self, backups):
        own = backups / f"config-mine-{ConfigBackups.MIGRATION_LABEL}.yaml"
        own.write_text("owner_name: Marcus\n")
        only = _copy(backups, 2 * ConfigBackups.MIGRATION_DAYS, ConfigBackups.MIGRATION_LABEL)
        ConfigBackups.prune()
        assert only.exists() and own.exists()
