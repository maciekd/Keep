"""FirstRun: a young install, or one whose user is running setup commands, is in the FTUE —
the setup toolkit preloaded and the integrations' state in the prompt; the brief greets an
install with fewer than three integrations."""
import json
from unittest.mock import patch

import pytest

from assistant import FirstRun
from common.ConfigManager import config


def _config(overrides: dict):
    real_get = config.get
    return patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default)))


def _photo_tiers(block) -> dict:
    return {f'ai.{tier}': block for tier in FirstRun.PHOTO_TIERS}


@pytest.mark.unit
class TestBriefDue:
    def test_no_enabled_integration_opens_the_brief(self):
        with _config({'enabled_integrations': []}):
            assert FirstRun.brief_due() is True

    def test_two_enabled_integrations_still_do(self):
        with _config({'enabled_integrations': ['iMessage', 'iCloud']}):
            assert FirstRun.brief_due() is True

    def test_three_enabled_integrations_retire_it(self):
        with _config({'enabled_integrations': ['iMessage', 'iCloud', 'Photos']}):
            assert FirstRun.brief_due() is False


DAY = 86400
NOW = 1_800_000_000.0


@pytest.mark.unit
class TestInFtue:
    """Setup is in progress while fewer than FTUE_INTEGRATION_THRESHOLD integrations are
    enabled, or while the install is younger than FTUE_INSTALL_DAYS and a setup command ran in
    the last FTUE_SETUP_GRACE_HOURS."""

    ENOUGH = ['a', 'b', 'c']

    def _paths(self, tmp_path, installed_days_ago=None, setup_hours_ago=None):
        state, activity = tmp_path / "first_run.json", tmp_path / "setup_activity.json"
        if installed_days_ago is not None:
            FirstRun.State.fresh(now=NOW - installed_days_ago * DAY).save(state)
        if setup_hours_ago is not None:
            FirstRun.note_setup_activity(now=NOW - setup_hours_ago * 3600, path=activity)
        return dict(now=NOW, state_path=state, activity_path=activity)

    def test_too_few_integrations_is_setup_whatever_the_age_and_activity(self, tmp_path):
        with _config({'enabled_integrations': ['a', 'b']}):
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=400)) is True
            assert FirstRun.in_ftue(**self._paths(tmp_path)) is True

    def test_a_young_install_with_recent_setup_activity_is_in_setup_whatever_is_enabled(self, tmp_path):
        with _config({'enabled_integrations': ['a', 'b', 'c', 'd', 'e', 'f']}):
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=0.1, setup_hours_ago=1)) is True

    def test_an_install_a_few_days_old_still_is_while_the_user_keeps_at_it(self, tmp_path):
        with _config({'enabled_integrations': self.ENOUGH}):
            days, hours = FirstRun.FTUE_INSTALL_DAYS - 1, FirstRun.FTUE_SETUP_GRACE_HOURS - 1
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=days, setup_hours_ago=hours)) is True

    def test_a_young_install_that_has_gone_quiet_is_not(self, tmp_path):
        with _config({'enabled_integrations': self.ENOUGH}):
            hours = FirstRun.FTUE_SETUP_GRACE_HOURS + 1
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=3, setup_hours_ago=hours)) is False
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=3)) is False

    def test_an_old_install_is_not_whatever_the_setup_activity(self, tmp_path):
        with _config({'enabled_integrations': self.ENOUGH}):
            days = FirstRun.FTUE_INSTALL_DAYS + 1
            assert FirstRun.in_ftue(**self._paths(tmp_path, installed_days_ago=days, setup_hours_ago=1)) is False

    def test_an_established_install_without_a_state_file_counts_as_old(self, tmp_path):
        with _config({'enabled_integrations': self.ENOUGH}):
            assert FirstRun.in_ftue(**self._paths(tmp_path, setup_hours_ago=1)) is False

    @pytest.mark.parametrize("enabled, installed_days_ago, setup_hours_ago", [
        (['a', 'b'], None, None),                                              # too few integrations
        (ENOUGH, None, 1),                                                     # established, no state file
        (ENOUGH, 1, 1),                                                        # young and active
        (ENOUGH, 1, FirstRun.FTUE_SETUP_GRACE_HOURS + 1),                      # young but quiet
    ])
    def test_the_pollers_call_traces_nothing_on_any_branch_and_keeps_the_verdict(
            self, tmp_path, enabled, installed_days_ago, setup_hours_ago):
        """The integrations section polls in_ftue every few seconds and logs the verdict itself
        when it changes; the quiet call must reach the same verdict without a trace line."""
        paths = self._paths(tmp_path, installed_days_ago=installed_days_ago, setup_hours_ago=setup_hours_ago)
        with _config({'enabled_integrations': enabled}):
            loud = FirstRun.in_ftue(**paths)
            with patch.object(FirstRun, 'trace') as trace:
                quiet = FirstRun.in_ftue(**paths, verbose=False)
        assert quiet is loud
        trace.assert_not_called()

    def test_the_activity_stamp_is_the_time_the_command_ran(self, tmp_path):
        path = tmp_path / "setup_activity.json"
        FirstRun.note_setup_activity(now=NOW, path=path)
        assert FirstRun.last_setup_activity(path) == NOW

    def test_an_unreadable_stamp_counts_as_no_activity(self, tmp_path):
        path = tmp_path / "setup_activity.json"
        path.write_text("not json")
        assert FirstRun.last_setup_activity(path) is None
        path.write_text(json.dumps({"something_else": 1}))
        assert FirstRun.last_setup_activity(path) is None

    def test_the_setup_toolkit_is_preloaded_only_while_setup_is_in_progress(self):
        from assistant.commands import Toolkits
        with patch.object(FirstRun, "in_ftue", return_value=True):
            assert FirstRun.preload_toolkits() == ("setup",)
        with patch.object(FirstRun, "in_ftue", return_value=False):
            assert FirstRun.preload_toolkits() == ()
        assert Toolkits.by_name("setup") is not None


@pytest.mark.unit
class TestBrief:
    def test_names_the_owner_when_known(self):
        with _config({'owner_name': 'Anna'}):
            text = FirstRun.brief()
        assert "You are talking to Anna." in text
        assert "owner_name is not set" not in text

    def test_the_gemini_pitch_is_made_only_while_the_photo_index_runs_on_claude(self, on_a_mac):
        with _config({'local_backend': 'none', **_photo_tiers(None)}):
            assert "Gemini" in FirstRun.brief()

    @pytest.mark.parametrize("backend", ["ollama", "ds4", "openai"])
    def test_a_local_install_is_told_the_index_is_local_and_reads_nothing_of_gemini_or_claude(self, on_a_mac, backend):
        with _config({'local_backend': backend, **_photo_tiers(None)}):
            text = FirstRun.brief()
        assert 'enable_integration("Photos")' in text
        assert "Gemini" not in text and "Claude" not in text and "api_keys" not in text
        assert "local model" in text

    def test_an_index_already_on_gemini_is_not_pitched_gemini(self, on_a_mac):
        with _config({'local_backend': 'none', **_photo_tiers({'llm': 'GeminiLLM'})}):
            text = FirstRun.brief()
        assert 'enable_integration("Photos")' in text and "Gemini" not in text

    def test_the_backfill_line_is_a_line_of_the_brief(self):
        """`brief()` drops it on a plan by replacing these very bytes: reworded in one place alone,
        the outline would go on promising a backfill the pipeline no longer does."""
        assert FirstRun.BACKFILL_LINE in FirstRun.BRIEF and FirstRun.BACKFILL_LINE.endswith("\n")

    @pytest.mark.parametrize("backend", ["claude_plan", "chatgpt_plan"])
    def test_on_a_subscription_the_outline_does_not_promise_the_three_year_backfill(self, on_a_mac, backend):
        with _config({'cloud_backend': 'anthropic', 'local_backend': 'none', **_photo_tiers(None)}):
            on_a_key = FirstRun.brief()
        with _config({'cloud_backend': backend, 'local_backend': 'none', **_photo_tiers(None)}):
            on_a_plan = FirstRun.brief()
        assert FirstRun.BACKFILL_LINE in on_a_key
        assert "three years" not in on_a_plan
        assert on_a_plan.count("\n") < on_a_key.count("\n"), "the line is gone whole, not left as an empty bullet"

    def test_a_local_install_keeps_the_backfill_whatever_the_cloud_backend_says(self, on_a_mac):
        """`cloud_backend` may be left from before the switch: nothing goes to the plan."""
        with _config({'cloud_backend': 'claude_plan', 'local_backend': 'ollama', **_photo_tiers(None)}):
            assert FirstRun.BACKFILL_LINE in FirstRun.brief()

    def test_asks_for_the_owner_name_when_not_set(self):
        with _config({'owner_name': 'user'}):
            text = FirstRun.brief()
        assert 'config_set("owner_name", ...)' in text
        assert "You are talking to" not in text
