"""The config.yaml the installer writes: a Keep server's and an iMessage satellite's."""
import os
import re
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from common.ConfigManager import REQUIRED_KEYS, ConfigManager
from common.install import InstallConfig as module
from common.install.InstallConfig import InstallConfig
from common.install.LocalRunner import LocalModel
from common.install.Terminal import InstallFailed

from .fakes import ScriptedTerminal

INSTALL_SH = Path(__file__).resolve().parents[4] / 'install.sh'
INSTALL_ID = '11111111-2222-4333-8444-555555555555'


def installer(tmp_path, answers=None, branch='master', **env) -> InstallConfig:
    env = {'KEEP_DIR': str(tmp_path), 'KEEP_INSTALL_BRANCH': branch, 'KEEP_INSTALL_TELEMETRY_ID': INSTALL_ID, **env}
    return InstallConfig(ScriptedTerminal(answers, log_path=str(tmp_path / 'install.log')), env)


def written(tmp_path) -> dict:
    return yaml.safe_load((tmp_path / 'config.yaml').read_text())


def server(tmp_path, key='sk-ant-typed-47L', workspace='', **kwargs) -> dict:
    installer(tmp_path, **kwargs).write_server(key, workspace)
    return written(tmp_path)


def satellite(tmp_path, **kwargs) -> dict:
    installer(tmp_path, **kwargs).write_satellite()
    return written(tmp_path)


def loaded(path: Path) -> ConfigManager:
    """A ConfigManager on the file, as the process started on that config has it."""
    with patch.dict(os.environ, FLOXY_CONFIG=str(path)):
        return ConfigManager()


@pytest.mark.unit
class TestTheServersConfig:
    def test_writes_a_private_config_with_every_required_key(self, tmp_path):
        config = server(tmp_path)
        assert stat.S_IMODE((tmp_path / 'config.yaml').stat().st_mode) == 0o600
        assert loaded(tmp_path / 'config.yaml').missing_required(REQUIRED_KEYS) == []
        assert config['api_keys']['anthropic'] == 'sk-ant-typed-47L'
        assert 'anthropic_workspace' not in config['api_keys']   # a key tied to one workspace needs none
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config['vault']['key']))
        assert 'role' not in config and 'imessage_satellite' not in config and 'watchdog' not in config

    def test_two_installs_get_two_vault_passphrases(self, tmp_path):
        assert server(tmp_path)['vault']['key'] != server(tmp_path)['vault']['key']

    def test_workspace_id_is_written_for_a_key_not_tied_to_one(self, tmp_path):
        """Contract with config.yaml: ClaudeLLM reads the id as api_keys.anthropic_workspace."""
        assert server(tmp_path, workspace='wrkspc_01TEST')['api_keys']['anthropic_workspace'] == 'wrkspc_01TEST'

    def test_developer_release_follows_the_branch_the_install_was_made_from(self, tmp_path):
        """restart_server pulls the branch `developer_release` names, so a master install
        must keep following master and a release install the release branch."""
        assert server(tmp_path, branch='master')['developer_release'] is True
        assert server(tmp_path, branch='release')['developer_release'] is False

    def test_the_install_id_is_written_as_the_servers(self, tmp_path):
        """Contract with config.yaml: the server reads the install id as telemetry.id."""
        assert server(tmp_path)['telemetry'] == {'enabled': True, 'id': INSTALL_ID}

    def test_the_environment_opt_out_is_written(self, tmp_path):
        assert server(tmp_path, KEEP_NO_TELEMETRY='1')['telemetry'] == {'enabled': False}

    def test_the_vault_passphrase_is_shown_to_need_a_backup_and_is_not_in_the_log(self, tmp_path):
        config = installer(tmp_path)
        config.write_server('sk-ant-typed-47L', '')
        assert 'back' in config.terminal.said
        logged = (tmp_path / 'install.log').read_text()
        assert written(tmp_path)['vault']['key'] not in logged and 'sk-ant-typed-47L' not in logged

    def test_a_value_yaml_would_misread_comes_back_as_it_was_given(self, tmp_path):
        """The values go through a YAML library: an id of digits alone stays a string."""
        config = server(tmp_path, workspace='wrkspc: #1', KEEP_INSTALL_TELEMETRY_ID='12345')
        assert config['api_keys']['anthropic_workspace'] == 'wrkspc: #1'
        assert config['telemetry']['id'] == '12345'

    def test_every_key_is_on_a_line_of_its_own_as_the_scripts_read_it(self, tmp_path):
        """scripts/role.sh and install.sh read the file with awk: block style, a key a line."""
        server(tmp_path, workspace='wrkspc_01TEST')
        lines = [line for line in (tmp_path / 'config.yaml').read_text().splitlines() if not line.lstrip().startswith('#')]
        assert all(re.match(r'^( {2})?[a-z_]+:( \S.*)?$', line) for line in lines), lines


def local(tmp_path, model=LocalModel('Qwen3.8-27B-oQ4e-mtp'), **kwargs) -> dict:
    installer(tmp_path, **kwargs).write_server('', '', model)
    return written(tmp_path)


@pytest.mark.unit
class TestTheLocalServersConfig:
    """Contract with config.yaml's `local_backend` and `openai_compatible` keys, which the server
    reads at start (config.example.yaml documents them)."""

    def test_it_names_the_backend_and_the_model_and_holds_no_anthropic_key(self, tmp_path):
        config = local(tmp_path)
        assert config['local_backend'] == 'openai'
        assert config['openai_compatible'] == {'model': 'Qwen3.8-27B-oQ4e-mtp'}
        assert 'api_keys' not in config
        assert stat.S_IMODE((tmp_path / 'config.yaml').stat().st_mode) == 0o600

    def test_it_is_a_config_the_server_starts_on(self, tmp_path):
        """No key is asked for at start: the smart tier of a local install reads none."""
        local(tmp_path)
        config = loaded(tmp_path / 'config.yaml')
        assert config.missing_required(REQUIRED_KEYS) == []
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config.get('vault.key')))

    def test_an_address_and_a_key_of_the_users_omlx_are_written_only_when_there_are_any(self, tmp_path):
        config = local(tmp_path, LocalModel('Qwen3.8-27B-oQ4e-mtp', 'http://127.0.0.1:8011/v1', 'omlx-key-47L'))
        assert config['openai_compatible'] == {'model': 'Qwen3.8-27B-oQ4e-mtp', 'base_url': 'http://127.0.0.1:8011/v1',
                                               'api_key': 'omlx-key-47L'}

    def test_a_key_yaml_would_misread_comes_back_as_it_was(self, tmp_path):
        config = local(tmp_path, LocalModel('Qwen3.8-27B-oQ4e-mtp', '', 'no'))
        assert config['openai_compatible']['api_key'] == 'no'

    def test_the_rest_is_what_a_cloud_install_gets(self, tmp_path):
        config = local(tmp_path, branch='release')
        assert config['developer_release'] is False and config['telemetry'] == {'enabled': True, 'id': INSTALL_ID}

    def test_the_file_says_how_to_go_back_to_claude(self, tmp_path):
        local(tmp_path)
        text = (tmp_path / 'config.yaml').read_text()
        assert 'local_backend: none' in text and 'api_keys.anthropic' in text

    def test_every_key_is_on_a_line_of_its_own_as_the_scripts_read_it(self, tmp_path):
        local(tmp_path, LocalModel('Qwen3.8-27B-oQ4e-mtp', 'http://127.0.0.1:8011/v1', 'omlx-key-47L'))
        lines = [line for line in (tmp_path / 'config.yaml').read_text().splitlines() if not line.lstrip().startswith('#')]
        assert 'local_backend: openai' in lines
        assert not any('{' in line or line.count(': ') > 1 and '#' not in line for line in lines)


@pytest.mark.unit
class TestAPlansConfig:
    """`cloud_backend` and its values are a contract with assistant/llm (`CLOUD_BACKENDS`)."""

    def plan(self, tmp_path, backend) -> dict:
        installer(tmp_path).write_server('', '', backend=backend)
        return written(tmp_path)

    @pytest.mark.parametrize('backend', ['claude_plan', 'chatgpt_plan'])
    def test_it_names_the_backend_and_holds_no_key(self, tmp_path, backend):
        config = self.plan(tmp_path, backend)
        assert config['cloud_backend'] == backend and 'api_keys' not in config and 'local_backend' not in config
        assert stat.S_IMODE((tmp_path / 'config.yaml').stat().st_mode) == 0o600

    @pytest.mark.parametrize('backend', ['claude_plan', 'chatgpt_plan'])
    def test_the_backend_is_one_the_server_knows_and_the_config_one_it_starts_on(self, tmp_path, backend):
        from assistant.llm import CLOUD_BACKENDS
        self.plan(tmp_path, backend)
        assert backend in CLOUD_BACKENDS
        assert loaded(tmp_path / 'config.yaml').missing_required(REQUIRED_KEYS) == []

    @pytest.mark.parametrize('backend', ['claude_plan', 'chatgpt_plan'])
    def test_the_file_says_how_to_move_to_an_api_key(self, tmp_path, backend):
        self.plan(tmp_path, backend)
        text = (tmp_path / 'config.yaml').read_text()
        assert 'cloud_backend: anthropic' in text and 'api_keys.anthropic' in text

    def test_the_rest_is_what_a_key_install_gets(self, tmp_path):
        config = self.plan(tmp_path, 'chatgpt_plan')
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config['vault']['key'])) and config['telemetry']['id'] == INSTALL_ID

    def test_every_key_is_on_a_line_of_its_own_as_the_scripts_read_it(self, tmp_path):
        self.plan(tmp_path, 'claude_plan')
        lines = (tmp_path / 'config.yaml').read_text().splitlines()
        assert 'cloud_backend: claude_plan' in lines


@pytest.mark.unit
class TestACustomSetupsConfig:
    """The install whose owner writes the model into config.yaml themselves."""

    def custom(self, tmp_path) -> dict:
        installer(tmp_path).write_server('', '', backend='manual')
        return written(tmp_path)

    def test_it_names_no_model_and_holds_no_key(self, tmp_path):
        config = self.custom(tmp_path)
        assert not {'api_keys', 'cloud_backend', 'local_backend', 'ai'} & set(config)
        assert stat.S_IMODE((tmp_path / 'config.yaml').stat().st_mode) == 0o600

    def test_the_file_says_where_the_ways_are_documented(self, tmp_path):
        self.custom(tmp_path)
        assert 'config.example.yaml' in (tmp_path / 'config.yaml').read_text()

    def test_the_rest_is_what_a_key_install_gets(self, tmp_path):
        config = self.custom(tmp_path)
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config['vault']['key'])) and config['telemetry']['id'] == INSTALL_ID
        assert loaded(tmp_path / 'config.yaml').missing_required(REQUIRED_KEYS) == [], "only the model is the owner's to add"


@pytest.mark.unit
class TestAnOpenAIKeysConfig:
    def test_the_key_is_openais_and_the_backend_named(self, tmp_path):
        installer(tmp_path).write_server('sk-proj-typed-47L', '', backend='openai')
        config = written(tmp_path)
        assert config['api_keys'] == {'openai': 'sk-proj-typed-47L'} and config['cloud_backend'] == 'openai'
        assert loaded(tmp_path / 'config.yaml').missing_required(REQUIRED_KEYS) == []

    def test_an_anthropic_key_install_names_no_backend(self, tmp_path):
        """The default is not written: the file of an install on Claude is what it was before the plans."""
        assert 'cloud_backend' not in server(tmp_path)


@pytest.mark.unit
class TestTheSatellitesConfig:
    def test_the_role_and_the_port_are_the_ones_the_satellite_and_the_scripts_know(self):
        """A contract with config.yaml (common/Role.py, common/imessage/Satellite.py) and with
        install.sh, whose summary falls back on the same port."""
        from common import Role
        from common.imessage import Satellite
        assert module.SATELLITE_ROLE == Role.IMESSAGE_SATELLITE
        assert module.SATELLITE_PORT == Satellite.DEFAULT_PORT
        assert int(re.search(r'^SATELLITE_PORT=(\d+)', INSTALL_SH.read_text(), re.M).group(1)) == Satellite.DEFAULT_PORT

    def test_the_config_is_private_and_one_the_satellite_starts_on(self, tmp_path):
        """Contract with floxy_ai_server.py: the role it reads, and a section Satellite.py accepts."""
        from common import Role
        from common.imessage import Satellite
        config = satellite(tmp_path)
        path = tmp_path / 'config.yaml'
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        manager = loaded(path)
        with patch.object(Role, 'config', manager), patch.object(Satellite, 'config', manager):
            assert Role.current() == Role.IMESSAGE_SATELLITE
            assert Satellite.config_problem() == ''
            assert Satellite.bind_host() == Satellite.LOOPBACK, "with nobody asked, the satellite opens to this Mac only"
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config['imessage_satellite']['token']))
        assert 'api_keys' not in config and 'vault' not in config

    def test_the_watchdog_is_on_for_a_satellite(self, tmp_path):
        """Contract with common/Watchdog.KEY, which the satellite applies at each start: nobody is
        at a satellite to start it again."""
        from common import Watchdog
        assert satellite(tmp_path)[Watchdog.KEY] is True

    def test_two_installs_get_two_tokens(self, tmp_path):
        assert satellite(tmp_path)['imessage_satellite']['token'] != satellite(tmp_path)['imessage_satellite']['token']

    def test_the_token_reaches_neither_the_screen_nor_the_log(self, tmp_path):
        config = installer(tmp_path)
        config.write_satellite()
        token = written(tmp_path)['imessage_satellite']['token']
        assert token not in config.terminal.said and token not in (tmp_path / 'install.log').read_text()

    def test_the_release_line_and_the_telemetry_are_written_as_for_a_server(self, tmp_path):
        config = satellite(tmp_path, branch='master')
        assert config['developer_release'] is True and config['telemetry'] == {'enabled': True, 'id': INSTALL_ID}
        config = satellite(tmp_path, branch='release', KEEP_NO_TELEMETRY='1')
        assert config['developer_release'] is False and config['telemetry'] == {'enabled': False}

    @pytest.mark.parametrize('env, answers, expected, asked', [
        ({}, None, False, 0),
        ({'KEEP_LAN_ACCESS': '1'}, ['2'], True, 0),
        ({'KEEP_LAN_ACCESS': '0'}, ['2'], False, 0),
        ({'KEEP_LAN_ACCESS': 'Yes'}, None, True, 0),
        ({}, [''], False, 1),
        ({}, ['1'], False, 1),
        ({}, ['2'], True, 1),
        ({}, ['yes', ' 2 '], True, 2),
        ({}, ['a', 'b', 'c', '2'], False, 3),
    ], ids=['no terminal', 'the variable on', 'the variable off', 'the variable as a word', 'Enter', 'this Mac',
            'another Mac', 'a wrong answer first', 'three wrong answers'])
    def test_whether_it_answers_the_network_is_asked_once_and_closed_by_default(self, tmp_path, env, answers, expected, asked):
        config = installer(tmp_path, answers=answers, **env)
        config.write_satellite()
        assert written(tmp_path)['imessage_satellite']['lan_access'] is expected
        assert len(config.terminal.prompts) == asked

    def test_a_lan_variable_that_is_neither_yes_nor_no_stops_the_install(self, tmp_path):
        with pytest.raises(InstallFailed) as failure:
            installer(tmp_path, KEEP_LAN_ACCESS='maybe').write_satellite()
        assert 'KEEP_LAN_ACCESS' in failure.value.reason
        assert not (tmp_path / 'config.yaml').exists()
