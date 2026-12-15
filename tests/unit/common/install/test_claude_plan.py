"""The Claude plan step of a new install, over a Claude Code that is scripted: no process starts."""
import pytest

from common import ClaudeCli
from common.ClaudeCli import AuthStatus
from common.install import ClaudePlan as module
from common.install.ClaudePlan import ClaudePlan
from common.install.Terminal import InstallFailed

from .fakes import ScriptedTerminal

CLI = '/Users/marcus/.local/bin/claude'
ON_PRO = AuthStatus(CLI, True, 'pro', 'm@mlab.test', 'firstParty')
LOGGED_OUT = AuthStatus(CLI)
ON_A_KEY = AuthStatus(CLI, True, '', 'console', 'firstParty')


@pytest.fixture
def claude(monkeypatch):
    """Claude Code as the step meets it: `paths` is what each look for the binary finds, `statuses`
    what each `auth status` answers (the last repeats), `proof` what the proof request raises;
    `installs`, `logins` and `proofs` count what ran, `install_ok` and `login_exit` say how it went."""
    state = {'paths': [CLI], 'statuses': [ON_PRO], 'proof': None, 'installs': [], 'logins': 0, 'proofs': 0,
             'install_ok': True, 'login_exit': 0, 'env': None}

    def turn(name):
        return state[name].pop(0) if len(state[name]) > 1 else state[name][0]

    def auth_status(env=None, binary=None, **_):
        state['env'] = env
        return turn('statuses')

    def prove(binary=None, **_):
        state['proofs'] += 1
        if state['proof']:
            raise state['proof']

    def log_in(self, binary):
        state['logins'] += 1
        return state['login_exit']
    monkeypatch.setattr(ClaudeCli, 'path', lambda: turn('paths'))
    monkeypatch.setattr(ClaudeCli, 'auth_status', auth_status)
    monkeypatch.setattr(ClaudeCli, 'prove', prove)
    monkeypatch.setattr(ClaudePlan, 'log_in', log_in)
    monkeypatch.setattr(module.Terminal, 'run', lambda self, label, argv, env=None: state['installs'].append(argv) or state['install_ok'])
    return state


def step(answers=()) -> ClaudePlan:
    return ClaudePlan(ScriptedTerminal(None if answers is None else list(answers)), {})


@pytest.mark.unit
class TestSetUp:
    def test_a_machine_logged_in_on_a_plan_is_proven_and_nothing_else_runs(self, claude):
        plan = step()
        assert plan.set_up() == 'Claude Pro'
        assert (claude['installs'], claude['logins'], claude['proofs']) == ([], 0, 1)
        assert 'Claude Pro plan verified' in plan.terminal.said

    def test_the_login_is_asked_about_without_a_key_answering_for_it(self, claude, monkeypatch):
        """An ANTHROPIC_API_KEY in the installer's environment would be reported as the login."""
        monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-env-47L')
        step().set_up()
        assert 'ANTHROPIC_API_KEY' not in claude['env']

    def test_a_missing_claude_code_is_installed_with_anthropics_own_installer(self, claude):
        claude['paths'] = [None, CLI]
        step().set_up()
        (argv,) = claude['installs']
        assert 'https://claude.ai/install.sh' in ' '.join(argv)
        assert claude['proofs'] == 1

    @pytest.mark.parametrize('ok, found', [(False, CLI), (True, None)], ids=['the installer fails', 'nothing is there after it'])
    def test_an_install_that_leaves_no_claude_code_fails_the_step_with_the_command_to_run(self, claude, ok, found):
        claude.update(paths=[None, found], install_ok=ok)
        with pytest.raises(InstallFailed) as failure:
            step().set_up()
        assert 'claude.ai/install.sh' in ' '.join(failure.value.notes) and claude['proofs'] == 0

    def test_nobody_logged_in_gets_claude_codes_own_login_and_is_asked_about_again(self, claude):
        claude['statuses'] = [LOGGED_OUT, ON_PRO]
        assert step().set_up() == 'Claude Pro'
        assert (claude['logins'], claude['proofs']) == (1, 1)

    def test_a_login_that_did_not_complete_fails_the_step(self, claude):
        claude.update(statuses=[LOGGED_OUT], login_exit=1)
        with pytest.raises(InstallFailed):
            step().set_up()
        assert (claude['logins'], claude['proofs']) == (1, 0)

    def test_without_a_terminal_no_login_is_started(self, claude):
        claude['statuses'] = [LOGGED_OUT]
        with pytest.raises(InstallFailed) as failure:
            step(answers=None).set_up()
        assert claude['logins'] == 0 and 'claude auth login' in ' '.join(failure.value.notes)

    def test_a_login_without_a_subscription_is_said_and_never_replaced(self, claude):
        claude['statuses'] = [ON_A_KEY]
        with pytest.raises(InstallFailed) as failure:
            step().set_up()
        assert 'subscription' in failure.value.reason
        assert (claude['logins'], claude['proofs']) == (0, 0)

    def test_a_status_that_cannot_be_read_is_no_reason_to_log_in(self, claude):
        claude['statuses'] = [AuthStatus(CLI, problem='`claude auth status` timed out after 30s')]
        with pytest.raises(InstallFailed) as failure:
            step().set_up()
        assert 'timed out' in failure.value.reason and claude['logins'] == 0

    def test_a_plan_that_does_not_answer_fails_the_step_with_what_claude_code_said(self, claude):
        claude['proof'] = ClaudeCli.ProofFailed("You've hit your session limit")
        plan = step()
        with pytest.raises(InstallFailed) as failure:
            plan.set_up()
        assert 'session limit' in failure.value.reason and 'verified' not in plan.terminal.said

    def test_the_plan_is_named_as_a_person_reads_it(self):
        assert module.plan_name('max') == 'Claude Max' and module.plan_name('team_premium') == 'Claude Team Premium'


@pytest.mark.unit
def test_the_login_reads_the_terminals_own_device_and_not_dev_tty(tmp_path, monkeypatch):
    """Claude Code watches its stdin through kqueue, which a Mac refuses of /dev/tty: the login
    ended there before it asked anything."""
    device = tmp_path / 'ttys047'
    device.write_text('')
    ran = {}

    def run(argv, stdin=None, env=None):
        ran.update(argv=argv, stdin=stdin.name)
        return type('Done', (), {'returncode': 0})()
    monkeypatch.setattr(module.subprocess, 'run', run)
    plan = step()
    plan.terminal.device = lambda: str(device)
    assert plan.log_in('/opt/homebrew/bin/claude') == 0
    assert ran['stdin'] == str(device) and ran['argv'][:3] == ['/opt/homebrew/bin/claude', 'auth', 'login']
