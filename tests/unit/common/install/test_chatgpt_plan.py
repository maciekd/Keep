"""The ChatGPT plan step of a new install, over a sign-in that is scripted: nothing reaches OpenAI."""
import pytest

from common import ChatGPTLogin
from common.ChatGPTLogin import DeviceCode, LoginError, NotSignedIn
from common.install.ChatGPTPlan import PROOF_MODEL, ChatGPTPlan
from common.install.Terminal import InstallFailed

from .fakes import ScriptedTerminal

CODE = DeviceCode('KEEP-47LX', 'deviceauth_test_0000', 5.0, 1_800_000_000.0)


@pytest.fixture
def openai(monkeypatch):
    """The sign-in as the step meets it: `signed_in` whether a login is kept, `begin` and `wait`
    what those raise (None: they succeed, and the login is then kept), `proofs` what each proof
    request raises in turn (None: answered); `began`, `waited` and `proved` record what ran."""
    state = {'signed_in': False, 'plan': 'plus', 'begin': None, 'wait': None, 'proofs': [], 'began': 0, 'waited': [],
             'proved': []}

    def begin():
        state['began'] += 1
        if state['begin']:
            raise state['begin']
        return CODE

    def wait(code, **_):
        state['waited'].append(code)
        if state['wait']:
            raise state['wait']
        state['signed_in'] = True

    def prove(model):
        state['proved'].append(model)
        outcome = state['proofs'].pop(0) if state['proofs'] else None
        if outcome:
            raise outcome
    monkeypatch.setattr(ChatGPTLogin, 'signed_in', lambda: state['signed_in'])
    monkeypatch.setattr(ChatGPTLogin, 'plan', lambda: state['plan'])
    monkeypatch.setattr(ChatGPTLogin, 'begin', begin)
    monkeypatch.setattr(ChatGPTLogin, 'wait', wait)
    monkeypatch.setattr(ChatGPTLogin, 'prove', prove)
    return state


def step(answers=()) -> ChatGPTPlan:
    return ChatGPTPlan(ScriptedTerminal(None if answers is None else list(answers)), {})


@pytest.mark.unit
class TestSetUp:
    def test_the_code_and_the_address_are_shown_and_the_sign_in_waited_for_then_proven(self, openai):
        plan = step()
        assert plan.set_up() == 'ChatGPT Plus'
        assert CODE.user_code in plan.terminal.said and CODE.url in plan.terminal.said
        assert openai['waited'] == [CODE] and openai['proved'] == [PROOF_MODEL]
        assert 'ChatGPT Plus plan verified' in plan.terminal.said

    def test_it_asks_nothing_at_the_terminal_so_it_runs_without_one(self, openai):
        """The code is typed at OpenAI's page, on any device."""
        plan = step(answers=None)
        assert plan.set_up() == 'ChatGPT Plus'
        assert plan.terminal.prompts == []

    def test_a_sign_in_that_is_kept_is_used_as_it_is(self, openai):
        openai['signed_in'] = True
        plan = step()
        plan.set_up()
        assert openai['began'] == 0 and openai['proved'] == [PROOF_MODEL]
        assert CODE.url not in plan.terminal.said

    def test_a_kept_sign_in_openai_no_longer_takes_is_replaced(self, openai):
        openai.update(signed_in=True, proofs=[NotSignedIn('the ChatGPT sign-in is no longer valid')])
        plan = step()
        assert plan.set_up() == 'ChatGPT Plus'
        assert openai['began'] == 1 and len(openai['proved']) == 2

    @pytest.mark.parametrize('stage, failure', [('begin', LoginError("OpenAI's sign-in could not be reached (ConnectionError)")),
                                               ('wait', LoginError('the code expired before it was entered'))],
                             ids=['no code to show', 'the code expires'])
    def test_a_sign_in_that_does_not_complete_fails_the_step_saying_why(self, openai, stage, failure):
        openai[stage] = failure
        with pytest.raises(InstallFailed) as failure_seen:
            step().set_up()
        assert str(failure) in failure_seen.value.reason and openai['proved'] == []

    def test_a_plan_that_does_not_answer_fails_the_step_with_what_chatgpt_said(self, openai):
        openai['proofs'] = [LoginError('ChatGPT refused the test request (HTTP 429: usage_limit_reached)')]
        plan = step()
        with pytest.raises(InstallFailed) as failure:
            plan.set_up()
        assert 'usage_limit_reached' in failure.value.reason and 'verified' not in plan.terminal.said

    def test_a_new_sign_in_that_does_not_hold_fails_the_step(self, openai):
        openai['proofs'] = [NotSignedIn('the ChatGPT sign-in is no longer valid')]
        with pytest.raises(InstallFailed):
            step().set_up()
        assert openai['began'] == 1, "a second code is not asked for"

    def test_a_login_that_names_no_plan_is_verified_as_chatgpt(self, openai):
        openai['plan'] = None
        assert step().set_up() == 'ChatGPT'
