"""The OpenAI key intake of a new install: OpenAI's answers are scripted, the user's typing too."""
from unittest.mock import Mock, patch

import pytest
import requests

from common.install import OpenAIKey as module
from common.install.OpenAIKey import OpenAIKey
from common.install.Terminal import InstallFailed

from .fakes import ScriptedTerminal

REJECTED_BODY = ('{"error":{"message":"Incorrect API key provided: sk-proj-******47L. You can find your API key at '
                 'https://platform.openai.com/account/api-keys.","type":"invalid_request_error","code":"invalid_api_key"}}')
NO_QUOTA_BODY = ('{"error":{"message":"You exceeded your current quota, please check your plan and billing details.",'
                 '"type":"insufficient_quota","param":null,"code":"insufficient_quota"}}')
RATE_LIMIT_BODY = '{"error":{"message":"Rate limit reached for requests.","type":"requests","code":"rate_limit_exceeded"}}'
OK = ('200', '')


class Intake(OpenAIKey):
    """An OpenAIKey whose `post` answers from a script (the last answer repeats) and records the
    keys it was asked about."""

    def __init__(self, answers=None, responses=(OK,), log_path='', **env):
        super().__init__(ScriptedTerminal(answers, log_path=log_path), env)
        self.responses = list(responses)
        self.posted: list[str] = []

    def post(self, key):
        self.posted.append(key)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.mark.unit
class TestObtain:
    def test_the_key_typed_at_the_other_prompt_is_checked_and_not_asked_for_again(self):
        intake = Intake(answers=[])
        assert intake.obtain('sk-proj-typed-47L') == 'sk-proj-typed-47L'
        assert intake.terminal.prompts == [] and intake.posted == ['sk-proj-typed-47L']

    def test_the_environments_key_is_used_without_a_prompt(self):
        intake = Intake(answers=[], OPENAI_API_KEY='sk-proj-env-47L')
        assert intake.obtain() == 'sk-proj-env-47L'
        assert intake.terminal.prompts == [] and 'verified' in intake.terminal.said

    def test_a_key_typed_at_the_other_prompt_wins_over_the_environments(self):
        """The environment's is read for KEEP_AI=openai alone; a key somebody typed is the answer."""
        intake = Intake(answers=[], OPENAI_API_KEY='sk-proj-env-47L')
        assert intake.obtain('sk-proj-typed-47L') == 'sk-proj-typed-47L'

    def test_a_typed_key_is_trimmed_typed_unseen_and_a_malformed_one_never_reaches_openai(self):
        intake = Intake(answers=['bogus', 'sk-ant-wrong-vendor', '  sk-proj-typed-47L  '])
        assert intake.obtain() == 'sk-proj-typed-47L'
        assert len(intake.terminal.prompts) == 3 and all(intake.terminal.secret)
        assert intake.posted == ['sk-proj-typed-47L']
        assert 'Anthropic' in intake.terminal.said, "the other vendor's key is not named as what it is"

    def test_a_rejected_key_is_asked_for_again(self):
        intake = Intake(answers=['sk-proj-second-47L'], responses=[('401', ''), OK])
        assert intake.obtain('sk-proj-first-47L') == 'sk-proj-second-47L'
        assert intake.posted == ['sk-proj-first-47L', 'sk-proj-second-47L']

    def test_three_rejected_keys_stop_the_install(self):
        intake = Intake(answers=['sk-proj-one', 'sk-proj-two', 'sk-proj-three', 'sk-proj-four'], responses=[('401', '')])
        with pytest.raises(InstallFailed):
            intake.obtain()
        assert len(intake.posted) == 3

    def test_enter_pressed_for_ever_ends_the_install(self):
        intake = Intake(answers=[])
        with pytest.raises(InstallFailed):
            intake.obtain()
        assert intake.posted == []

    def test_a_rejected_environment_key_stops_the_install_naming_the_variable(self):
        intake = Intake(responses=[('401', '')], OPENAI_API_KEY='sk-proj-env-47L')
        with pytest.raises(InstallFailed) as failure:
            intake.obtain()
        assert 'OPENAI_API_KEY' in failure.value.reason

    def test_an_environment_key_of_the_other_vendor_stops_the_install_without_a_prompt_or_a_request(self):
        """An unattended install has nobody to ask again: the variable is named and that is the end."""
        intake = Intake(answers=[], OPENAI_API_KEY='sk-ant-api03-env-47L')
        with pytest.raises(InstallFailed) as failure:
            intake.obtain()
        assert 'OPENAI_API_KEY' in failure.value.reason
        assert intake.terminal.prompts == [] and intake.posted == []

    def test_a_key_whose_account_has_no_credit_is_kept_and_said_to_be_so(self):
        intake = Intake(answers=[], responses=[('429', NO_QUOTA_BODY)])
        assert intake.obtain('sk-proj-typed-47L') == 'sk-proj-typed-47L'
        assert 'credit' in intake.terminal.said and 'verified' not in intake.terminal.said

    @pytest.mark.parametrize('response', [('429', RATE_LIMIT_BODY), ('500', ''), ('', '')],
                             ids=['a rate limit', 'a server error', 'no answer'])
    def test_a_key_that_cannot_be_checked_right_now_is_kept_with_a_warning(self, response):
        intake = Intake(answers=[], responses=[response])
        assert intake.obtain('sk-proj-typed-47L') == 'sk-proj-typed-47L'
        assert intake.terminal.prompts == [] and 'verified' not in intake.terminal.said

    def test_the_key_is_not_written_to_the_install_log(self, tmp_path):
        log = tmp_path / 'install.log'
        """Nor the part of it OpenAI repeats when it rejects one."""
        Intake(answers=['sk-proj-second-47L'], responses=[('401', REJECTED_BODY), OK], log_path=str(log)).obtain('sk-proj-typed-47L')
        assert 'HTTP 401' in log.read_text() and 'sk-proj' not in log.read_text()


@pytest.mark.unit
class TestTheCheck:
    def test_it_is_a_billed_request_carrying_the_key_as_a_bearer(self):
        """Contract with OpenAI's Responses API."""
        with patch.object(module.requests, 'post', return_value=Mock(status_code=200, text='{}')) as post:
            assert OpenAIKey(ScriptedTerminal([]), {}).post('sk-proj-typed-47L') == ('200', '{}')
        (url,), sent = post.call_args
        assert url == 'https://api.openai.com/v1/responses'
        assert sent['headers']['Authorization'] == 'Bearer sk-proj-typed-47L'
        assert sent['json']['store'] is False and sent['json']['max_output_tokens'] >= 16

    def test_no_answer_is_no_status_and_no_exception(self):
        with patch.object(module.requests, 'post', side_effect=requests.ConnectionError('no route')):
            assert OpenAIKey(ScriptedTerminal([]), {}).post('sk-proj-typed-47L') == ('', '')
