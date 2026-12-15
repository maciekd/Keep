"""What a new install thinks with: the gate a Mac has to pass for the local model, and the question."""
import re

import pytest

from common import Platform
from common.install import AiChoice as module
from common.install.AiChoice import ANTHROPIC, BEST, CHATGPT_PLAN, CLAUDE_PLAN, LOCAL, MANUAL, OPENAI, AiChoice
from common.install.Terminal import InstallFailed

from .fakes import ScriptedTerminal

A_KEY = {'ANTHROPIC_API_KEY': 'sk-ant-typed-47L'}


@pytest.fixture
def machine(monkeypatch):
    """A Mac that can carry the local model, with Homebrew; a test takes one thing away."""
    def build(system=Platform.MAC, silicon=True, macos=15, memory=32, free=200, downloaded=0, brew='/opt/homebrew/bin/brew',
              claude='/opt/homebrew/bin/claude'):
        monkeypatch.setattr(Platform, 'current', lambda: system)
        monkeypatch.setattr(Platform, 'is_apple_silicon', lambda: silicon)
        monkeypatch.setattr(Platform, 'macos_version', lambda: macos)
        monkeypatch.setattr(Platform, 'memory_gb', lambda: memory)
        monkeypatch.setattr(AiChoice, 'free_gb', staticmethod(lambda: free))
        monkeypatch.setattr(AiChoice, 'runner', lambda self: type('Runner', (), {'downloaded_gb': lambda self: downloaded})())
        monkeypatch.setattr(module.LocalRunner, 'find_brew', lambda: brew)
        monkeypatch.setattr(module.ClaudeCli, 'path', lambda: claude)
    build()
    return build


def choice(answers=None, **env) -> AiChoice:
    return AiChoice(ScriptedTerminal(answers), env)


@pytest.mark.unit
class TestTheGate:
    def test_a_mac_that_meets_every_requirement_misses_nothing(self, machine):
        assert choice().missing() == ''

    @pytest.mark.parametrize('lacking, numbers', [
        ({'macos': 14}, ('14', '15')),
        ({'memory': 16}, ('16', '32')),
        ({'free': 21}, ('21', '30')),
    ], ids=['macOS', 'memory', 'disk'])
    def test_what_is_missing_is_named_with_this_macs_own_number_and_the_one_needed(self, machine, lacking, numbers):
        machine(**lacking)
        said = choice().missing()
        assert all(re.search(rf'\b{number}\b', said) for number in numbers), said

    def test_an_intel_mac_is_told_it_is_the_chip(self, machine):
        machine(silicon=False, memory=64)
        assert 'Intel' in choice().missing()

    def test_a_linux_server_is_told_it_is_a_mac_thing_whatever_it_has(self, machine):
        machine(system=Platform.LINUX, memory=128)
        assert 'Mac' in choice().missing()

    def test_the_first_requirement_missed_is_the_one_named(self, machine):
        machine(memory=16, free=3)
        said = choice().missing()
        assert 'memory' in said and 'disk' not in said

    def test_memory_that_cannot_be_read_is_not_enough(self, machine):
        machine(memory=0)
        assert choice().missing() != ''

    @pytest.mark.parametrize('free, downloaded, needed', [(15, 18, None), (11, 18, '12'), (11, 40, '12'), (25, 3, '27')],
                             ids=['the rest fits', 'the rest does not', 'more than the model is there', 'an interrupted download'])
    def test_what_is_already_downloaded_of_the_model_needs_no_room(self, machine, free, downloaded, needed):
        """A re-run after the download must not be refused for the room the model now takes."""
        machine(free=free, downloaded=downloaded)
        said = choice().missing()
        if needed is None:
            assert said == ''
        else:
            assert re.search(rf'\b{needed}\b', said), said


@pytest.mark.unit
class TestTheQuestion:
    @pytest.mark.parametrize('answers, chosen, asked', [
        ([''], ANTHROPIC, 1), (['1'], ANTHROPIC, 1), (['2'], CLAUDE_PLAN, 1), (['3'], CHATGPT_PLAN, 1), (['4'], ANTHROPIC, 1),
        (['5'], LOCAL, 1), ([' 5 '], LOCAL, 1), (['6'], MANUAL, 1), (['x', '5'], LOCAL, 2), (['x', 'yes', '7'], ANTHROPIC, 3),
        (['²', '5'], LOCAL, 2), (['٣', '5'], LOCAL, 2), (['²', '³', '¹'], ANTHROPIC, 3),
    ], ids=['Enter', '1', '2', '3', '4', '5', '5 with spaces', '6', 'a slip then 5', 'three slips',
            'a superscript then 5', 'a digit of another script then 5', 'three superscripts'])
    def test_the_answer_decides(self, machine, answers, chosen, asked):
        asking = choice(answers + ['5'])      # a fourth question would be answered with the local model
        assert asking.choose() == chosen
        assert len(asking.terminal.prompts) == asked
        assert not asking.explicit

    @pytest.mark.parametrize('lacking', [{'memory': 16}, {'system': Platform.LINUX}], ids=['a small Mac', 'Linux'])
    def test_a_machine_that_cannot_carry_local_ai_is_asked_about_the_rest(self, machine, lacking):
        """Whoever has a plan and no API key is asked on every machine; 6 is no answer there."""
        machine(**lacking)
        asking = choice(['6', '3'])
        assert asking.choose() == CHATGPT_PLAN
        assert len(asking.terminal.prompts) == 2
        assert module.LocalRunner.MODEL_LABEL not in asking.terminal.said

    @pytest.mark.parametrize('lacking, number', [({}, '6'), ({'memory': 16}, '5'), ({'system': Platform.LINUX}, '5')],
                             ids=['a Mac that carries local AI', 'a small Mac', 'Linux'])
    def test_the_custom_setup_is_the_last_option_on_every_machine(self, machine, lacking, number):
        """Whoever writes the model into config.yaml themselves needs no Mac that could carry one."""
        machine(**lacking)
        asking = choice([number])
        assert asking.choose() == MANUAL
        assert len(asking.terminal.prompts) == 1 and not asking.explicit

    @pytest.mark.parametrize('columns', [100, 80, 48], ids=['wide', 'a fresh Terminal window', 'narrow enough to break it'])
    def test_only_the_words_for_the_best_option_stand_undimmed_under_a_name(self, machine, columns):
        asking = choice(['1'])
        terminal = asking.terminal
        terminal._codes = {name: f'<{name}>' for name in terminal._codes}
        terminal.columns = lambda: columns
        asking.choose()
        undimmed = ' '.join(re.sub(r'<dim>.*?<reset>', '', terminal.said).split())
        assert BEST in undimmed
        assert 'hybrid' not in undimmed and 'excellent' not in undimmed and 'config.yaml' not in undimmed

    def test_a_mac_that_cannot_is_told_why_before_it_is_asked(self, machine):
        machine(memory=16)
        asking = choice(['1'])
        asking.choose()
        assert '16' in asking.terminal.said and '32' in asking.terminal.said

    def test_linux_is_told_the_way_to_local_ai(self, machine):
        machine(system=Platform.LINUX)
        asking = choice(['1'])
        asking.choose()
        assert 'ask Keep' in asking.terminal.said

    @pytest.mark.parametrize('answer, either', [('1', False), ('4', True)], ids=['the plan with API credits', 'an API key'])
    def test_only_the_claude_plans_key_is_anthropics_by_its_name(self, machine, answer, either):
        """Option 1 is a key the Claude plan pays for; whoever answers with a key may hold OpenAI's."""
        asking = choice([answer])
        asking.choose()
        assert asking.either_key is either

    @pytest.mark.parametrize('brew, mentioned', [('', True), ('/opt/homebrew/bin/brew', False)], ids=['no Homebrew', 'Homebrew'])
    def test_the_local_option_says_when_it_installs_homebrew(self, machine, brew, mentioned):
        machine(brew=brew)
        asking = choice(['1'])
        asking.choose()
        assert ('Homebrew' in asking.terminal.said) is mentioned

    @pytest.mark.parametrize('claude, mentioned', [(None, True), ('/opt/homebrew/bin/claude', False)],
                             ids=['no Claude Code', 'Claude Code'])
    def test_the_claude_plan_option_says_when_it_installs_claude_code(self, machine, claude, mentioned):
        machine(claude=claude)
        asking = choice(['1'])
        asking.choose()
        assert ('Installs Claude Code' in asking.terminal.said) is mentioned

    def test_no_text_of_the_question_calls_local_private(self, machine):
        """Telemetry is on for every install: the local option promises local AI, not privacy."""
        asking = choice(['5'])
        asking.choose()
        assert 'privat' not in asking.terminal.said.lower()

    def test_no_text_of_the_question_speaks_of_anybodys_terms(self, machine):
        asking = choice(['1'])
        asking.choose()
        assert 'terms' not in asking.terminal.said.lower()

    @pytest.mark.parametrize('columns', [60, 80, 200])
    def test_the_options_fit_the_terminal(self, machine, columns):
        machine(brew='', claude=None)       # every option at its longest
        asking = choice(['1'])
        asking.terminal.columns = lambda: columns
        asking.choose()
        assert max(len(line) for line in asking.terminal.said.splitlines()) <= columns

    @pytest.mark.parametrize('answers, env', [(['5'], A_KEY), (None, {}), (None, {'OPENAI_API_KEY': 'sk-proj-typed-47L'})],
                             ids=['an Anthropic key in the environment', 'no terminal', 'no terminal and an OpenAI key'])
    def test_an_unattended_install_is_asked_nothing_and_runs_on_claude(self, machine, answers, env):
        asking = choice(answers, **env)
        assert asking.choose() == ANTHROPIC
        assert asking.terminal.prompts == []

    def test_an_openai_key_in_the_environment_answers_nothing(self, machine):
        """People export OPENAI_API_KEY for other tools: the question is still asked."""
        asking = choice(['2'], OPENAI_API_KEY='sk-proj-typed-47L')
        assert asking.choose() == CLAUDE_PLAN
        assert len(asking.terminal.prompts) == 1

    def test_asked_again_the_question_offers_what_it_offered(self, machine):
        """`__main__` asks again after a plan's setup failed."""
        machine(memory=16)
        asking = choice(['2', '6', '3'])
        assert asking.choose() == CLAUDE_PLAN
        assert asking.ask() == CHATGPT_PLAN, "6 is no answer where local AI was not on offer"


@pytest.mark.unit
class TestTheVariable:
    """KEEP_AI is a contract with install.sh's header, which documents it to the user."""

    @pytest.mark.parametrize('value', ['local', 'LOCAL', ' local '])
    def test_local_is_chosen_without_asking_even_beside_a_key(self, machine, value):
        asking = choice(['1'], KEEP_AI=value, **A_KEY)
        assert asking.choose() == LOCAL
        assert asking.terminal.prompts == [] and asking.explicit

    @pytest.mark.parametrize('value, chosen, explicit', [
        ('cloud', ANTHROPIC, False), ('anthropic', ANTHROPIC, False), ('openai', OPENAI, False),
        ('claude_plan', CLAUDE_PLAN, True), ('chatgpt_plan', CHATGPT_PLAN, True), (' Claude_Plan ', CLAUDE_PLAN, True),
        ('manual', MANUAL, False),
    ])
    def test_each_backend_is_chosen_by_its_name_without_asking(self, machine, value, chosen, explicit):
        """`cloud` is what the variable called an Anthropic key before the plans. A setup the
        installer does itself is explicit: its failure is then the install's."""
        asking = choice(['5'], KEEP_AI=value, **A_KEY)
        assert asking.choose() == chosen
        assert asking.terminal.prompts == [] and asking.explicit is explicit

    def test_a_plan_by_name_needs_no_mac_that_carries_local_ai(self, machine):
        machine(system=Platform.LINUX)
        assert choice(None, KEEP_AI='chatgpt_plan').choose() == CHATGPT_PLAN

    @pytest.mark.parametrize("env", [{'KEEP_AI': 'cloud'}, A_KEY], ids=["cloud by name", "a key in the environment"])
    def test_an_omlx_whose_settings_cannot_be_read_does_not_stop_an_install_on_claude(self, machine, monkeypatch, env):
        def unreadable(self):
            raise InstallFailed("settings.json cannot be read (JSONDecodeError).")
        monkeypatch.setattr(AiChoice, 'runner', lambda self: type('Runner', (), {'downloaded_gb': unreadable})())
        asking = choice(['5'], **env)
        assert asking.choose() == ANTHROPIC
        assert asking.terminal.prompts == []

    def test_any_other_value_stops_the_install_naming_it(self, machine):
        with pytest.raises(InstallFailed) as failure:
            choice(['5'], KEEP_AI='ollama').choose()
        assert 'KEEP_AI=ollama' in failure.value.reason

    @pytest.mark.parametrize('lacking, said', [({'memory': 16}, '16'), ({'system': Platform.LINUX}, 'Mac'), ({'free': 4}, '4')],
                             ids=['too little memory', 'Linux', 'no room'])
    def test_local_on_a_machine_that_cannot_stops_the_install_with_the_reason(self, machine, lacking, said):
        """Nobody is there to give a key instead: going on with Claude would only fail later."""
        machine(**lacking)
        with pytest.raises(InstallFailed) as failure:
            choice(None, KEEP_AI='local').choose()
        assert said in failure.value.reason


@pytest.mark.unit
class TestWhatTheInstallReportIsTold:
    """`lacks` and `answer`: what `__main__` logs for the install event — one word each, never the
    sentence the user read."""

    @pytest.mark.parametrize('answers, answer', [
        (['1'], 'anthropic_credits'), (['2'], 'claude_plan'), (['3'], 'chatgpt_plan'), (['4'], 'anthropic'),
        (['5'], 'local'), (['6'], 'manual'), (['x', 'y', 'z'], 'anthropic_credits'),
    ], ids=['the plan with API credits', 'a Claude plan', 'a ChatGPT plan', 'no subscription', 'local',
            'a setup of their own', 'no answer in three'])
    def test_the_answer_at_the_question_is_told_apart(self, machine, answers, answer):
        asking = choice(answers)
        asking.choose()
        assert (asking.lacks, asking.answer) == ('', answer)

    @pytest.mark.parametrize('value', ['local', 'cloud', 'claude_plan', 'openai', 'manual'])
    def test_an_answer_from_the_environment_says_so(self, machine, value):
        asking = choice(['3'], KEEP_AI=value)
        asking.choose()
        assert asking.answer == f'env_{value}'

    @pytest.mark.parametrize('lacking, word', [({'memory': 16}, 'memory'), ({'macos': 14}, 'macos'), ({'free': 5}, 'disk'),
                                               ({'silicon': False}, 'apple_silicon'), ({'system': Platform.LINUX}, 'mac')])
    def test_a_machine_that_cannot_names_what_it_lacks_beside_the_answer(self, machine, lacking, word):
        machine(**lacking)
        asking = choice(['3'])
        asking.choose()
        assert (asking.lacks, asking.answer) == (word, 'chatgpt_plan')

    def test_nobody_to_ask_is_not_an_answer(self, machine):
        asking = choice(None)
        asking.choose()
        assert (asking.lacks, asking.answer) == ('', 'not_asked')
