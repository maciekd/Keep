import sys
import types

import pytest
from unittest.mock import patch

import assistant.llm as llm
from assistant.llm import create_llm, parse_llm_config, command_format_override, command_format_chooser, speed_override
from assistant.llm.VaultLLM import VaultLLM
from common.vault.Vault import Vault


# ===========================================================================
# parse_llm_config — picks the LLM class/model for a tier from config,
# falling back to the cloud defaults that production relies on.
#
# The branching here guards a real near-miss bug (see commit "default to cloud
# LLMs when no `ai` config block is present"): without it, merging the local-AI
# branch would silently switch prod off Gemini+Claude and onto local Ollama.
# ===========================================================================

class TestParseLLMConfig:
    def _patch_config(self, tier_value, local_only='none'):
        """Patch assistant.llm.config.get: every ai.<tier> lookup yields tier_value (or raises it),
        local_backend yields local_only, anything else its default."""
        def get(key, default=None):
            if key == 'local_backend':
                return local_only
            if key.startswith('ai.'):
                if isinstance(tier_value, Exception):
                    raise tier_value
                return tier_value
            return default
        p = patch('assistant.llm.config.get', side_effect=get)
        return p, p.start()

    def test_string_value_yields_class_with_no_model(self):
        p, _ = self._patch_config('OllamaLLM')
        try:
            assert parse_llm_config('fast') == ('OllamaLLM', None)
        finally:
            p.stop()

    def test_dict_does_not_inherit_default_model_for_different_class(self):
        # The crucial guard: an explicit Ollama backend must NOT pick up Claude's
        # default model.
        p, _ = self._patch_config({'llm': 'OllamaLLM'})
        try:
            assert parse_llm_config('smart') == ('OllamaLLM', None)
        finally:
            p.stop()

    def test_dict_explicit_model_is_used(self):
        p, _ = self._patch_config({'llm': 'OllamaLLM', 'model': 'gemma4:26b'})
        try:
            assert parse_llm_config('smart') == ('OllamaLLM', 'gemma4:26b')
        finally:
            p.stop()

    def test_unknown_tier_falls_back_to_ollama(self):
        p, _ = self._patch_config(KeyError("ai.bogus"))
        try:
            assert parse_llm_config('bogus') == ('OllamaLLM', None)
        finally:
            p.stop()

    def test_local_only_routes_cloud_default_tier_to_ollama_without_its_model(self):
        # No ai block at all: the cloud default (a Claude/Gemini model name) must not leak to Ollama.
        p, _ = self._patch_config(None, local_only='ollama')
        try:
            for tier in ('fast', 'smart', 'vision', 'video', 'photo_indexing', 'photo_backfill', 'memory_curator'):
                assert parse_llm_config(tier) == ('OllamaLLM', None)
        finally:
            p.stop()

    def test_local_only_overrides_an_explicit_cloud_tier(self):
        p, _ = self._patch_config({'llm': 'GeminiLLM', 'model': 'gemini-3.8-flash'}, local_only='ollama')
        try:
            assert parse_llm_config('video') == ('OllamaLLM', None)
        finally:
            p.stop()

    def test_local_only_keeps_the_model_of_a_tier_already_on_ollama(self):
        p, _ = self._patch_config({'llm': 'OllamaLLM', 'model': 'qwen3.8:4b'}, local_only='ollama')
        try:
            assert parse_llm_config('cache_auditor') == ('OllamaLLM', 'qwen3.8:4b')
        finally:
            p.stop()

    def test_local_only_leaves_code_quality_alone(self):
        # The nightly Claude Code CLI runs cannot move to Ollama; only its model is read.
        p, _ = self._patch_config({'model': 'claude-sonnet-5-5'}, local_only='ollama')
        try:
            assert parse_llm_config('code_quality') == ('ClaudeLLM', 'claude-sonnet-5-5')
        finally:
            p.stop()

    def test_local_only_off_leaves_cloud_tiers_untouched(self):
        p, _ = self._patch_config({'llm': 'GeminiLLM', 'model': 'gemini-3.8-flash'}, local_only='none')
        try:
            assert parse_llm_config('video') == ('GeminiLLM', 'gemini-3.8-flash')
        finally:
            p.stop()


# ===========================================================================
# cloud_backend — the root key that names the cloud setup of the whole install:
# an API key (Anthropic's by default, OpenAI's) or a subscription's login.
# ===========================================================================

CHAT_TIERS = ('fast', 'smart', 'autonomous_action', 'memory_curator')
STILL_TIERS = ('vision', 'photo_indexing', 'cache_auditor')


@pytest.fixture
def setup():
    """`setup(cloud_backend=…, local_backend=…, **{'ai.smart': …, 'claude_plan.extra_usage': …})`
    makes that the config the llm package reads; a key not named is as if absent."""
    patches = []

    def configure(**values):
        def get(key, *default):
            if key in values:
                return values[key]
            if key.startswith('ai.'):
                raise KeyError(key)
            return default[0] if default else None
        patches.append(patch('assistant.llm.config.get', side_effect=get))
        patches[-1].start()
    yield configure
    for p in patches:
        p.stop()


class TestCloudBackend:
    def test_no_key_is_the_anthropic_setup(self, setup):
        setup()
        assert llm.cloud_backend() == 'anthropic'
        assert parse_llm_config('smart')[0] == 'ClaudeLLM' and llm.plan_backend() is None

    @pytest.mark.parametrize("written", ["Claude_Plan", " claude_plan "])
    def test_the_key_is_read_whatever_its_case_and_padding(self, setup, written):
        setup(cloud_backend=written)
        assert llm.cloud_backend() == 'claude_plan'

    @pytest.mark.parametrize("written", ["cluade_plan", "", None, False])
    def test_a_name_no_backend_has_and_an_empty_key_mean_anthropic(self, setup, written):
        """A typo costs the switch, not the start."""
        setup(cloud_backend=written)
        assert parse_llm_config('smart') == ('ClaudeLLM', 'claude-opus-5-6')

    def test_a_typo_is_logged_once_not_once_per_tier(self, setup):
        setup(cloud_backend="chatgtp_plan")
        llm._cloud_backend_warned.discard("chatgtp_plan")
        with patch('assistant.llm.error') as log:
            for tier in CHAT_TIERS:
                parse_llm_config(tier)
        assert log.call_count == 1 and "chatgtp_plan" in log.call_args.args[0]

    @pytest.mark.parametrize("backend, cls", [('claude_plan', 'ClaudeCodeLLM'), ('openai', 'OpenAIResponsesLLM'),
                                              ('chatgpt_plan', 'ChatGPTPlanLLM')])
    def test_a_backend_moves_every_tier_but_video_to_its_class(self, setup, backend, cls):
        setup(cloud_backend=backend)
        for tier in CHAT_TIERS + STILL_TIERS + ('photo_backfill',):
            assert parse_llm_config(tier)[0] == cls, tier
        assert parse_llm_config('video') == ('GeminiLLM', 'gemini-3.8-flash')

    @pytest.mark.parametrize("backend", ['claude_plan', 'openai', 'chatgpt_plan'])
    def test_chat_and_the_checks_share_one_model_so_they_share_one_prompt_cache(self, setup, backend):
        setup(cloud_backend=backend)
        assert len({parse_llm_config(tier) for tier in ('fast', 'smart', 'autonomous_action')}) == 1

    def test_no_tier_of_the_claude_plan_runs_a_model_the_plan_bills_to_usage_credits(self, setup):
        """A Pro plan has no Fable, and Claude Code bills it to the credits without asking —
        the Claude Code runs included, which keep the API class and take the model alone."""
        setup(cloud_backend='claude_plan')
        for tier in llm._TIER_DEFAULTS:
            model = parse_llm_config(tier)[1]
            assert not any(family in model for family in llm.PAID_ON_PLAN_FAMILIES), tier
        assert parse_llm_config('code_quality') == ('ClaudeLLM', 'claude-opus-5-6')

    def test_a_tier_block_still_wins_over_the_backend(self, setup):
        setup(cloud_backend='claude_plan', **{'ai.smart': {'llm': 'GeminiLLM', 'model': 'gemini-3.8-flash'}})
        assert parse_llm_config('smart') == ('GeminiLLM', 'gemini-3.8-flash')
        assert parse_llm_config('fast')[0] == 'ClaudeCodeLLM'

    def test_a_block_naming_the_backends_class_without_a_model_gets_the_backends_model(self, setup):
        setup(cloud_backend='chatgpt_plan', **{'ai.smart': {'llm': 'ChatGPTPlanLLM'}})
        assert parse_llm_config('smart') == parse_llm_config('fast')

    def test_a_block_naming_the_old_class_does_not_inherit_the_backends_model(self, setup):
        """A GPT model name means nothing to the Anthropic API."""
        setup(cloud_backend='openai', **{'ai.smart': {'llm': 'ClaudeLLM'}})
        assert parse_llm_config('smart') == ('ClaudeLLM', None)

    @pytest.mark.parametrize("backend", ['claude_plan', 'openai', 'chatgpt_plan'])
    def test_local_backend_still_wins_over_the_cloud_backend(self, setup, backend):
        setup(cloud_backend=backend, local_backend='ollama')
        for tier in CHAT_TIERS + STILL_TIERS:
            assert parse_llm_config(tier) == ('OllamaLLM', None)


class TestPlanBackend:
    @pytest.mark.parametrize("backend, plan", [('claude_plan', 'claude_plan'), ('chatgpt_plan', 'chatgpt_plan'),
                                               ('openai', None), ('anthropic', None)])
    def test_only_a_subscription_login_is_a_plan(self, setup, backend, plan):
        setup(cloud_backend=backend)
        assert llm.plan_backend() == plan

    def test_an_install_on_a_local_model_draws_on_no_plan(self, setup):
        """The key may be left from before the switch: nothing is sent to the plan, so there are
        no limits to show or to give way to."""
        setup(cloud_backend='claude_plan', local_backend='ds4')
        assert llm.plan_backend() is None


class TestPaidOnPlan:
    @pytest.mark.parametrize("model", ["claude-fable-5-2", "claude-mythos-5-2", "Fable"])
    def test_a_fable_or_mythos_model_on_the_claude_plan_is_paid_in_usage_credits(self, setup, model):
        setup(cloud_backend='claude_plan')
        assert llm.paid_on_plan(model)

    def test_with_extra_usage_allowed_the_owner_has_said_yes_to_it(self, setup):
        setup(cloud_backend='claude_plan', **{'claude_plan.extra_usage': 'allow'})
        assert not llm.paid_on_plan("claude-fable-5-2")

    @pytest.mark.parametrize("model", ["claude-opus-5-5", "opus", "claude-haiku-5-5", None, ""])
    def test_a_model_the_plan_carries_is_not(self, setup, model):
        setup(cloud_backend='claude_plan')
        assert not llm.paid_on_plan(model)

    @pytest.mark.parametrize("backend", ['anthropic', 'openai', 'chatgpt_plan'])
    def test_on_any_other_backend_fable_is_billed_as_it_always_was(self, setup, backend):
        setup(cloud_backend=backend)
        assert not llm.paid_on_plan("claude-fable-5-2")


class TestPlanModelRefusal:
    def test_a_fable_model_for_a_tier_on_the_claude_plan_is_refused_and_the_way_out_named(self, setup):
        setup(cloud_backend='claude_plan')
        refusal = llm.plan_model_refusal('ai.smart.model', 'claude-fable-5-2')
        assert refusal and 'claude_plan.extra_usage' in refusal

    @pytest.mark.parametrize("allow", ["allow", "Allow "])
    def test_with_extra_usage_allowed_it_is_taken(self, setup, allow):
        setup(cloud_backend='claude_plan', **{'claude_plan.extra_usage': allow})
        assert llm.extra_usage_allowed()
        assert llm.plan_model_refusal('ai.smart.model', 'claude-fable-5-2') is None

    @pytest.mark.parametrize("value", [None, "", "off", "allowed", True])
    def test_anything_but_allow_leaves_extra_usage_off(self, setup, value):
        setup(cloud_backend='claude_plan', **{'claude_plan.extra_usage': value})
        assert not llm.extra_usage_allowed()

    @pytest.mark.parametrize("key, value", [('ai.smart.model', 'claude-opus-5-5'), ('ai.smart.llm', 'claude-fable-5-2'),
                                            ('ai.smart.model.x', 'claude-fable-5-2'), ('owner_name', 'Fable'),
                                            ('ai.smart.model', None)])
    def test_another_key_or_a_model_the_plan_carries_is_let_through(self, setup, key, value):
        setup(cloud_backend='claude_plan')
        assert llm.plan_model_refusal(key, value) is None

    @pytest.mark.parametrize("backend", ['anthropic', 'openai', 'chatgpt_plan'])
    def test_on_any_other_backend_fable_is_an_ordinary_model(self, setup, backend):
        setup(cloud_backend=backend)
        assert llm.plan_model_refusal('ai.smart.model', 'claude-fable-5-2') is None

    def test_a_tier_moved_to_the_api_key_may_name_fable(self, setup):
        """Its block names the API class: that tier is billed to the key, not to the plan."""
        setup(cloud_backend='claude_plan', **{'ai.memory_curator': {'llm': 'ClaudeLLM'}})
        assert llm.plan_model_refusal('ai.memory_curator.model', 'claude-fable-5-2') is None
        assert llm.plan_model_refusal('ai.smart.model', 'claude-fable-5-2')

    def test_the_claude_code_runs_are_on_the_plans_login_whatever_their_class(self, setup):
        setup(cloud_backend='claude_plan')
        assert llm.plan_model_refusal('ai.code_quality.model', 'claude-fable-5-2')


# ===========================================================================
# create_llm — instantiates an LLM by class name, forwarding model and (only
# when accepted) prompt_cache, and wraps the result in a VaultLLM. We inject a
# fake module so the test exercises the factory's kwargs/introspection logic
# without constructing real backends (which need API keys).
# ===========================================================================

class _FakeLLMWithCache:
    def __init__(self, model='default-model', prompt_cache=True):
        self.model = model
        self.prompt_cache = prompt_cache


class _FakeLLMNoCache:
    def __init__(self, model='default-model'):
        self.model = model


class TestCreateLLM:
    @pytest.fixture(autouse=True)
    def fresh_vault_singleton(self):
        # VaultLLM reads Vault.get_instance(); never let one test's singleton leak into another.
        Vault.reset_instance()
        yield
        Vault.reset_instance()

    def _inject(self, class_name, cls):
        """Register a fake assistant.llm.<class_name> module exposing cls."""
        module = types.ModuleType(f"assistant.llm.{class_name}")
        setattr(module, class_name, cls)
        sys.modules[f"assistant.llm.{class_name}"] = module
        return module

    def test_model_override_forwarded(self):
        self._inject("_FakeLLMNoCache", _FakeLLMNoCache)
        try:
            inst = create_llm("_FakeLLMNoCache", model="my-model")
            assert inst.model == "my-model"
        finally:
            del sys.modules["assistant.llm._FakeLLMNoCache"]

    def test_no_model_uses_constructor_default(self):
        self._inject("_FakeLLMNoCache", _FakeLLMNoCache)
        try:
            inst = create_llm("_FakeLLMNoCache")
            assert inst.model == "default-model"
        finally:
            del sys.modules["assistant.llm._FakeLLMNoCache"]

    def test_prompt_cache_forwarded_when_accepted(self):
        self._inject("_FakeLLMWithCache", _FakeLLMWithCache)
        try:
            inst = create_llm("_FakeLLMWithCache", prompt_cache=False)
            assert inst.prompt_cache is False
        finally:
            del sys.modules["assistant.llm._FakeLLMWithCache"]

    def test_prompt_cache_ignored_when_not_accepted(self):
        # Must not raise even though the constructor has no prompt_cache param.
        self._inject("_FakeLLMNoCache", _FakeLLMNoCache)
        try:
            inst = create_llm("_FakeLLMNoCache", prompt_cache=True)
            assert isinstance(inst.llm, _FakeLLMNoCache)
        finally:
            del sys.modules["assistant.llm._FakeLLMNoCache"]

    def test_result_is_a_vault_llm_around_the_backend(self):
        # Every LLM the system builds goes through the vault boundary (VAULT_PLAN §3.6);
        # the backend itself is reachable as .llm, and its attributes pass through.
        self._inject("_FakeLLMWithCache", _FakeLLMWithCache)
        try:
            inst = create_llm("_FakeLLMWithCache", model="my-model", prompt_cache=True)
            assert isinstance(inst, VaultLLM)
            assert isinstance(inst.llm, _FakeLLMWithCache)
            assert inst.model == "my-model" and inst.prompt_cache is True
        finally:
            del sys.modules["assistant.llm._FakeLLMWithCache"]


# ===========================================================================
# command_format — a tier's `ai.<tier>.command_format` key overrides the syntax the
# LLM class would write commands in; the plan's check is an Ollama tier pointed at
# `keep` and back.
# ===========================================================================

class TestCommandFormatOverride:
    def _patch_config(self, tier_value):
        def get(key, default=None):
            if key == 'local_backend':
                return 'none'
            if key.startswith('ai.'):
                return tier_value
            return default
        return patch('assistant.llm.config.get', side_effect=get)

    def _smart_llm(self, tier_value):
        with self._patch_config(tier_value):
            name, model = parse_llm_config('smart')
            return create_llm(name, model, command_format=command_format_override('smart'))

    def test_an_ollama_tier_pointed_at_keep_and_back(self):
        from assistant.commands.formats.KeepFormat import KeepFormat
        from assistant.commands.formats.QwenFormat import QwenFormat
        assert self._smart_llm({'llm': 'OllamaLLM'}).command_format() is QwenFormat
        assert self._smart_llm({'llm': 'OllamaLLM', 'command_format': 'keep'}).command_format() is KeepFormat
        assert self._smart_llm({'llm': 'OllamaLLM'}).command_format() is QwenFormat

    def test_the_override_names_any_of_the_formats_whatever_the_class(self):
        from assistant.commands.formats.CommandFormats import CommandFormats
        for name in ("keep", "qwen", "dsml", "invoke", " Qwen "):
            with self._patch_config({'llm': 'OllamaLLM', 'command_format': name}):
                assert command_format_override('smart') == name.strip().lower()
            assert create_llm("OllamaLLM", command_format=name).command_format() is CommandFormats.by_name(name)

    def test_no_key_leaves_the_class_its_choice(self):
        with self._patch_config({'llm': 'OllamaLLM', 'model': 'gemma4:26b'}):
            assert command_format_override('smart') is None
        with self._patch_config('OllamaLLM'):
            assert command_format_override('smart') is None
        with self._patch_config(None):
            assert command_format_override('smart') is None

    def test_the_environment_variable_names_the_format_for_every_tier_over_the_config(self, monkeypatch):
        monkeypatch.setenv("FLOXY_COMMAND_FORMAT", " DSML ")
        with self._patch_config({'llm': 'OllamaLLM', 'command_format': 'keep'}):
            assert command_format_override('smart') == 'dsml'
            assert 'FLOXY_COMMAND_FORMAT' in command_format_chooser('smart')
        with self._patch_config('ClaudeLLM'):
            assert command_format_override('fast') == 'dsml'

    def test_an_unknown_environment_name_is_logged_and_the_config_key_stands(self, monkeypatch):
        monkeypatch.setenv("FLOXY_COMMAND_FORMAT", "xml")
        with self._patch_config({'llm': 'OllamaLLM', 'command_format': 'keep'}), \
                patch('assistant.llm.error') as logged:
            assert command_format_override('smart') == 'keep'
            assert 'ai.smart' in command_format_chooser('smart')
            assert logged.call_count == 1 and 'FLOXY_COMMAND_FORMAT' in logged.call_args[0][0]

    def test_a_blank_environment_variable_counts_as_unset(self, monkeypatch):
        monkeypatch.setenv("FLOXY_COMMAND_FORMAT", "  ")
        with self._patch_config({'llm': 'OllamaLLM'}):
            assert command_format_override('smart') is None
            assert command_format_chooser('smart') is None

    def test_an_unknown_name_is_logged_and_ignored_by_the_reader_but_refused_by_the_factory(self):
        with self._patch_config({'llm': 'OllamaLLM', 'command_format': 'xml'}), \
                patch('assistant.llm.error') as logged:
            assert command_format_override('smart') is None
            assert logged.call_count == 1 and 'ai.smart' in logged.call_args[0][0]
        self._inject("_FakeLLMNoCache", _FakeLLMNoCache)
        try:
            with pytest.raises(ValueError):
                create_llm("_FakeLLMNoCache", command_format="xml")
        finally:
            del sys.modules["assistant.llm._FakeLLMNoCache"]

    def _inject(self, class_name, cls):
        module = types.ModuleType(f"assistant.llm.{class_name}")
        setattr(module, class_name, cls)
        sys.modules[f"assistant.llm.{class_name}"] = module
        return module


# ===========================================================================
# speed — `speed: fast` in a tier's block is Anthropic's fast mode, at twice
# the price: nothing runs fast unless a block asks for it, and a tier that
# cannot (another model, another backend) runs as it did instead of failing.
# ===========================================================================

class TestTierSpeed:
    def _tier_llm(self, tier_value):
        def get(key, default=None):
            if key == 'local_backend':
                return 'none'
            if key.startswith('ai.'):
                return tier_value
            return default
        with patch('assistant.llm.config.get', side_effect=get):
            name, model = parse_llm_config('smart')
            return create_llm(name, model, speed=speed_override('smart'))

    def test_a_tier_without_the_key_is_not_fast(self):
        assert self._tier_llm({'llm': 'ClaudeLLM', 'model': 'claude-opus-5-5'}).speed is None
        assert self._tier_llm('ClaudeLLM').speed is None
        assert self._tier_llm(None).speed is None

    def test_speed_fast_reaches_a_model_that_has_fast_mode(self):
        for model in ('claude-opus-5-5', 'claude-fable-5-2'):
            for value in ('fast', ' Fast '):
                assert self._tier_llm({'llm': 'ClaudeLLM', 'model': model, 'speed': value}).speed == 'fast'

    def test_standard_and_a_typo_are_the_ordinary_speed(self):
        for value in ('standard', 'turbo', True, 2):
            assert self._tier_llm({'llm': 'ClaudeLLM', 'model': 'claude-opus-5-5', 'speed': value}).speed is None

    def test_a_model_without_fast_mode_runs_at_the_ordinary_speed(self):
        for model in ('claude-opus-5-6', 'claude-sonnet-5-6', 'claude-haiku-5-5', 'claude-fable-5-1'):
            assert self._tier_llm({'llm': 'ClaudeLLM', 'model': model, 'speed': 'fast'}).speed is None

    def test_a_backend_without_fast_mode_is_built_all_the_same(self):
        llm = self._tier_llm({'llm': 'OllamaLLM', 'model': 'gemma4:26b', 'speed': 'fast'})
        assert llm.model == 'gemma4:26b'
