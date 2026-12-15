import importlib
import inspect

from assistant.commands.formats.CommandFormats import CommandFormats
from common.ConfigManager import config
from common.DevelopmentConfig import COMMAND_FORMAT_ENV, command_format_env
from common.logging import error, info


def create_llm(llm_class_name: str, model: str | None = None, prompt_cache: bool | None = None,
               command_format: str | None = None, speed: str | None = None):
    """Create an LLM instance by class name (e.g. 'OllamaLLM') with optional model override,
    wrapped in a VaultLLM so secrets never reach the provider (a pass-through when the
    vault is disabled or empty).

    prompt_cache is forwarded only to LLMs whose constructor accepts it (e.g. ClaudeLLM);
    other backends silently ignore it. command_format — a format name, `keep` / `qwen` /
    `dsml` / `invoke` (see command_format_override) — makes the instance's `command_format()` return that
    class instead of the backend's own; None leaves the backend's choice. speed — `fast`, see
    speed_override — reaches a backend that has a fast mode (ClaudeLLM); any other runs as it does
    and says so in the log.
    """
    from .VaultLLM import VaultLLM  # lazy: VaultLLM imports from this package
    try:
        module = importlib.import_module(f".{llm_class_name}", package="assistant.llm")
    except ModuleNotFoundError:
        raise ValueError(f"Unknown LLM class '{llm_class_name}' — no file assistant/llm/{llm_class_name}.py found")
    cls = getattr(module, llm_class_name)
    kwargs = {}
    if model:
        kwargs['model'] = model
    parameters = inspect.signature(cls.__init__).parameters
    if prompt_cache is not None and 'prompt_cache' in parameters:
        kwargs['prompt_cache'] = prompt_cache
    if speed and 'speed' in parameters:
        kwargs['speed'] = speed
    elif speed:
        _log_speed_once(f"{llm_class_name} has no fast mode — speed: {speed} is ignored")
    llm = cls(**kwargs)
    if command_format:
        fmt = CommandFormats.by_name(command_format)
        if fmt is None:
            raise ValueError(f"Unknown command format '{command_format}' — one of {', '.join(CommandFormats.BY_NAME)}")
        llm.use_command_format(fmt)
    return VaultLLM(llm)


# Defaults used when the `ai.<tier>` config block is absent — these mirror the
# cloud setup the production server expects, so it runs correctly with no `ai:`
# config at all. The model default is only inherited when the configured class
# also matches the default class (so e.g. `llm: OllamaLLM` won't pick up a Claude model).
# NOTE that if you use the same model for several tiers the kv-cache will work nicely,
# otherwise it will break.
_TIER_DEFAULTS = {
    'fast': ('ClaudeLLM', 'claude-opus-5-5'),  # used when user is speaking (voice to voice); the same model as smart, so the two share one prompt cache
    'smart': ('ClaudeLLM', 'claude-opus-5-5'),  # used when user is chatting with the AI (over Telegram for example), want the best possible AI here
    'vision': ('ClaudeLLM', 'claude-opus-5-5'),  # used when image processing is needed, overrides smart/fast in that case
    'video': ('GeminiLLM', 'gemini-3.8-flash'),  # describes videos (iMessage/Telegram/email); must be an LLM with native video input — Claude has none
    'autonomous_action': ('ClaudeLLM', 'claude-opus-5-5'),  # used for the heartbeat/autonomous actions
    'memory_curator': ('ClaudeLLM', 'claude-fable-5-2'),  # memory curation: nightly, or more often while the bank is being built up
    'cache_auditor': ('ClaudeLLM', 'claude-sonnet-5-5'),  # decides whether a reply may be replayed from the response cache; on Claude so every install has its key — without one the auditor is off and unaudited replies are replayed
    'photo_indexing': ('ClaudeLLM', 'claude-sonnet-5-5'),  # describes each new Apple Photos still as the feed sees it (one call each, a few a day); a Claude model takes stills only — the clips go to the `video` tier's backend
    'photo_backfill': ('ClaudeLLM', 'claude-haiku-5-5'),  # the backlog: thousands of stills on a first run, the sweep behind the cursor, a bulk run — nobody waits for it, so the cheapest model that describes well
    'code_quality': ('ClaudeLLM', 'claude-fable-5-2'),  # model for the Claude Code CLI runs (CodeQualityMaintainer.build_model: a Fable or an Opus model, a smaller one is replaced by Opus); only the model is used, the class is always the `claude` CLI
}


def _preset(chat: tuple[str, str], stills: tuple[str, str], backlog: tuple[str, str]) -> dict:
    """A cloud backend's tiers: `chat` for what a person or the house waits on and for the
    curation, `stills` for a picture in a chat, a new photo and the cache audit, `backlog` for
    the photo backfill. Video and the Claude Code runs stay what `_TIER_DEFAULTS` says."""
    return {**{tier: chat for tier in ('fast', 'smart', 'autonomous_action', 'memory_curator')},
            **{tier: stills for tier in ('vision', 'photo_indexing', 'cache_auditor')},
            'photo_backfill': backlog}


# What the root `cloud_backend` key puts in the place of `_TIER_DEFAULTS` (docs/plans/SUBSCRIPTIONS_PLAN.md):
# `anthropic` is the table above. A plan route has no Fable — a Pro plan has none, and Claude
# Code bills it to usage credits without asking — so its Claude Code runs are Opus's too.
CLOUD_BACKENDS = {
    'anthropic': {},
    'claude_plan': {**_preset(('ClaudeCodeLLM', 'claude-opus-5-5'), ('ClaudeCodeLLM', 'claude-sonnet-5-5'),
                              ('ClaudeCodeLLM', 'claude-haiku-5-5')),
                    'code_quality': ('ClaudeLLM', 'claude-opus-5-5')},
    'openai': _preset(('OpenAIResponsesLLM', 'gpt-6.3-astra'), ('OpenAIResponsesLLM', 'gpt-6.1-terra'),
                      ('OpenAIResponsesLLM', 'gpt-6-luna')),
    'chatgpt_plan': _preset(('ChatGPTPlanLLM', 'gpt-6.3-astra'), ('ChatGPTPlanLLM', 'gpt-6.1-terra'),
                            ('ChatGPTPlanLLM', 'gpt-6-luna')),
}
# The backends whose requests draw on a subscription's limits instead of being billed.
PLAN_BACKENDS = ('claude_plan', 'chatgpt_plan')
_cloud_backend_warned: set[str] = set()


def cloud_backend() -> str:
    """The cloud setup the root `cloud_backend` key names: `anthropic` (the default — an API key,
    today's tiers), `claude_plan` (a Claude plan's login through Claude Code), `openai` (an OpenAI
    API key) or `chatgpt_plan` (a ChatGPT plan's login). A name none of them has is logged once
    and means `anthropic`, so a typo costs the switch, not the start."""
    value = str(config.get('cloud_backend', 'anthropic') or '').strip().lower() or 'anthropic'
    if value in CLOUD_BACKENDS:
        return value
    if value not in _cloud_backend_warned:
        _cloud_backend_warned.add(value)
        error(f"cloud_backend: '{value}' is not a cloud backend ({', '.join(CLOUD_BACKENDS)}) — the Anthropic tiers stay")
    return 'anthropic'


def plan_backend() -> str | None:
    """The plan route the tiers run on — `claude_plan` or `chatgpt_plan` — or None on an API key
    or a local backend: whether there are limits to show and to give way to."""
    backend = cloud_backend()
    return backend if backend in PLAN_BACKENDS and not local_only_mode() else None


def extra_usage_allowed() -> bool:
    """Whether the Claude plan route may draw on paid usage credits: `claude_plan.extra_usage: allow`."""
    return str(config.get('claude_plan.extra_usage', '') or '').strip().lower() == 'allow'


# The Claude families a plan carries only through usage credits, billed without a question.
PAID_ON_PLAN_FAMILIES = ('fable', 'mythos')


def paid_on_plan(model) -> bool:
    """Whether *model* on the Claude plan route would be billed to usage credits the owner has not
    allowed: a Fable or Mythos model while `claude_plan.extra_usage` is not `allow`."""
    return (cloud_backend() == 'claude_plan' and not extra_usage_allowed()
            and any(family in str(model or '').lower() for family in PAID_ON_PLAN_FAMILIES))


def plan_model_refusal(key: str, value: str) -> str | None:
    """Why *value* is not written at *key*: a tier's model on the Claude plan route that the plan
    pays for in usage credits, while `claude_plan.extra_usage` does not allow them. None for
    every other key, value and setup."""
    parts = key.split('.')
    if len(parts) != 3 or parts[0] != 'ai' or parts[2] != 'model' or not paid_on_plan(value):
        return None
    if parts[1] != 'code_quality' and _configured_llm(parts[1])[0] != 'ClaudeCodeLLM':
        return None
    return (f"'{value}' is not taken for {key}: on a Claude plan that model is billed to usage credits. "
            "claude_plan.extra_usage: allow lifts this.")


def tier_default(tier: str) -> tuple[str, str | None]:
    """The (class, model) a tier runs on with no `ai.<tier>` block: the `cloud_backend`'s
    preset, else `_TIER_DEFAULTS`."""
    preset = CLOUD_BACKENDS[cloud_backend()]
    return preset.get(tier) or _TIER_DEFAULTS.get(tier, ('OllamaLLM', None))


def content_blocks_contain_images(content) -> bool:
    """True if content is a content-block list holding at least one image block."""
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "image" for b in content
    )


def messages_contain_images(messages: list[dict]) -> bool:
    """True if any message's content is a content-block list holding an image block."""
    return any(content_blocks_contain_images(m.get("content")) for m in messages)


# Tiers `local_backend` leaves alone: code_quality is the `claude` CLI, not an API backend.
_LOCAL_ONLY_EXEMPT = {'code_quality'}
_local_only_logged: set[str] = set()
# The root `local_backend` key names a local server by its config section; each is one LLM class.
LOCAL_BACKENDS = {'ollama': 'OllamaLLM', 'ds4': 'Ds4LLM', 'openai': 'OpenAICompatibleLLM'}
_local_backend_warned: set[str] = set()


def local_only_class() -> str | None:
    """The backend the root `local_backend` key routes every tier to: 'OllamaLLM' for `ollama`,
    'Ds4LLM' for `ds4`, 'OpenAICompatibleLLM' for `openai` (any OpenAI-compatible server — oMLX,
    llama.cpp), None for `none` (the default; `off`, false and empty mean the same — a
    bare `off` is YAML's false). A name no local backend has is logged once and means off, so a
    typo costs the switch, not the start."""
    value = config.get('local_backend', 'none')
    if isinstance(value, bool):
        value = 'ollama' if value else 'none'
    value = str(value or '').strip().lower()
    if value in ('', 'off', 'false', 'none'):
        return None
    if value in LOCAL_BACKENDS:
        return LOCAL_BACKENDS[value]
    if value not in _local_backend_warned:
        _local_backend_warned.add(value)
        error(f"local_backend: '{value}' is not a local backend ({', '.join(LOCAL_BACKENDS)}) — the cloud tiers stay")
    return None


def local_only_mode() -> bool:
    """True when `local_backend` routes every tier to one local backend (see local_only_class)."""
    return local_only_class() is not None


def parse_llm_config(tier: str) -> tuple[str, str | None]:
    """Parse config for an LLM tier (e.g. 'fast', 'smart', 'cache_auditor'). Returns (class_name, model_or_None).

    A tier without an `ai.<tier>` block runs on what the root `cloud_backend` key names for it
    (see `cloud_backend`). With `local_backend` set every tier (except code_quality) runs on the one local backend it
    names — `ollama`, `ds4` or `openai` — regardless of its `ai.<tier>` block or cloud default: a tier already on that backend keeps its configured model, any other
    tier falls back to the backend's default model — a cloud model name means nothing there."""
    llm, model = _configured_llm(tier)
    local = local_only_class()
    if tier not in _LOCAL_ONLY_EXEMPT and local is not None:
        if llm != local:
            if tier not in _local_only_logged:
                _local_only_logged.add(tier)
                info(f"local_backend: tier '{tier}' runs on {local} instead of {llm}"
                     f"{f' ({model})' if model else ''}")
            return local, None
        return llm, model
    return llm, model


def command_format_override(tier: str) -> str | None:
    """The command format the `ai.<tier>` block names with `command_format:` — `keep`, `qwen`, `qwen4`,
    `dsml` or `invoke`, for an Ollama model that is not a Qwen or to try a syntax —, None when the block
    leaves it to the LLM class. The FLOXY_COMMAND_FORMAT environment variable names one for every
    tier over the blocks (the prompt test runner's --format). A name no format has is logged and
    ignored, so a typo costs the override, not the start."""
    return _command_format_choice(tier)[0]


def command_format_chooser(tier: str) -> str | None:
    """Who named the format `command_format_override(tier)` returns, for the log — the environment
    variable or the tier's config block —, None when neither did."""
    return _command_format_choice(tier)[1]


_env_formats_refused: set[str] = set()   # the bad FLOXY_COMMAND_FORMAT names logged, once each, not once per tier


def _command_format_choice(tier: str) -> tuple[str | None, str | None]:
    if name := command_format_env():
        fmt = CommandFormats.by_name(name)
        if fmt is not None:
            return fmt.name, f"the {COMMAND_FORMAT_ENV} environment variable"
        if name not in _env_formats_refused:
            _env_formats_refused.add(name)
            error(f"{COMMAND_FORMAT_ENV}: no format called '{name}' (one of {', '.join(CommandFormats.BY_NAME)}); "
                  f"the config and the LLM classes decide")
    cfg = _tier_block(tier)
    name = cfg.get('command_format') if isinstance(cfg, dict) else None
    if name is None:
        return None, None
    fmt = CommandFormats.by_name(name)
    if fmt is None:
        error(f"ai.{tier}.command_format: no format called '{name}' (one of "
              f"{', '.join(CommandFormats.BY_NAME)}); the LLM class's own format stands")
        return None, None
    return fmt.name, f"the ai.{tier} command_format override"


_speed_logged: set[str] = set()   # the handler pool builds its LLMs once per handler: say it once


def _log_speed_once(message: str):
    if message not in _speed_logged:
        _speed_logged.add(message)
        info(message)


def speed_override(tier: str) -> str | None:
    """'fast' when the `ai.<tier>` block says `speed: fast` — Anthropic's fast mode: the same model
    answering up to 2.5x faster at twice the price —, else None. No key and `standard` are the
    ordinary speed, so nothing is fast unless a block asks for it; any other value is logged and
    ignored, so a typo costs the speed, not the start."""
    cfg = _tier_block(tier)
    value = cfg.get('speed') if isinstance(cfg, dict) else None
    if value is None:
        return None
    speed = str(value).strip().lower()
    if speed == 'fast':
        return speed
    if speed != 'standard':
        _log_speed_once(f"ai.{tier}.speed: '{value}' is neither fast nor standard — the tier runs at the ordinary speed")
    return None


def _tier_block(tier: str):
    """The `ai.<tier>` config value as written — a dict, a class name string — or None."""
    try:
        return config.get(f'ai.{tier}')
    except KeyError:
        return None


def _configured_llm(tier: str) -> tuple[str, str | None]:
    """The (class, model) the `ai.<tier>` block names, or the tier's cloud default."""
    default_class, default_model = tier_default(tier)
    cfg = _tier_block(tier)
    if cfg is None:
        return default_class, default_model
    if isinstance(cfg, str):
        return cfg, None
    llm = cfg.get('llm', default_class)
    model = cfg.get('model')
    if model is None and llm == default_class:
        model = default_model
    return llm, model


def tier_api_key_name(tier: str) -> str | None:
    """The api_keys.… entry the LLM configured for *tier* reads, or None when that backend
    needs no key (Ollama). Builds the LLM without initializing it, so it costs nothing and
    works before the key exists — this is how an integration running on a tier (Photos on
    `photo_indexing`) names the key it needs instead of hardcoding a provider."""
    name, model = parse_llm_config(tier)
    key = create_llm(name, model).api_key_name()
    return key
