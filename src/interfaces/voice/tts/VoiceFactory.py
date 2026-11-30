from common.ConfigManager import config
from common.Language import language_code
from common.logging import info, trace
from .CachedVoiceSynthesizer import CachedVoiceSynthesizer
from .CartesiaSonicVoiceSynthesizer import CartesiaSonicVoiceSynthesizer
from .Chirp3VoiceSynthesizer import Chirp3VoiceSynthesizer
from .ElevenLabsVoiceSynthesizer import ElevenLabsVoiceSynthesizer
from .FishAudioVoiceSynthesizer import FishAudioVoiceSynthesizer
from .FishLocalVoiceSynthesizer import FishLocalVoiceSynthesizer
from .GeminiVoiceSynthesizer import GeminiVoiceSynthesizer
from .GrokVoiceSynthesizer import GrokVoiceSynthesizer
from .SupertonicVoiceSynthesizer import SupertonicVoiceSynthesizer
from .VoiceSynthesizer import VoiceSynthesizer

# Every TTS engine, in the order a request tries them: the first one that is enabled in
# `enabled_integrations` and has its config keys speaks. ElevenLabs is on by default, so a
# voice install with only its key speaks through it; the others are opt-in alternatives. Of the
# two local ones Fish Local stands first: while its model is not ready, Supertonic speaks.
ENGINES: list[type] = [
    ElevenLabsVoiceSynthesizer,
    GeminiVoiceSynthesizer,
    Chirp3VoiceSynthesizer,
    CartesiaSonicVoiceSynthesizer,
    FishAudioVoiceSynthesizer,
    GrokVoiceSynthesizer,
    FishLocalVoiceSynthesizer,
    SupertonicVoiceSynthesizer,
]

# A language that prefers one engine over the default order: Swedish was tuned on Gemini.
PREFERRED: dict[str, type] = {'sv': GeminiVoiceSynthesizer}


def engine_order(lang: str | None) -> list[type]:
    """The engines to try for a request language, the language's preferred one first."""
    preferred = PREFERRED.get(language_code(lang))
    return ([preferred] if preferred else []) + [cls for cls in ENGINES if cls is not preferred]


DISABLED, NOT_READY, UNCONFIGURED = "disabled", "not ready", "not configured"


def _able(cls) -> tuple[VoiceSynthesizer | None, str, str]:
    """A fresh instance of the engine when it can speak now; else None, which of the three
    stands in its way and the words for the log. A disabled or not-ready engine is judged on
    the class alone and never constructed."""
    if not cls.enabled(config):
        return None, DISABLED, "disabled"
    if not cls.ready():
        return None, NOT_READY, f"not ready ({cls.not_ready_reason()})"
    impl = cls()
    missing = impl.missing_config_keys()
    if missing:
        return None, UNCONFIGURED, f"missing {', '.join(missing)}"
    return impl, "", ""


def silent_reason() -> str:
    """Why no reply can be spoken, in words for the person about to talk to Keep; "" while an
    engine can speak. It names the first engine that is on — the one whose key or finished
    download would give Keep its voice."""
    held = None
    for cls in engine_order(None):
        impl, why_not, detail = _able(cls)
        if impl is not None:
            trace(f"Voice can speak: {cls.config_name()}")
            return ""
        if held is None and why_not != DISABLED:
            held = (cls, why_not, detail)
    if held is None:
        info("No TTS engine is enabled: voice has nothing to speak through")
        return "No voice is turned on. Ask Keep to help you set one up."
    cls, why_not, detail = held
    engine = cls.config_name().removesuffix(" TTS")
    info(f"No TTS engine can speak: {cls.config_name()} {detail}")
    if why_not == NOT_READY:
        return f"{engine} is not ready yet."
    return f"Ask Keep to help you set up {engine}."


def create_voice(lang: str | None) -> VoiceSynthesizer | None:
    """Build the TTS synthesizer for a request language: the first engine in engine_order
    that is enabled, ready and configured, behind the on-disk CachedVoiceSynthesizer. None when
    no engine can speak — the request then runs text-only, which DialogManager handles.

    Every call returns a fresh instance. The backends are cheap to construct (they connect
    lazily on the first start()), and callers own the lifetime: DialogManager keeps one per
    language for as long as it lives (so the ElevenLabs websocket stays warm across the
    turns of one dialog) and closes them on kill, exactly as it did when it built the pair
    itself. Sharing an instance across dialogs would let one request's kill close the
    websocket under the next one's synthesis."""
    code = language_code(lang)
    skipped = []
    for cls in engine_order(lang):
        impl, _, detail = _able(cls)
        if impl is None:
            skipped.append(f"{cls.config_name()} {detail}")
            continue
        trace(f"Voice for lang={lang} ({code}): {type(impl).__name__}"
             + (f" (skipped: {'; '.join(skipped)})" if skipped else ""))
        return CachedVoiceSynthesizer(impl)
    info(f"No TTS engine can speak lang={lang} ({code}), the reply is text-only: {'; '.join(skipped)}")
    return None
