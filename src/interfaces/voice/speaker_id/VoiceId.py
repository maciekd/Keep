"""Whether the server recognises who is speaking, and the one way to the models that do it.

`voice_id.enabled` (on unless the config says otherwise) is the switch for both halves: the
`SpeakerIdentifier` that names the speaker of a sample — the app's (`/identify_voice`) or a
local microphone's — and the nightly `VoiceDiscovery` (`voice_id.discovery`). torch and
SpeechBrain are loaded only when there is a use for them: at start while `voice_id/` holds a
voice to recognise, otherwise by the first discovery run. An install nobody speaks to never
loads them."""
import threading
from typing import Optional

from common.ConfigManager import ConfigManager
from common.logging import error, info, trace
from interfaces.voice.speaker_id.SpeakerIdentifier import SpeakerIdentifier

CONFIG_KEY = "voice_id"

_load_lock = threading.Lock()


def _flag(name: str) -> bool:
    section = ConfigManager.get_instance().get(CONFIG_KEY, {})
    return bool(section.get(name, True)) if isinstance(section, dict) else True


def enabled() -> bool:
    """`voice_id.enabled` of config.yaml, on unless the key says otherwise."""
    return _flag("enabled")


def discovery_enabled() -> bool:
    """Whether the nightly discovery runs: voice id on and `voice_id.discovery` not turned off."""
    return enabled() and _flag("discovery")


def identifier() -> Optional[SpeakerIdentifier]:
    """The identifier when its models are loaded; None while voice id is off or nothing has
    loaded them yet. Never loads: this is what a request asks."""
    return SpeakerIdentifier.get_instance() if enabled() else None


def load() -> Optional[SpeakerIdentifier]:
    """The identifier, its models loaded by this call when nobody loaded them before (seconds:
    torch, the SpeechBrain model, every enrolled sample). None while voice id is off."""
    if not enabled():
        trace("Voice id is off (voice_id.enabled): no speaker models loaded")
        return None
    with _load_lock:
        loaded = SpeakerIdentifier.get_instance()
        if loaded is None:
            info("Voice id: loading the speaker models")
            loaded = SpeakerIdentifier.create_instance()
        return loaded


def start() -> None:
    """Load the models in the background when there is a voice to recognise."""
    if not enabled():
        info("Voice id is off (voice_id.enabled): nobody is recognised by voice")
        return
    if not SpeakerIdentifier.has_voices():
        info(f"Voice id: no voice in {SpeakerIdentifier.VOICE_ID_DIR.name}/ to recognise yet — "
             f"the speaker models load with the first discovery run")
        return

    def run():
        try:
            load()
        except Exception as e:
            error(f"Voice id: the speaker models did not load: {type(e).__name__}: {e}", e)

    threading.Thread(target=run, name="SpeakerIdInit", daemon=True).start()
