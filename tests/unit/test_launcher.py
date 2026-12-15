"""floxy_ai_server.build(): every server runs the speech interface (what the phone app's voice
needs), and with the voice interface disabled it imports nothing of the server's own microphones
and speakers and loads no model."""
import logging
from contextlib import contextmanager
import pathlib
import sys
from unittest.mock import Mock, patch

import pytest

from common.ConfigManager import config

# The server's own audio (the voice interface and what it alone imports) and the model libraries
# no start may load: spaCy and torch wait for a spoken request or an enrolled voice.
SERVER_AUDIO_PREFIXES = ("interfaces.voice.VoiceInterface", "interfaces.voice.server_audio",
                         "interfaces.voice.microphones.local_outposts.LocalOutpost",
                         "interfaces.voice.microphones.local_outposts.bootstrap",
                         "interfaces.voice.microphones.local_outposts.WhisperWorker",
                         "sounddevice", "torch", "speechbrain", "mlx_whisper", "silero_vad", "spacy")


def _server_audio_modules():
    return sorted(m for m in sys.modules if m.startswith(SERVER_AUDIO_PREFIXES))



@pytest.fixture
def telegram_only_config():
    real_get = config.get
    overrides = {
        'interfaces.voice.enabled': False,
        'interfaces.console.enabled': False,
        'interfaces.telegram.enabled': True,
        'interfaces.app.enabled': False,
        'telegram_bot.bot_token': 'test-token',
    }
    # The IntegrationMonitor reads a ConfigManager of its own, which would answer with the install's config.yaml, and
    # an earlier test may have left one: a fresh monitor over the patched config.
    with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))), \
         patch('assistant.integration.IntegrationMonitor.ConfigManager', return_value=config), \
         patch('assistant.integration.IntegrationMonitor.IntegrationMonitor._instance', None):
        yield


@contextmanager
def _quiet_speech():
    """The speech interface's start without the machine; yields the stand-in for `VoiceId.start`.
    What it hands the assistant's classes is put back when the test is over."""
    with patch('interfaces.voice.speaker_id.VoiceId.start') as voice_id_start, \
         patch('interfaces.voice.speaker_id.VoiceDiscovery.VoiceDiscovery.start'), \
         patch('interfaces.voice.SpeechInterface.SpeechInterface._register_tts_integrations'), \
         patch('assistant.commands.Commands.Commands.false_positive_reporter', None), \
         patch('assistant.commands.DebugCommands.DebugCommands.voice_discovery', None):
        yield voice_id_start


@pytest.fixture
def quiet_heavy_startup():
    """Everything that would talk to the world: LLM pre-heat, integrations, agents, the bot,
    both history markers (they would otherwise land in the suite's database), the first-run
    files (the memory stub and first_run.json would land in the developer's checkout), and the
    launchd agent of the developer's account, which build() brings to the `watchdog` key. The
    speech interface, which every build starts, keeps its routes and factories and loses what
    reaches the machine: the speaker models, the nightly discovery over the real recordings and
    the TTS engines' registration (tested in interfaces/voice/test_speech_interface.py). No LLM
    backend is built either — the CacheAuditor is stubbed whole and the handlers' DialogManagers
    get a fake per tier: the fast tier is Gemini by default and importing its client is ~0.3 s,
    paid by the first test on each worker that built one."""
    with patch('floxy_ai_server._register_llm_pre_heat'), \
         patch('assistant.DialogManager.create_llm', side_effect=lambda *a, **k: Mock(model="fake-model")), \
         patch('floxy_ai_server._post_startup_message'), \
         patch('assistant.MemoryFile.seed', return_value=False), \
         patch('assistant.FirstRun.begin_if_fresh'), \
         patch('assistant.FirstRun.Pipeline') as pipeline, \
         patch('common.StartupTracker.StartupTracker.record_shutdown'), \
         patch('common.Watchdog.sync'), \
         patch('assistant.integration.bootstrap.discover_integrations', return_value=Mock()) as monitor, \
         patch('assistant.integration.bootstrap.start_feeds'), \
         patch('assistant.agents.CacheAuditor.CacheAuditor'), \
         patch('assistant.agents.CodeQualityMaintainer.CodeQualityMaintainer.start'), \
         patch('assistant.agents.AutonomousActionManager.AutonomousActionManager.get_instance') as autonomous, \
         patch('assistant.prompt.PromptSectionGenerator.PromptSectionGenerator.start'), \
         patch('interfaces.telegram.TelegramTransport.TelegramTransport.start') as bot_start, \
         _quiet_speech() as voice_id_start, \
         patch('common.TempMonitor.TempMonitor.check_installed'):
        yield {"monitor": monitor, "bot_start": bot_start, "autonomous": autonomous, "pipeline": pipeline,
               "voice_id_start": voice_id_start}


@pytest.mark.unit
class TestTelegramOnlyBoot:
    def test_nothing_of_the_servers_own_audio_is_imported(self, telegram_only_config, quiet_heavy_startup):
        # Other tests in the session may already have imported the voice stack; only
        # modules that appear *during* build() count.
        before = set(_server_audio_modules())
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            new_modules = sorted(set(_server_audio_modules()) - before)
            assert not new_modules, f"a boot without the voice interface imported: {new_modules}"
            assert [i.name for i in server.interfaces] == ["http", "speech", "telegram"]
            assert server.http.deps.server_sound is False, "no speakers of the server's own are running"
            hub = quiet_heavy_startup["bot_start"].call_args[0][0]
            assert hub.assistant is server.assistant
            assert server.interface("telegram").transport in hub.transports
            quiet_heavy_startup["monitor"].return_value.start.assert_called_once()
        finally:
            server.stop()

    def test_handlers_can_speak_to_a_phone_and_have_no_server_speakers(self, telegram_only_config, quiet_heavy_startup):
        """The speech interface wires every handler — TTS, the turn gate, the app's overlay — and
        /stream votes and publishes through the same objects. The playback is the voice interface's."""
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            speech = server.interface("speech")
            handler = server.assistant._handler_factory()
            assert handler.playback is None
            assert handler.voice_factory is not None
            assert handler.turn_gate.speech_analyzer is speech.speech_analyzer
            assert handler.text_stream is speech.text_stream is server.http.deps.text_stream
            assert server.http.deps.microphone_routes is speech.microphone_routes is not None
            quiet_heavy_startup["voice_id_start"].assert_called_once()
        finally:
            server.stop()

    def test_the_voice_flag_on_a_mac_starts_the_servers_own_audio_after_speech(self, quiet_heavy_startup, on_a_mac):
        """`interfaces.voice.enabled` is a contract with config.yaml. The voice interface is
        built over the running speech interface, and from then on a server_sound request plays."""
        import floxy_ai_server
        import interfaces.voice.VoiceInterface as voice_module
        built = []

        class FakeVoice(voice_module.VoiceInterface):
            def __init__(self, port, speech, running_as_testsuite=False):
                built.append((port, speech, running_as_testsuite))
                self.outpost_server = Mock()

            def start(self, assistant, app):
                pass

            def stop(self):
                pass

        real_get = config.get
        overrides = {'interfaces.voice.enabled': True, 'interfaces.console.enabled': False,
                     'interfaces.telegram.enabled': False, 'interfaces.app.enabled': False}
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))), \
                patch.object(voice_module, "VoiceInterface", FakeVoice):
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert [i.name for i in server.interfaces] == ["http", "speech", "voice"]
            assert built == [(8999, server.interface("speech"), False)]
            assert server.http.deps.server_sound is True
        finally:
            server.stop()

    def test_the_voice_flag_on_linux_starts_no_voice_interface(self, quiet_heavy_startup, monkeypatch):
        """The server's own microphones need a Mac: the flag left on starts nothing there, and
        the speech interface — the phone app's voice — runs all the same."""
        from common import Platform
        import floxy_ai_server
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        real_get = config.get
        overrides = {'interfaces.voice.enabled': True, 'interfaces.console.enabled': False,
                     'interfaces.telegram.enabled': False, 'interfaces.app.enabled': False}
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))):
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert [i.name for i in server.interfaces] == ["http", "speech"]
            assert server.http.deps.server_sound is False
        finally:
            server.stop()

    def test_build_installs_the_log_masker_from_the_vault(self, telegram_only_config, quiet_heavy_startup):
        import common.logging as logging_mod
        import floxy_ai_server
        old = logging_mod._masker
        logging_mod.set_log_masker(None)
        with patch("common.vault.Redactor.Redactor.mask", side_effect=lambda text: text.replace("hunter2", "<held>")):
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
            try:
                assert logging_mod.masked_for_log("the password is hunter2") == "the password is <held>"
            finally:
                server.stop()
                logging_mod._masker = old

    def test_the_log_masker_hides_what_a_browse_act_types_even_when_no_vault_holds_it(self, telegram_only_config,
                                                                                    quiet_heavy_startup):
        import common.logging as logging_mod
        import floxy_ai_server
        old = logging_mod._masker
        logging_mod.set_log_masker(None)
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            line = logging_mod.masked_for_log("Running command: browse_act(56=12/29; 57=737)")
            assert "12/29" not in line and "737" not in line, "a card's expiry and code are too short for the vault"
            assert "56=" in line and "57=" in line
        finally:
            server.stop()
            logging_mod._masker = old

    def test_build_installs_the_system_note_history_and_the_suite_detaches_it(self, telegram_only_config, quiet_heavy_startup):
        # The autouse fixture drops it again afterwards; without that, an integration test's
        # system_note() on the same worker would write into this history.
        from assistant import SystemNote
        from common.FloxyDatabase import FloxyDatabase
        import floxy_ai_server
        assert SystemNote.history() is None
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert SystemNote.history() is server.assistant.prompt_manager.message_history
            assert FloxyDatabase.get_instance().db_path != "floxy.db"
        finally:
            server.stop()

    def test_health_route_answers_without_voice(self, telegram_only_config, quiet_heavy_startup):
        import asyncio
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            async def probe():
                r = await server.http.app.test_client().get("/health")
                return r.status_code, await r.get_json()
            from assistant.commands.formats.CommandFormats import CommandFormats
            from common import Version
            assert asyncio.run(probe()) == (200, {"status": "ok", "version": Version.detail(),
                                                  "command_format": CommandFormats.active().name})
        finally:
            server.stop()


@pytest.mark.unit
class TestDisabledSonosIsLeftAlone:
    def test_build_does_not_build_the_sonos_integration(self, telegram_only_config, quiet_heavy_startup):
        # Only the IntegrationMonitor builds it (mocked away here, as on an install where
        # Sonos is disabled): built at startup it discovers speakers on its own.
        from integrations.sonos.SonosIntegration import SonosIntegration
        SonosIntegration.reset_instance()
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert SonosIntegration.peek_instance() is None
        finally:
            server.stop()


@pytest.mark.unit
class TestCrashTraces:
    def test_traces_go_to_the_real_stderr_not_the_logging_wrapper(self):
        # faulthandler needs a file descriptor; sys.stderr is a StderrLogger once _parse_args ran.
        import floxy_ai_server
        with patch.object(sys, 'stderr', Mock(spec=[])), patch('floxy_ai_server.faulthandler') as fh:
            floxy_ai_server._enable_crash_traces()
        assert fh.enable.call_args.kwargs["file"] is sys.__stderr__
        assert fh.enable.call_args.kwargs["all_threads"] is True

    def test_a_process_without_stderr_starts_anyway(self):
        import floxy_ai_server
        with patch.object(sys, '__stderr__', None), patch('floxy_ai_server.faulthandler') as fh:
            floxy_ai_server._enable_crash_traces()
        fh.enable.assert_not_called()


@pytest.mark.unit
class TestInterfaceFlags:
    def test_voice_is_off_unless_the_config_says_so(self, quiet_heavy_startup):
        real_get = config.get
        overrides = {'interfaces.console.enabled': False, 'interfaces.telegram.enabled': False,
                     'interfaces.app.enabled': False}
        # No interfaces.voice key at all: the default decides.
        with patch.object(config, 'get', side_effect=lambda key, default=None:
                          overrides.get(key, default if key == 'interfaces.voice.enabled' else real_get(key, default))):
            import floxy_ai_server
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert [i.name for i in server.interfaces] == ["http", "speech"]
        finally:
            server.stop()
        from interfaces.Interface import Interface
        from interfaces.http.HttpInterface import HttpInterface
        assert Interface.enabled_by_default is True and HttpInterface.enabled_by_default is True
        from common import ConfigStore
        assert ConfigStore.INTERFACE_ENABLED_BY_DEFAULT == {"voice": False, "imessage": False}

    def test_every_interface_flag_is_honoured(self, quiet_heavy_startup):
        real_get = config.get
        overrides = {'interfaces.voice.enabled': False, 'interfaces.console.enabled': False,
                     'interfaces.telegram.enabled': False, 'interfaces.app.enabled': False}
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))):
            import floxy_ai_server
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert [i.name for i in server.interfaces] == ["http", "speech"], "http and speech have no flag"
            quiet_heavy_startup["bot_start"].assert_not_called()
        finally:
            server.stop()

    def test_the_app_chat_is_on_the_hub_unless_the_config_says_otherwise(self, quiet_heavy_startup):
        from interfaces.chat.ChatHub import ChatHub
        real_get = config.get
        overrides = {'interfaces.voice.enabled': False, 'interfaces.console.enabled': False,
                     'interfaces.telegram.enabled': False}
        # No interfaces.app key at all: the default decides.
        with patch.object(config, 'get', side_effect=lambda key, default=None:
                          overrides.get(key, default if key == 'interfaces.app.enabled' else real_get(key, default))):
            import floxy_ai_server
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert [i.name for i in server.interfaces] == ["http", "speech", "app"]
            assert server.interface("app").transport in ChatHub.get_instance().transports
        finally:
            server.stop()

    def test_the_imessage_chat_is_built_only_when_its_flag_is_on(self, quiet_heavy_startup):
        """Off by default: an install that never set the flag starts no poll of a Messages account."""
        from assistant.integration.IntegrationMonitor import IntegrationMonitor
        real_get = config.get
        overrides = {'interfaces.voice.enabled': False, 'interfaces.console.enabled': False,
                     'interfaces.telegram.enabled': False, 'interfaces.app.enabled': False,
                     'interfaces.imessage.enabled': True,
                     'imessage_chat.owners': [], 'imessage_chat.guests': [], 'imessage_chat.bots': []}
        import floxy_ai_server
        from interfaces.imessage.IMessageTransport import IMessageTransport
        IntegrationMonitor.reset_instance()
        IntegrationMonitor.get_instance()._config_manager = config     # the monitor reads the file itself otherwise
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))):
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
            try:
                assert [i.name for i in server.interfaces] == ["http", "speech", "imessage"]
                transport = server.interface("imessage").transport
                assert isinstance(transport, IMessageTransport)
                assert transport._thread is None, "nobody is on its lists: it must not poll"
            finally:
                server.stop()
                IMessageTransport.reset_instance()
                IntegrationMonitor.reset_instance()

    def test_telegram_starts_on_the_flag_alone_the_token_comes_later(self):
        """Without a token the interface still starts: the bot is listed as not configured
        and restart_integration("Telegram") brings it up once config_request stored one."""
        from interfaces.telegram.TelegramInterface import TelegramInterface
        real_get = config.get
        overrides = {'interfaces.telegram.enabled': True, 'telegram_bot.bot_token': ''}
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))):
            assert TelegramInterface.enabled(config) is True
        overrides['interfaces.telegram.enabled'] = False
        with patch.object(config, 'get', side_effect=lambda key, default=None: overrides.get(key, real_get(key, default))):
            assert TelegramInterface.enabled(config) is False

    def test_testsuite_mode_skips_the_chat_interfaces(self):
        """The prompt suite's servers answer /stream alone: no Telegram bot, and no console,
        whose TUI server would make every worker race for the one TUI port."""
        import floxy_ai_server
        assert floxy_ai_server._enabled("telegram", running_as_testsuite=True) is False
        assert floxy_ai_server._enabled("console", running_as_testsuite=True) is False
        assert floxy_ai_server._enabled("http", running_as_testsuite=True) is True
        assert floxy_ai_server._enabled("speech", running_as_testsuite=True) is True, "the suite's /stream votes and speaks"
        with patch.object(config, 'get', side_effect=lambda key, default=None: default):
            assert floxy_ai_server._enabled("console", running_as_testsuite=False) is True


@pytest.mark.unit
class TestTestsuiteDatabase:
    def test_a_testsuite_server_gets_a_fresh_database_of_its_own_per_port(self, tmp_path):
        """The prompt suite's servers run from the developer's checkout, so without this their
        dialog would land in the live floxy.db and show up in the live console's history at its
        next reload. Each server (one per port) gets an empty file of its own under cache/, and
        a file a previous run of the same port left is not reused — a test's history must not
        depend on the previous run's."""
        from common.FloxyDatabase import FloxyDatabase
        import floxy_ai_server
        cache = tmp_path / "cache"
        cache.mkdir()
        stale = {port: cache / f"testsuite-{port}.db" for port in (8801, 8802)}
        for path in stale.values():
            path.write_bytes(b"last run's dialog")
        live_path = FloxyDatabase.DB_PATH
        try:
            with patch("common.Paths.CACHE_DIR", cache):
                floxy_ai_server._isolate_database(8801)
                first = FloxyDatabase.DB_PATH
                floxy_ai_server._isolate_database(8802)
                second = FloxyDatabase.DB_PATH
        finally:
            FloxyDatabase.DB_PATH = live_path
        assert first != second and first != live_path
        assert all(pathlib.Path(p).parent == cache for p in (first, second))
        assert not stale[8801].exists() and not stale[8802].exists()

    def test_the_cache_folder_is_created_when_missing(self, tmp_path):
        """A fresh checkout has no cache/ yet; the isolation must not fail the server's start
        on it. The database opens the file itself later, so only the folder is needed here."""
        from common.FloxyDatabase import FloxyDatabase
        import floxy_ai_server
        cache = tmp_path / "cache"
        live_path = FloxyDatabase.DB_PATH
        try:
            with patch("common.Paths.CACHE_DIR", cache):
                floxy_ai_server._isolate_database(8803)
                chosen = pathlib.Path(FloxyDatabase.DB_PATH)
        finally:
            FloxyDatabase.DB_PATH = live_path
        assert cache.is_dir() and chosen.parent == cache


@pytest.mark.unit
class TestStop:
    def test_stop_ends_everything_build_started(self, telegram_only_config, quiet_heavy_startup):
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        assistant = server.assistant
        try:
            assistant.start()  # main() does this once it serves
            assert assistant._replenish_thread.is_alive()
        finally:
            server.stop()
        assert assistant._stop_event.is_set() and assistant._replenish_thread is None
        assert assistant.pooled_handlers() == 0
        quiet_heavy_startup["autonomous"].return_value.stop.assert_called_once()
        server.stop()  # idempotent
        quiet_heavy_startup["autonomous"].return_value.stop.assert_called_once()

    def test_a_failing_assistant_stop_still_shuts_logging_down(self, telegram_only_config, quiet_heavy_startup):
        # assistant.stop() now fans out to the prompt manager's section threads; one of them
        # raising must not cost the shutdown lines at the tail of floxy.out.
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        real_assistant = server.assistant
        server.assistant = Mock(stop=Mock(side_effect=RuntimeError("prompt manager wedged")))
        try:
            with patch("common.logging.shutdown_logging") as shutdown:
                server.stop()
        finally:
            real_assistant.stop()
        server.assistant.stop.assert_called_once()
        shutdown.assert_called_once()


@pytest.mark.unit
class TestConfigCheck:
    def test_missing_required_keys_stop_the_start_with_the_fix_spelled_out(self):
        import floxy_ai_server
        with patch.object(config, "missing_required", return_value=["api_keys.anthropic", "api_keys.gemini", "vault.key"]), \
                patch.object(config, "config_path", return_value="/srv/config.yaml"), \
                patch.object(type(config), "created_skeleton", True), \
                patch("floxy_ai_server.error") as err:
            with pytest.raises(SystemExit) as exc:
                floxy_ai_server._verify_config_or_exit()
        assert exc.value.code == 1
        lines = [c.args[0] for c in err.call_args_list]
        assert any("Please set api_keys.anthropic, api_keys.gemini and vault.key in config.yaml and restart." in l for l in lines)
        assert any("was written at" in l for l in lines)

    def test_a_local_smart_tier_needs_no_cloud_key(self):
        import floxy_ai_server
        with patch("assistant.llm.parse_llm_config", return_value=("OllamaLLM", "qwen3.8:27b")), \
                patch("assistant.llm.tier_api_key_name", return_value=None):
            assert floxy_ai_server._required_keys() == ("vault.key",)

    def test_a_cloud_smart_tier_requires_its_own_key(self):
        import floxy_ai_server
        with patch("assistant.llm.parse_llm_config", return_value=("GeminiLLM", "gemini-3.5-flash")), \
                patch("assistant.llm.tier_api_key_name", return_value="api_keys.gemini"):
            assert floxy_ai_server._required_keys() == ("api_keys.gemini", "vault.key")

    def test_one_missing_key_is_named_alone(self):
        import floxy_ai_server
        with patch.object(config, "missing_required", return_value=["api_keys.gemini"]), \
                patch.object(config, "config_path", return_value="/srv/config.yaml"), \
                patch("floxy_ai_server.error") as err:
            with pytest.raises(SystemExit):
                floxy_ai_server._verify_config_or_exit()
        assert any("Please set api_keys.gemini in config.yaml and restart." in c.args[0] for c in err.call_args_list)

@pytest.mark.unit
class TestFirstConversation:
    @pytest.fixture(autouse=True)
    def cloud_smart_tier(self):
        # Whatever the config's smart tier is: a cloud model's turn waits for the intro's end.
        import floxy_ai_server
        with patch.object(floxy_ai_server, "_smart_tier_is_local", return_value=False):
            yield

    def test_with_the_console_the_brief_waits_for_its_startup_intro(self):
        import floxy_ai_server

        class FakeConsole:
            name = "console"

            def __init__(self):
                self.waiting = []

            def after_intro(self, fn):
                self.waiting.append(fn)

        class FakeServer:
            def __init__(self, console):
                self.interfaces = [type("Http", (), {"name": "http"})(), console]

        console = FakeConsole()
        with patch("assistant.FirstRun.brief_due", return_value=True), \
                patch("assistant.FirstRun.brief", return_value="the brief"), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._open_first_conversation(FakeServer(console))
            hub.return_value.open_conversation.assert_not_called()
            assert len(console.waiting) == 1
            console.waiting[0]()
        hub.return_value.open_conversation.assert_called_once_with("the brief")

    def test_without_the_console_the_brief_goes_out_at_once(self):
        import floxy_ai_server

        class FakeServer:
            interfaces = [type("Telegram", (), {"name": "telegram"})()]

        with patch("assistant.FirstRun.brief_due", return_value=True), \
                patch("assistant.FirstRun.brief", return_value="the brief"), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._open_first_conversation(FakeServer())
        hub.return_value.open_conversation.assert_called_once_with("the brief")

    def test_the_startup_announcement_goes_out_quietly_as_a_row_already_in_history(self):
        """The startup row is in the history before the interfaces start, so the chats that
        draw the history must skip the announcement — only the others (Telegram) get it,
        without a notification sound: a restart may happen at night."""
        import floxy_ai_server
        from assistant.Notifier import set_notifier
        chats = Mock()
        set_notifier(chats)
        try:
            # No migration note is pending: one is process-wide, and a test that migrated a config
            # earlier in this worker would have it posted here as a second message.
            with patch("common.ConfigMigrations.take_note", return_value=None):
                server = floxy_ai_server.Server(Mock(), [], [], None, running_as_testsuite=False)
                floxy_ai_server._announce_startup(server)
                chats.send_message.assert_not_called()
                server.startup_announcement = "Server is up again"
                floxy_ai_server._announce_startup(server)
        finally:
            set_notifier(None)
        chats.send_message.assert_called_once_with("Server is up again", disable_notification=True, in_history=True)

    def test_an_installed_system_waits_to_be_spoken_to(self):
        import floxy_ai_server
        with patch("assistant.FirstRun.brief_due", return_value=False), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._open_first_conversation()
        hub.assert_not_called()


@pytest.mark.unit
class TestResumeConversation:
    """Issue #113: a restart the assistant started from a chat left the conversation hanging
    until the next periodic check. The marker the restart leaves resumes it with a system turn."""

    @pytest.fixture(autouse=True)
    def cloud_smart_tier(self):
        # Whatever the config's smart tier is: a cloud model's turn waits for the intro's end.
        import floxy_ai_server
        with patch.object(floxy_ai_server, "_smart_tier_is_local", return_value=False):
            yield


    class FakeServer:
        interfaces = [type("Telegram", (), {"name": "telegram"})()]

    def test_the_marker_resumes_the_conversation_with_the_restart_turn(self):
        import floxy_ai_server
        marker = {"reason": "update requested, no new changes", "at": 1_700_000_000.0}
        with patch("common.StartupTracker.StartupTracker.take_resume_marker", return_value=marker), \
                patch("common.StartupTracker.StartupTracker.build_resume_turn", return_value="the turn") as build, \
                patch("assistant.FirstRun.brief_due", return_value=False), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._resume_conversation(self.FakeServer())
        hub.return_value.open_conversation.assert_called_once_with("the turn")
        assert build.call_args.args[0] is marker

    def test_a_boot_without_a_marker_opens_nothing(self):
        import floxy_ai_server
        with patch("common.StartupTracker.StartupTracker.take_resume_marker", return_value=None), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._resume_conversation(self.FakeServer())
        hub.assert_not_called()

    def test_the_first_run_brief_takes_precedence(self):
        import floxy_ai_server
        with patch("common.StartupTracker.StartupTracker.take_resume_marker", return_value={"at": 1.0}), \
                patch("assistant.FirstRun.brief_due", return_value=True), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._resume_conversation(self.FakeServer())
        hub.assert_not_called()

    def test_with_the_console_the_turn_waits_for_its_startup_intro(self):
        import floxy_ai_server

        class FakeConsole:
            name = "console"
            waiting = []

            def after_intro(self, fn):
                self.waiting.append(fn)

        class FakeServer:
            interfaces = [FakeConsole()]

        with patch("common.StartupTracker.StartupTracker.take_resume_marker", return_value={"at": 1.0}), \
                patch("common.StartupTracker.StartupTracker.build_resume_turn", return_value="the turn"), \
                patch("assistant.FirstRun.brief_due", return_value=False), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._resume_conversation(FakeServer())
            hub.return_value.open_conversation.assert_not_called()
            assert len(FakeConsole.waiting) == 1
            FakeConsole.waiting[0]()
        hub.return_value.open_conversation.assert_called_once_with("the turn")


    class FakeConsole:
        name = "console"

        def __init__(self):
            self.waiting = []

        def after_intro(self, fn):
            self.waiting.append(fn)

    class FakeAssistant:
        def __init__(self, busy=False, spoken_to=False):
            self.busy, self.spoken_to = busy, spoken_to
            self.prompt_manager = Mock()

        def is_busy(self):
            return self.busy

    @contextmanager
    def resume(self, server, wait=None):
        """Run the resume path over *server*; the hub mock it would have opened the turn on."""
        import floxy_ai_server
        with patch("common.StartupTracker.StartupTracker.take_resume_marker", return_value={"at": 1.0}), \
                patch("common.StartupTracker.StartupTracker.build_resume_turn", return_value="the turn"), \
                patch("assistant.FirstRun.brief_due", return_value=False), \
                patch.object(floxy_ai_server, "RESUME_INTRO_WAIT_SECONDS", wait or 600.0), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._resume_conversation(server)
            yield hub.return_value.open_conversation

    @pytest.mark.parametrize("assistant", [FakeAssistant(busy=True), FakeAssistant(spoken_to=True)],
                             ids=["a request in flight", "the owner wrote since the boot"])
    def test_a_turn_the_owner_has_overtaken_is_not_opened(self, assistant):
        # the turn would end the owner's request (Assistant.stream) and leave them without a reply
        console = self.FakeConsole()
        server = type("Server", (), {"interfaces": [console], "assistant": assistant})()
        with self.resume(server) as opened:
            console.waiting[0]()
            opened.assert_not_called()
        # no turn of the boot's is left to end the hold on the pre-heats
        assistant.prompt_manager.release_pre_heats.assert_called_once()

    @pytest.mark.parametrize("brief_due, resume_pending, held", [(True, False, True), (False, True, True),
                                                                 (False, False, False)],
                             ids=["the first-run brief", "a resumed conversation", "no opening turn"])
    def test_a_boot_that_opens_the_conversation_holds_the_pre_heats(self, brief_due, resume_pending, held):
        import floxy_ai_server
        prompt_manager = Mock()
        with patch("assistant.FirstRun.brief_due", return_value=brief_due), \
                patch("common.StartupTracker.StartupTracker.resume_pending", return_value=resume_pending):
            floxy_ai_server._hold_pre_heats_for_opening_turn(prompt_manager)
        assert prompt_manager.hold_pre_heats.called is held

    def test_a_quiet_boot_resumes_the_conversation(self):
        console = self.FakeConsole()
        server = type("Server", (), {"interfaces": [console], "assistant": self.FakeAssistant()})()
        with self.resume(server) as opened:
            console.waiting[0]()
            opened.assert_called_once_with("the turn")

    def test_with_no_tui_client_the_turn_stops_waiting_and_a_late_intro_opens_no_second_one(self):
        console = self.FakeConsole()
        server = type("Server", (), {"interfaces": [console], "assistant": self.FakeAssistant()})()
        # The test runs the wait out itself: a real timer's thread shells out to git for the
        # version label on its way, and a stalled CI runner did not get there within 2 s.
        with patch("threading.Timer") as timer, self.resume(server, wait=30.0) as opened:
            waited, give_up = timer.call_args.args
            assert waited == 30.0 and timer.return_value.start.called and not opened.called
            give_up()
            opened.assert_called_once_with("the turn")
            console.waiting[0]()        # a TUI client connects hours later
            opened.assert_called_once()

    def test_the_autonomous_checks_are_held_from_the_boot_until_the_turn_is_handed_over(self):
        """2026-11-16: the checks of the startup grace ran 5 s ahead of the resume turn."""
        console, checks = self.FakeConsole(), self.FakeChecks()
        server = type("Server", (), {"interfaces": [console], "assistant": self.FakeAssistant()})()
        with patch("assistant.agents.AutonomousActionManager.AutonomousActionManager.current",
                   return_value=checks), self.resume(server) as opened:
            assert checks.held and not opened.called
            console.waiting[0]()
            assert opened.called and not checks.held

    def test_a_turn_that_is_never_opened_releases_the_checks_all_the_same(self):
        console, checks = self.FakeConsole(), self.FakeChecks()
        server = type("Server", (), {"interfaces": [console], "assistant": self.FakeAssistant(busy=True)})()
        with patch("assistant.agents.AutonomousActionManager.AutonomousActionManager.current",
                   return_value=checks), self.resume(server):
            console.waiting[0]()
            assert not checks.held

    class FakeChecks:
        held = False

        def hold_for_resume(self):
            self.held = True

        def release_resume_hold(self):
            self.held = False

    def test_the_first_run_brief_waits_for_the_intro_however_long(self):
        import floxy_ai_server
        console = self.FakeConsole()
        server = type("Server", (), {"interfaces": [console]})()
        with patch("assistant.FirstRun.brief_due", return_value=True), \
                patch("assistant.FirstRun.brief", return_value="the brief"), \
                patch("threading.Timer") as timer, \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance"):
            floxy_ai_server._open_first_conversation(server)
        timer.assert_not_called()


@pytest.mark.unit
class TestOpeningTurnOnALocalModel:
    """A local model prefills a cold prompt for minutes: its opening turn is sent as the
    console's intro starts, a cloud model's when the intro is over."""

    class FakeConsole:
        name = "console"

        def __init__(self):
            self.at_start, self.at_end = [], []

        def at_intro_start(self, fn):
            self.at_start.append(fn)

        def after_intro(self, fn):
            self.at_end.append(fn)

    @pytest.mark.parametrize("local", [True, False], ids=["a local smart tier", "a cloud smart tier"])
    def test_the_brief_waits_for_the_intros_start_or_its_end(self, local):
        import floxy_ai_server
        console = self.FakeConsole()
        server = type("Server", (), {"interfaces": [console]})()
        with patch.object(floxy_ai_server, "_smart_tier_is_local", return_value=local), \
                patch("assistant.FirstRun.brief_due", return_value=True), \
                patch("assistant.FirstRun.brief", return_value="the brief"), \
                patch("interfaces.chat.ChatHub.ChatHub.get_instance") as hub:
            floxy_ai_server._open_first_conversation(server)
            waiting, other = (console.at_start, console.at_end) if local else (console.at_end, console.at_start)
            assert len(waiting) == 1 and other == []
            hub.return_value.open_conversation.assert_not_called()
            waiting[0]()
        hub.return_value.open_conversation.assert_called_once_with("the brief")

    def test_a_smart_tier_that_cannot_be_built_is_taken_as_a_cloud_model(self):
        # The opening turn then waits for the intro's end, as it always did: never a boot that fails here.
        import floxy_ai_server
        with patch("assistant.llm.parse_llm_config", side_effect=ValueError("no such backend")):
            assert floxy_ai_server._smart_tier_is_local() is False


@pytest.mark.unit
class TestFirstRunPipeline:
    def test_build_starts_the_pipeline_with_the_history_and_stop_ends_it(self, telegram_only_config, quiet_heavy_startup):
        import floxy_ai_server
        pipeline = quiet_heavy_startup["pipeline"]
        server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            pipeline.assert_called_once_with(server.assistant.prompt_manager.message_history)
            pipeline.return_value.start.assert_called_once()
            assert pipeline.return_value in server.agents
        finally:
            server.stop()
        pipeline.return_value.stop.assert_called_once()

    def test_the_test_suite_boot_has_no_pipeline(self, telegram_only_config, quiet_heavy_startup):
        import floxy_ai_server
        server = floxy_ai_server.build(8999, running_as_testsuite=True)
        try:
            quiet_heavy_startup["pipeline"].assert_not_called()
        finally:
            server.stop()

    def test_the_stub_is_seeded_and_the_pipeline_armed_before_the_prompt_manager_reads_the_bank(
            self, telegram_only_config, quiet_heavy_startup):
        """begin_if_fresh must get seed()'s answer — False here would never arm a fresh install —
        and both must run before the prompt manager's memory section first reads memory.md."""
        import floxy_ai_server
        from assistant.prompt.PromptManager import PromptManager
        order = []
        original_init = PromptManager.__init__

        def recording_init(self, *args, **kwargs):
            order.append("prompt_manager")
            original_init(self, *args, **kwargs)

        with patch('assistant.MemoryFile.seed', side_effect=lambda: order.append("seed") or True), \
             patch('assistant.FirstRun.begin_if_fresh', side_effect=lambda seeded: order.append(("begin", seeded))), \
             patch.object(PromptManager, "__init__", recording_init):
            server = floxy_ai_server.build(8999, running_as_testsuite=False)
        try:
            assert order == ["seed", ("begin", True), "prompt_manager"]
        finally:
            server.stop()


def test_the_config_migration_note_goes_out_with_the_startup_announcement():
    """Posted when the chats are up, not at build time: on 2026-10-07 the note reached the history
    but no chat was there to take the push."""
    import floxy_ai_server
    from assistant.Notifier import set_notifier
    chats = Mock()
    set_notifier(chats)
    try:
        with patch("common.ConfigMigrations.take_note", side_effect=["email moved to imap.accounts", None]), \
                patch("assistant.SystemNote.system_note") as system_note:
            server = floxy_ai_server.Server(Mock(), [], [], None, running_as_testsuite=False)
            server.startup_announcement = "Server is up again"
            floxy_ai_server._announce_startup(server)
            system_note.assert_called_once_with("Config", "email moved to imap.accounts")
            floxy_ai_server._announce_startup(server)
            system_note.assert_called_once()
    finally:
        set_notifier(None)


def test_the_config_migration_note_goes_out_even_without_a_startup_announcement():
    import floxy_ai_server
    from assistant.Notifier import set_notifier
    chats = Mock()
    set_notifier(chats)
    try:
        with patch("common.ConfigMigrations.take_note", return_value="email moved to imap.accounts"), \
                patch("assistant.SystemNote.system_note") as system_note:
            server = floxy_ai_server.Server(Mock(), [], [], None, running_as_testsuite=False)
            server.startup_announcement = ""
            floxy_ai_server._announce_startup(server)
        system_note.assert_called_once_with("Config", "email moved to imap.accounts")
        chats.send_message.assert_not_called()
    finally:
        set_notifier(None)


def test_a_rolled_back_pr_trial_is_told_with_the_startup_announcement():
    """start.sh gave up on a PR trial's server and relaunched the previous branch: the user who
    asked for the trial hears that it is over once a chat is up to take it."""
    import floxy_ai_server
    from assistant.Notifier import set_notifier
    set_notifier(Mock())
    try:
        with patch("common.ConfigMigrations.take_note", return_value=None), \
                patch("assistant.agents.PullRequestTrial.PullRequestTrial.take_rollback_note",
                      side_effect=["PR trial rolled back. The server did not come up", None]), \
                patch("assistant.SystemNote.system_note") as system_note:
            server = floxy_ai_server.Server(Mock(), [], [], None, running_as_testsuite=False)
            server.startup_announcement = "Server is up again"
            floxy_ai_server._announce_startup(server)
            system_note.assert_called_once_with("server", "PR trial rolled back. The server did not come up")
            floxy_ai_server._announce_startup(server)
            system_note.assert_called_once()
    finally:
        set_notifier(None)


@pytest.mark.unit
class TestMainShutdown:
    """The interpreter joins every non-daemon thread before the atexit handlers run, so a
    Server.stop() left to atexit never reached a thread that only ends when stop() tells it to:
    the process sat silent after "Clean shutdown complete" until start.sh's SIGKILL. main()
    stops the server itself, and arms a deadline that names a lingering thread and exits."""

    @staticmethod
    def _server(serve):
        from unittest.mock import AsyncMock
        iface = Mock(name="iface")
        iface.start_async = AsyncMock()
        iface.stop_async = AsyncMock()
        http = Mock(serve=AsyncMock(side_effect=serve))
        server = Mock(interfaces=[iface], running_as_testsuite=True)
        type(server).http = property(lambda self: http)
        return server, iface

    def test_a_serve_that_ends_stops_the_server_after_the_interfaces(self):
        import asyncio
        import floxy_ai_server
        server, iface = self._server(serve=lambda: None)
        order = []
        iface.stop_async.side_effect = lambda: order.append("iface")
        server.stop.side_effect = lambda: order.append("server")
        with patch("floxy_ai_server._arm_exit_deadline") as deadline:
            asyncio.run(floxy_ai_server.main(server))
        assert order == ["iface", "server"]
        deadline.assert_called_once_with()

    def test_a_serve_that_raises_still_stops_the_server(self):
        import asyncio
        import floxy_ai_server
        server, _ = self._server(serve=RuntimeError("hypercorn died"))
        with patch("floxy_ai_server._arm_exit_deadline"), pytest.raises(RuntimeError):
            asyncio.run(floxy_ai_server.main(server))
        server.stop.assert_called_once_with()

    def test_the_exit_deadline_dumps_the_threads_to_the_real_stderr_and_ends_the_process(self):
        import floxy_ai_server
        with patch("floxy_ai_server.faulthandler.dump_traceback_later") as dump:
            floxy_ai_server._arm_exit_deadline()
        assert dump.call_args.kwargs == {'exit': True, 'file': sys.__stderr__}
        assert dump.call_args.args[0] == floxy_ai_server.EXIT_DEADLINE_SECONDS

    def test_no_stderr_means_no_deadline(self):
        import floxy_ai_server
        with patch("floxy_ai_server.sys.__stderr__", None), \
                patch("floxy_ai_server.faulthandler.dump_traceback_later") as dump:
            floxy_ai_server._arm_exit_deadline()
        dump.assert_not_called()


@pytest.mark.unit
class TestFirstBootWhatsNew:
    """A fresh install's first start skips the release note and records the release as announced,
    so the next restart on the same release stays quiet too."""

    def test_first_boot_records_the_release_as_announced_without_sending_its_note(self, tmp_path, monkeypatch):
        import floxy_ai_server
        from common import StartupTracker as tracker_module
        from common import Version
        from common.StartupTracker import StartupTracker
        monkeypatch.setattr(tracker_module, "STATE_FILE", tmp_path / "last_startup.json")
        history = Mock()
        with patch.object(Version, "release_notes", return_value="<b>Spotify is back.</b>"), \
             patch.object(Version, "version", return_value="v2026.10.243"), \
             patch.object(Version, "label", return_value="Keep v2026.10.243"), \
             patch.object(StartupTracker, "get_commits_since", return_value=[]), \
             patch("assistant.agents.PullRequestTrial.PullRequestTrial.announcement_note", return_value=""):
            announcement = floxy_ai_server._post_startup_message(Mock(message_history=history))
            assert "Spotify" not in announcement
            assert "Spotify" not in history.add_context_message.call_args.args[1]
            assert StartupTracker.read_announced_release() == "v2026.10.243"
            assert StartupTracker.unannounced_release_notes() == ""


@pytest.mark.unit
class TestHttpxLogging:
    def test_an_httpx_request_line_with_the_bot_token_never_reaches_the_log(self, caplog):
        """httpx logs every request URL at INFO, and the Telegram Bot API's URL carries the bot
        token (issue #97): once the boot has parsed its arguments an httpx INFO line is dropped
        before any handler sees it, while httpx's warnings still get through."""
        import floxy_ai_server
        httpx_logger = logging.getLogger("httpx")
        level_before = httpx_logger.level
        try:
            with patch.object(sys, 'argv', ['floxy_ai_server.py', '8888']), \
                    patch.object(sys, 'stderr', Mock(spec=['write', 'flush'])):
                port, testsuite = floxy_ai_server._parse_args()
            assert (port, testsuite) == (8888, False)
            with caplog.at_level(logging.INFO):
                httpx_logger.info('HTTP Request: GET https://api.telegram.org/bot123456:FAKE-TOKEN/getUpdates "HTTP/1.1 200 OK"')
                httpx_logger.warning("connection reset by api.telegram.org")
            assert "FAKE-TOKEN" not in caplog.text
            assert "connection reset" in caplog.text
        finally:
            httpx_logger.setLevel(level_before)
