"""The unit conftest's guard against a test relaunching the machine's server."""
import os
import subprocess
import sys

import pytest


@pytest.mark.unit
def test_the_real_restart_is_refused_under_the_suite():
    """CodeQualityMaintainer.restart spawns `bash start.sh <our pid>`: start.sh then kills this
    process and starts a server in a Terminal window. A unit test reaching it unstubbed did
    exactly that to the developer's machine (2026-10-14), so under the suite the spawn fails."""
    with pytest.raises(RuntimeError, match="relaunch"):
        subprocess.Popen(["bash", "start.sh", str(os.getpid())], stdout=subprocess.DEVNULL)


@pytest.mark.unit
def test_other_processes_still_start(tmp_path):
    script = tmp_path / "start.sh"      # a script of that name elsewhere, as test_start_sh runs one
    script.write_text("echo hi\n")
    out = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=10)
    assert out.stdout.strip() == "hi"


@pytest.mark.unit
def test_a_relaunch_through_any_other_script_is_refused_too():
    """common/Updater relaunches through the script its caller names; what gives a relaunch
    away is this process's pid as the script's first argument."""
    with pytest.raises(RuntimeError, match="relaunch"):
        subprocess.Popen(["bash", "satellite_start.sh", str(os.getpid())], stdout=subprocess.DEVNULL)


# Each command carries an option git and pip refuse, so a guard that let one through would cost
# a usage error and nothing else.
@pytest.mark.unit
@pytest.mark.parametrize("verb", ["pull", "fetch", "checkout", "merge"])
def test_git_cannot_move_the_checkout_the_suite_runs_in(verb):
    with pytest.raises(RuntimeError, match="checkout"):
        subprocess.run(["git", verb, "--no-such-option"], capture_output=True, timeout=10)


@pytest.mark.unit
def test_git_still_moves_a_repository_elsewhere_and_reads_this_one(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True, timeout=10)
    switched = subprocess.run(["git", "checkout", "-q", "-b", "next"], cwd=tmp_path, capture_output=True, timeout=10)
    assert switched.returncode == 0
    assert subprocess.run(["git", "rev-parse", "--git-dir"], capture_output=True, timeout=10).returncode == 0


@pytest.mark.unit
def test_pip_cannot_install_into_the_venv_the_suite_runs_in():
    with pytest.raises(RuntimeError, match="venv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-such-option"], capture_output=True, timeout=10)


@pytest.mark.unit
@pytest.mark.parametrize("binary", ["claude", "/opt/bin/claude"])
def test_no_request_is_sent_through_this_machines_claude_code(binary):
    """`claude -p` is a model call on the developer's account; the build preflight sends one."""
    with pytest.raises(RuntimeError, match="Claude Code"):
        subprocess.run([binary, "-p", "Reply with the single word OK.", "--no-such-option"], capture_output=True, timeout=10)


@pytest.mark.unit
def test_the_real_messages_app_cannot_be_scripted():
    """A send through Messages.app reaches a real person's phone."""
    with pytest.raises(RuntimeError, match="Messages"):
        subprocess.run(["osascript", "-e", 'tell application "Messages" to return 1'], capture_output=True, timeout=10)


@pytest.mark.unit
@pytest.mark.parametrize("folder", ["Library/Messages/chat.db",
                                    "Library/Application Support/AddressBook/Sources/X/AddressBook-v22.abcddb",
                                    "Library/Group Containers/group.com.apple.notes/NoteStore.sqlite"])
def test_the_macs_own_messages_contacts_and_notes_cannot_be_opened(folder):
    import sqlite3
    from pathlib import Path
    with pytest.raises(RuntimeError, match="the Mac's own"):
        sqlite3.connect(f"file:{Path.home() / folder}?mode=ro", uri=True)


@pytest.mark.unit
def test_the_messages_host_defaults_point_away_from_this_mac():
    from pathlib import Path
    from common.imessage.Contacts import Contacts
    from common.imessage.MessagesDatabase import MessagesDatabase
    import common.imessage.Contacts as contacts_module
    home = str(Path.home() / "Library")
    assert not MessagesDatabase().path.startswith(home)
    assert not str(contacts_module.ADDRESS_BOOK_DIR).startswith(home)
    assert len(Contacts(MessagesDatabase())) == 0


# Guarded since the iMessage satellite brings the Mac to its `watchdog` key and makes itself a
# login item at each start. Should the guard let one through, the label is nobody's and the
# AppleScript does not compile.
# The Linux branches of common/Browser and common/Clipboard. Refused by name whatever the system:
# on a Mac the tools do not exist, on a developer's Linux desktop they would open a browser window
# and read what was last copied.
@pytest.mark.unit
@pytest.mark.parametrize("command, what", [(["xdg-open", "https://keep.example/"], "browser"),
                                           (["wl-paste", "--type", "text/plain"], "clipboard"),
                                           (["xclip", "-selection", "clipboard", "-o"], "clipboard")])
def test_this_machines_desktop_cannot_be_reached(command, what):
    with pytest.raises(RuntimeError, match=what):
        subprocess.run(command, capture_output=True, timeout=10)


# Guarded since a Linux server is the systemd user unit keep.service. Should the guard let one
# through, the unit is nobody's and the user does not exist.
@pytest.mark.unit
@pytest.mark.parametrize("command", [["systemctl", "--user", "restart", "keep-no-such.service"],
                                     ["systemd-run", "--user", "--scope", "--", "true"],
                                     ["loginctl", "enable-linger", "no-such-user-keep"]],
                         ids=["systemctl", "systemd-run", "loginctl"])
def test_this_machines_systemd_cannot_be_reached(command):
    with pytest.raises(RuntimeError, match="systemd"):
        subprocess.run(command, capture_output=True, timeout=10)


@pytest.mark.unit
@pytest.mark.parametrize("verb", ["bootstrap", "bootout", "print"])
def test_this_macs_launchd_agents_cannot_be_loaded_unloaded_or_asked_about(verb):
    with pytest.raises(RuntimeError, match="launchd"):
        subprocess.run(["launchctl", verb, "gui/0/se.keep.no-such-agent"], capture_output=True, timeout=10)


@pytest.mark.unit
def test_no_applet_is_built_in_the_checkout(tmp_path):
    with pytest.raises(RuntimeError, match="applet"):
        subprocess.run(["osacompile", "-o", str(tmp_path / "No Such.app"), "-e", "return ("], capture_output=True, timeout=10)


@pytest.mark.usefixtures("on_a_mac")
@pytest.mark.unit
@pytest.mark.parametrize("watchdog", [True, False])
def test_an_unstubbed_satellite_start_leaves_this_macs_launch_agents_alone(watchdog, tmp_path):
    """What `Satellite.stay_up` would do under the suite without its stubs, whichever way the
    developer's `watchdog` key stands: the first thing `Watchdog.sync` runs is refused, so no
    plist is written or removed and nothing is loaded."""
    from common import Watchdog
    plist = tmp_path / "LaunchAgents" / "se.keep.watchdog.plist"
    plist.parent.mkdir()
    plist.write_text("as the developer has it")
    with pytest.raises(RuntimeError):
        Watchdog.sync(watchdog, app=tmp_path / "Keep Autostart.app", script=tmp_path / "autostart.sh", plist=plist)
    assert plist.read_text() == "as the developer has it"


def _current_applet(tmp_path):
    from common import Applet
    app = tmp_path / "Keep Autostart.app"
    (app / "Contents").mkdir(parents=True)
    (app / "Contents" / "Info.plist").write_text(f"<plist><key>{Applet.GENERATION}</key><true/></plist>")
    return app


@pytest.mark.usefixtures("on_a_mac")
@pytest.mark.unit
def test_an_unstubbed_watchdog_writes_no_plist_where_the_applet_is_built_and_no_agent_installed(tmp_path):
    """The state of a development checkout — the applet current, `watchdog` never turned on:
    nothing is left to build and no plist to compare, so the first launchctl call used to come
    after the plist was written."""
    from common import Watchdog
    plist = tmp_path / "LaunchAgents" / "se.keep.watchdog.plist"
    with pytest.raises(RuntimeError, match="launchd"):
        Watchdog.sync(True, app=_current_applet(tmp_path), script=tmp_path / "autostart.sh", plist=plist)
    assert not plist.parent.exists()


@pytest.mark.usefixtures("on_a_mac")
@pytest.mark.unit
def test_the_watchdogs_own_plist_is_not_this_macs_under_the_suite(tmp_path):
    """A sync that names no plist — as the server's and the satellite's do — is aimed at a
    scratch folder, and is refused before it writes even there."""
    from pathlib import Path
    from common import Watchdog
    library = Path.home() / "Library"
    assert library not in Watchdog.PLIST.parents and library not in Watchdog.OUT_LOG.parents
    assert str(library) not in Watchdog.plist_text(tmp_path / "Keep Autostart.app")
    with pytest.raises(RuntimeError, match="launchd"):
        Watchdog.sync(True, app=_current_applet(tmp_path), script=tmp_path / "autostart.sh")
    assert not Watchdog.PLIST.exists()


@pytest.mark.unit
def test_no_watchdog_path_is_fixed_before_the_suite_can_move_it():
    """A default argument is bound when the function is defined: a path under ~/Library there
    would be written whatever the conftest set on the module afterwards."""
    import inspect
    from pathlib import Path
    from common import Watchdog
    library = Path.home() / "Library"
    bound = [f"{function.__name__}({name})"
             for function in (Watchdog.sync, Watchdog.enable, Watchdog.disable, Watchdog.plist_text)
             for name, parameter in inspect.signature(function).parameters.items()
             if isinstance(parameter.default, Path) and library in parameter.default.parents]
    assert bound == []


@pytest.mark.unit
def test_this_macs_login_items_cannot_be_scripted():
    with pytest.raises(RuntimeError, match="login items"):
        subprocess.run(["osascript", "-e", 'tell application "System Events" to make login item at end with ('],
                       capture_output=True, timeout=10)


# Guarded since the typing dots (common/imessage/TypingIndicator): every pyobjc call they are made
# of goes through common.imessage.Accessibility, whose loader the conftest refuses.
@pytest.mark.unit
@pytest.mark.parametrize("call", [
    lambda ax: ax.trusted(),
    lambda ax: ax.session(),
    lambda ax: ax.application("com.apple.MobileSMS"),
    lambda ax: ax.attribute(object(), "AXWindows"),
    lambda ax: ax.set_attribute(object(), "AXValue", "…"),
    lambda ax: ax.actions(object()),
    lambda ax: ax.perform(object(), "AXPress"),
    lambda ax: ax.same(object(), object()),
], ids=["trusted", "session", "application", "attribute", "set_attribute", "actions", "perform", "same"])
def test_this_macs_accessibility_and_login_session_cannot_be_reached(call):
    """A value set in the compose field of the real Messages shows typing dots on a real phone."""
    from common.imessage.Accessibility import Accessibility
    with pytest.raises(RuntimeError, match="Accessibility"):
        call(Accessibility())


@pytest.mark.unit
def test_typing_dots_over_the_real_seam_end_as_a_value_and_touch_nothing():
    """What an unstubbed host would do under the suite: the refusal comes back as the answer's
    error, as the host's contract has it — no dots, no exception, and no call got through."""
    from common.imessage.LocalMessagesHost import LocalMessagesHost
    from common.imessage.MessagesHost import TYPING_FAILED
    host = LocalMessagesHost()
    result = host.typing("iMessage;-;+46701740605", True)
    assert (result.showing, result.reason) == (False, TYPING_FAILED)
    assert host.typing_indicator.showing() == []


# The installer's local AI (common/install/LocalRunner). Should a guard let one through: the
# formula does not exist, and the runner is a scratch one.
@pytest.mark.unit
@pytest.mark.parametrize("command", [["brew", "install", "keep/no-such-tap/no-such-formula"],
                                     ["/opt/homebrew/bin/brew", "services", "restart", "no-such-formula"],
                                     ["brew", "list", "--versions", "no-such-formula"]],
                         ids=["install", "by its own path", "a command that only answers"])
def test_this_macs_homebrew_cannot_be_run(command):
    with pytest.raises(RuntimeError, match="Homebrew"):
        subprocess.run(command, capture_output=True, timeout=10)


def _a_runner(home=None):
    from common.install.LocalRunner import LocalRunner
    from .common.install.fakes import ScriptedTerminal
    return LocalRunner(ScriptedTerminal(), {}, home) if home else LocalRunner(ScriptedTerminal(), {})


@pytest.mark.unit
def test_a_local_ai_runner_that_names_no_home_is_not_given_this_macs_omlx_folder(tmp_path, monkeypatch):
    """~/.omlx holds the settings oMLX starts on: `ensure_settings` writes there."""
    from pathlib import Path
    from common import Platform
    monkeypatch.setattr(Platform, "memory_gb", lambda: 32)
    runner = _a_runner()
    real = Path.home() / ".omlx"
    assert runner.home != real and real not in runner.home.parents
    assert runner.settings_path().parent == runner.home and runner.models_dir().parent == runner.home
    assert _a_runner(tmp_path).home == tmp_path, "a home a test names is no longer the one it gets"


@pytest.mark.unit
@pytest.mark.parametrize("call, what", [(lambda runner: runner.files(), "Hugging Face"),
                                        (lambda runner: runner.download(runner.home / "models" / "no-such-model"), "Hugging Face"),
                                        (lambda runner: runner.install_brew(), "Homebrew"),
                                        (lambda runner: runner.models(), "oMLX"),
                                        (lambda runner: runner.complete(), "oMLX")],
                         ids=["the model's file list", "the download", "Homebrew's installer", "the server's models", "a completion"])
def test_the_local_ai_runner_reaches_nothing_outside_the_process(tmp_path, call, what):
    with pytest.raises(RuntimeError, match=what):
        call(_a_runner(tmp_path))


# Guarded since the speech interface starts with every server (interfaces/voice/SpeechInterface):
# voice id loads its models through `VoiceId.load`, whose one door the conftest refuses, and looks
# for somebody to recognise in a folder that is not this install's.
@pytest.mark.unit
def test_the_speaker_models_are_not_loaded_over_this_installs_voices():
    from common.Paths import VOICE_ID_DIR
    from interfaces.voice.speaker_id import VoiceId
    from interfaces.voice.speaker_id.SpeakerIdentifier import SpeakerIdentifier
    assert SpeakerIdentifier.VOICE_ID_DIR != VOICE_ID_DIR and not SpeakerIdentifier.has_voices()
    with pytest.raises(RuntimeError, match="speaker models"):
        VoiceId.load()
    assert SpeakerIdentifier.get_instance() is None


# Guarded since Fish Local TTS (interfaces/voice/tts/FishLocalModel): its download and its load
# each go through one function, which the conftest refuses.
@pytest.mark.unit
@pytest.mark.parametrize("call, what", [
    (lambda fish, build, folder: fish._hub_download(build, folder), "Hugging Face"),
    (lambda fish, build, folder: fish._mlx_load(folder), "into memory"),
], ids=["the download", "the load"])
def test_the_fish_local_model_is_neither_fetched_nor_loaded(tmp_path, call, what):
    from interfaces.voice.tts import FishLocalModel as fish
    with pytest.raises(RuntimeError, match=what):
        call(fish, fish.BUILDS[fish.DEFAULT_QUANT], tmp_path)


@pytest.mark.unit
def test_an_unstubbed_fish_local_run_fails_without_touching_this_mac(tmp_path, monkeypatch):
    """What a test that forgot its fakes gets: a failed run with the refusal as its reason,
    and a folder that is not this Mac's model cache."""
    from pathlib import Path
    from interfaces.voice.tts import FishLocalModel as fish
    assert Path.home() / ".cache" not in fish.MODELS_DIR.parents
    monkeypatch.setattr(fish, "MODELS_DIR", tmp_path)
    run = fish.FishLocalModel(fish.Settings())
    with pytest.raises(RuntimeError, match="Hugging Face"):
        run.prepare()


# The app's notifications (interfaces/app/Push). Should the guard let one through: the token is
# of no phone, and Apple refuses it.
def _a_registered_phone():
    import base64
    from interfaces.app.Devices import Devices
    devices = Devices()
    devices.register("no-such-phone-0001", "00" * 32, "sandbox", base64.b64encode(bytes(32)).decode(), "nobody's phone")
    return devices


@pytest.mark.unit
def test_the_push_relay_cannot_be_reached():
    from interfaces.app import Push
    with pytest.raises(RuntimeError, match="push relay"):
        Push.post({"token": "00" * 32, "environment": "sandbox", "box": "AAAA"})


@pytest.mark.unit
def test_a_sender_nobody_faked_hands_the_relay_nothing():
    from interfaces.app.Push import Sender
    devices = _a_registered_phone()
    with pytest.raises(RuntimeError, match="push relay"):
        Sender(devices).deliver(devices.all()[0], "notice", "", "The laundry is done.")


@pytest.mark.unit
def test_an_interpreter_a_test_starts_keeps_its_config_copies_out_of_the_installs_cache():
    """A test of the launcher's import chain migrates a fixture config in a fresh interpreter, where
    no monkeypatch reaches: its copies piled up in the real cache/config-backups (78 by 2026-12-03)."""
    from pathlib import Path
    from common.Paths import AISERVER_DIR, CACHE_DIR, SRC_DIR
    code = "from common import ConfigBackups; print(ConfigBackups.folder().resolve())"
    out = subprocess.run([sys.executable, "-c", code], cwd=AISERVER_DIR, capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": str(SRC_DIR)})
    assert out.returncode == 0, out.stderr[-2000:]
    assert CACHE_DIR.resolve() not in Path(out.stdout.strip().splitlines()[-1]).parents


@pytest.mark.unit
def test_the_real_browser_is_never_built():
    """WebAccess's constructor sweeps every Chrome on the install's browser profile — the running
    server's — and launches its own on a thread that outlives the test."""
    from assistant.tools.WebAccess import WebAccess
    with pytest.raises(RuntimeError, match="Chrome"):
        WebAccess()
    assert WebAccess._instance is None


@pytest.mark.unit
def test_no_page_is_fetched_over_the_network():
    """WebAccess reads every failure of a fetch as "no answer", so a test that reached the real
    `curl_cffi` passed whatever the network said — and hung where its streamed request did."""
    from assistant.tools.WebAccess import WebAccess
    wa = WebAccess.__new__(WebAccess)
    for fetch in (wa._fetch_image, wa._fetch_via_curl_cffi):
        with pytest.raises(pytest.fail.Exception, match="network"):
            fetch("https://example.com/harbour.jpg")
