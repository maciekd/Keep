import gc
import itertools
import re
import shutil
import pytest
from unittest.mock import patch
import sys
import os
from pathlib import Path

# Collection allocates the whole tree (every module, 7000 items) and none of it is garbage, yet
# the collector keeps walking it: off until pytest_collection_finish freezes that heap.
gc.disable()

# Add the parent directory to the path so we can import AI modules
# Dynamically determine the path based on where this conftest.py is located
test_dir = Path(__file__).parent.resolve()  # .../AIServer/tests/unit/
aiserver_dir = test_dir.parent.parent  # .../AIServer/

# Change to AIServer directory
os.chdir(aiserver_dir)

# Add AIServer/src to Python path (mirrors pytest.ini pythonpath for non-pytest imports)
sys.path.insert(0, str(aiserver_dir / "src"))

# No unit test leaves a copy of a config in the install's cache/config-backups: the environment
# carries the folder, so an interpreter a test starts (the launcher's import chain over a config
# that needs migrating) writes its copy here too, where no monkeypatch reaches.
import tempfile
os.environ["KEEP_CONFIG_BACKUP_DIR"] = tempfile.mkdtemp(prefix="keep-config-backups-")
# The ChatGPT sign-in an install keeps in the tree is its owner's: no test reads, refreshes or
# deletes it. Set before anything imports the path by value (assistant/Backups).
import common.ChatGPTLogin as _chatgpt_login
_chatgpt_login.TOKEN_PATH = Path(tempfile.mkdtemp(prefix="keep-chatgpt-login-")) / "chatgpt.json"

# No unit test puts a file on the install's shelf (cache/shelf): a screenshot, a mail's
# attachment or a chat's picture a test hands a command is shelved here instead.
os.environ["KEEP_FILE_SHELF_DIR"] = tempfile.mkdtemp(prefix="keep-file-shelf-")

# No unit test plays or records: importing the real sounddevice initialises PortAudio, and eight
# workers doing that at once queue up behind coreaudiod (~0.3 s of the wall time). Tests that
# care about a call patch it where it is used, exactly as they would the real module.
import types
from unittest.mock import MagicMock


class _SoundDeviceStub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=f"sounddevice.{name}")
        setattr(self, name, value)
        return value


_sounddevice = _SoundDeviceStub("sounddevice")
_sounddevice.PortAudioError = type("PortAudioError", (Exception,), {})
sys.modules["sounddevice"] = _sounddevice

# No unit test relaunches the server: `bash start.sh <pid>` is how CodeQualityMaintainer.restart
# relaunches the process it runs in, and a test that reaches it unstubbed (a playback test did,
# through the stall forensics and AudioRecovery) kills the developer's running server and the
# pytest worker, then opens a Terminal window. A subclass, so a test patching Popen or checking
# isinstance sees nothing unusual; the maintainer's own restart tests patch Popen themselves.
# common/Updater relaunches through whatever script its caller names and is what pulls, switches
# branches and runs pip, so the same guard refuses any script handed this process's pid, a git
# command that moves the checkout the suite runs in, and a pip install into its venv.
import subprocess

_GIT_MOVES = {"pull", "fetch", "checkout", "switch", "merge", "rebase", "reset", "stash", "push"}


class _NoRelaunchPopen(subprocess.Popen):
    def __init__(self, args, *rest, **kwargs):
        words = list(map(str, args)) if isinstance(args, (list, tuple)) else []
        if words[:1] == ["bash"] and (words[1:2] == ["start.sh"] or words[2:3] == [str(os.getpid())]):
            raise RuntimeError(f"a unit test tried to relaunch the server: {words}")
        if words[:1] == ["git"] and _GIT_MOVES.intersection(words[1:2]) \
                and Path(kwargs.get("cwd") or os.getcwd()).resolve() == aiserver_dir:
            raise RuntimeError(f"a unit test tried to move the checkout: {words}")
        if words[1:4] == ["-m", "pip", "install"]:
            raise RuntimeError(f"a unit test tried to install into the venv: {words}")
        if words[:1] == ["osascript"] and any('application "Messages"' in w for w in words):
            raise RuntimeError("a unit test tried to script the real Messages.app")
        # The satellite brings the Mac to its `watchdog` key and registers a login item by itself
        # at each start (common/imessage/Satellite.stay_up): unstubbed, that would load or unload
        # the developer's own launchd agent and add a login item to their account. Every launchctl
        # verb is refused, the read-only ones too, and so is the applet's build: `Watchdog.sync`
        # asks launchd what is loaded before it builds, writes or removes anything, so it gets no
        # further — and the plist it would write is not the one under ~/Library/LaunchAgents
        # (`isolated_launch_agent` below).
        if words[:1] == ["launchctl"]:
            raise RuntimeError(f"a unit test tried to reach this Mac's launchd agents: {words}")
        if words[:1] == ["osacompile"]:
            raise RuntimeError(f"a unit test tried to build an applet in the checkout: {words}")
        if words[:1] == ["osascript"] and any("login item" in w for w in words):
            raise RuntimeError("a unit test tried to read or change this Mac's login items")
        # The Linux branches of common/Browser and common/Clipboard: on a developer's Linux desktop
        # the first would open a real browser window, the others read what they last copied.
        if words[:1] == ["xdg-open"]:
            raise RuntimeError(f"a unit test tried to open a real browser: {words}")
        if words[:1] in (["wl-paste"], ["xclip"]):
            raise RuntimeError(f"a unit test tried to read this machine's clipboard: {words}")
        # A Linux server is the systemd user unit keep.service (scripts/service.sh): unstubbed, a
        # start or a stop would restart or end the developer's own server, and linger outlives
        # the suite. The script tests run the scripts over bash functions of these names.
        if words[:1] in (["systemctl"], ["systemd-run"], ["loginctl"]):
            raise RuntimeError(f"a unit test tried to reach this machine's systemd: {words}")
        # `claude -p` is a model call on the developer's own account: a job (an hour of it), or the
        # one-word test request of assistant/agents/BuildPreflight, which the health check of Self
        # Improvement and every build command send. `claude auth status` is local and stays allowed.
        if words and Path(words[0]).name == "claude" and "-p" in words:
            raise RuntimeError("a unit test tried to send a request through this machine's Claude Code")
        # The installer's local AI (common/install/LocalRunner): unstubbed, `brew` would tap, build
        # and pin oMLX on the developer's Mac and start it as a launchd service. Every brew command
        # is refused, the ones that only answer too; the runner's tests fake its `output` and the
        # terminal's `run`.
        if words and Path(words[0]).name == "brew":
            raise RuntimeError(f"a unit test tried to run this Mac's Homebrew: {words}")
        super().__init__(args, *rest, **kwargs)


subprocess.Popen = _NoRelaunchPopen



@pytest.fixture
def on_a_mac(monkeypatch):
    """The Mac's own behaviour is under test (a login item, launchd, Messages on this machine):
    `common.Platform` answers macOS whatever system the suite runs on. A test of the Linux branch
    patches `Platform.current` itself."""
    from common import Platform
    monkeypatch.setattr(Platform, "current", lambda: Platform.MAC)


# openai is imported here, at collection, rather than by the first ChatGPTLLM test on each
# worker: the import is ~80 ms, and the test that paid it was recorded as slow, moved to the
# front of the next run's collection and paid it again. anthropic is already imported at module
# level by the ClaudeLLM tests; google.genai is left to the few workers that need it.
import openai  # noqa: F401

# Disable all file logging during tests
import common.logging
common.logging.disable_file_logging = True

# The suite runs against whatever config.yaml the machine has, so the keys the tests' literals
# depend on are pinned to the cast's values here: the owner is Marcus ("Marcus to Alice: …"),
# the wake word is Michelle with the example config's aliases and near-misses (the transcript
# gate's constants read these once, at import, so the pin must be in place before collection
# imports them — not in a fixture), and the AI footer is on. Pinned under `get` of the shared
# instance only: a test patching `config.get` still wins, and the ConfigManager tests' own
# instances still read their files.
import common.ConfigManager as _config_module

CAST_CONFIG = {
    "owner_name": "Marcus",
    "wake_word": "Michelle",
    "wake_word_aliases": ["michel"],
    "wake_word_near_misses": ["mission", "missions", "we shall"],
    "ai_message_footer": True,
    # Without it a config that has the home's coordinates (the example one) has the zone looked up
    # from them: timezonefinder's load, a second on a fast machine and over five on a hosted CI
    # runner, paid once per worker inside whichever test asks first — and outliving that test's
    # timeout, it starved the timing of the tests after it (the first Mac run, 2026-11-17).
    "location.home.timezone": "Europe/Stockholm",
    # The install's local integration folders are not the repository's: no test sees them.
    "extra_integration_dirs": [],
    # An install whose iMessage account is on a satellite names its address here: no test may build
    # a host that would read that Mac's real messages. The tests of the remote host patch the key.
    "imessage.host": "local",
    # The same for the iMessage chat interface, which is also off for the suite whatever the
    # install says: its tests build the transport over a fake host and patch the keys they need.
    "imessage_chat.host": "local",
    "interfaces.imessage.enabled": False,
    # An install that backs up as a folder would have every test of the zips write a folder.
    "backup.format": "zip",
    # An install on a subscription names its route here: no test may probe the owner's plan for its
    # limits (`PlanUsage` asks Claude Code or ChatGPT on a plan route), and the tiers every test
    # sees are the API-key ones. The tests of a plan route patch the key.
    "cloud_backend": "anthropic",
    # Nor does one ask Anthropic for the owner's bill, which every dashboard built in a test would
    # with the install's admin key (`common/AnthropicCost`). Its own tests patch the key.
    "api_keys.anthropic_admin": "",
}
_real_config_get = _config_module.config.get


def _cast_config_get(key, *args, **kwargs):
    return CAST_CONFIG[key] if key in CAST_CONFIG else _real_config_get(key, *args, **kwargs)


_config_module.config.get = _cast_config_get

# Cheap vault keys: every test vault derived a real scrypt key (~90 ms), about a third of
# the suite's time. Sixteen rounds derive in microseconds and no test cares about strength.
import common.vault.Vault
common.vault.Vault.SCRYPT_N = 2 ** 4

# No fsync per commit: hundreds of tests write a throwaway SQLite file under tmp_path, and
# waiting for the disk on each commit was ~0.4 s of the wall time. Nothing here survives a crash.
import sqlite3
_sqlite_connect = sqlite3.connect


# The Mac's own Messages database, AddressBook and Notes hold real people. A test reads a fixture
# database under tmp_path; one that reaches the real folders (a default path left unpinned did,
# 2026-11-09) is refused here whatever path it built, and the defaults of common/imessage point
# at a folder that does not exist.
_REAL_PEOPLE = (str(Path.home() / "Library" / "Messages"),
                str(Path.home() / "Library" / "Application Support" / "AddressBook"),
                str(Path.home() / "Library" / "Group Containers" / "group.com.apple.notes"))


def _connect_without_fsync(*args, **kwargs):
    database = str(args[0] if args else kwargs.get("database", ""))
    if any(folder in database for folder in _REAL_PEOPLE):
        raise RuntimeError(f"a unit test tried to open the Mac's own Messages, AddressBook or Notes database: {database}")
    conn = _sqlite_connect(*args, **kwargs)
    try:
        conn.execute("PRAGMA synchronous=OFF")
    except sqlite3.Error:
        pass
    return conn


sqlite3.connect = _connect_without_fsync

import common.imessage.Contacts as _contacts_module
import common.imessage.MessagesDatabase as _messages_database_module
_NO_SUCH_MAC = aiserver_dir / "cache" / "no-such-mac"
_messages_database_module.CHAT_DB_PATH = str(_NO_SUCH_MAC / "Messages" / "chat.db")
_contacts_module.ADDRESS_BOOK_DIR = _NO_SUCH_MAC / "AddressBook"

# The typing dots are made through the Mac's Accessibility: a write into the compose field of the
# real Messages shows dots on a real person's phone, and the windows it opens are the developer's.
# Every pyobjc call of common/imessage — Accessibility and the login session's state — goes
# through one loader, refused here; the tests put an in-memory tree in its place (ax_fakes).
import common.imessage.Accessibility as _accessibility_module


def _no_real_accessibility():
    raise RuntimeError("a unit test tried to reach this Mac's Accessibility API or its login session")


_accessibility_module._frameworks = _no_real_accessibility

# Fish Local TTS fetches 24 GB from Hugging Face and loads them into the Mac's memory. Both go
# through one function each, refused here; the tests put a fake hub and a fake model in their
# place, and the folder the model lives in points away from this Mac.
import interfaces.voice.tts.FishLocalModel as _fish_local_module


def _no_real_fish_download(build, target):
    raise RuntimeError(f"a unit test tried to download {build.repo} from Hugging Face")


def _no_real_fish_load(path):
    raise RuntimeError(f"a unit test tried to load the Fish Local model at {path} into memory")


_fish_local_module._hub_download = _no_real_fish_download
_fish_local_module._mlx_load = _no_real_fish_load
_fish_local_module.MODELS_DIR = _NO_SUCH_MAC / "fish_local" / "models"

# The speech interface starts with every server, and voice id with it: torch and SpeechBrain load
# over the household's enrolled voices. That goes through one door, refused here, and the folder
# the voices are looked for in points away from this Mac; a test fakes `create_instance` or builds
# its identifier without __init__.
from interfaces.voice.speaker_id.SpeakerIdentifier import SpeakerIdentifier as _SpeakerIdentifier


def _no_real_speaker_models(cls):
    raise RuntimeError("a unit test tried to load the speaker models over this install's enrolled voices")


_SpeakerIdentifier.create_instance = classmethod(_no_real_speaker_models)
_SpeakerIdentifier.VOICE_ID_DIR = _NO_SUCH_MAC / "voice_id"

# The browser is a real Chrome on the install's own profile (cache/chrome_profile): building
# WebAccess sweeps every Chrome that holds that profile — the running server's — and launches one
# of its own on a loop thread that outlives the test and walks into whatever the next tests patch.
# A describe of `browse_act` reached it through `WebAccess.get_instance()` (2026-12-06). The
# constructor is the one door; a test builds its WebAccess without it (`WebAccess.__new__`).
from assistant.tools.WebAccess import WebAccess as _WebAccess


def _no_real_browser(self):
    raise RuntimeError("a unit test tried to start this machine's Chrome on the install's browser profile")


_WebAccess.__init__ = _no_real_browser

# WebAccess's fetches outside the browser go through `curl_cffi.requests.get`, and the code around
# each catches every Exception: a test that reached one for real asked the address it was given
# (example.com answers) and passed either way. The cascade tests of `fetch_webpage` did, through
# the picture fetch (2026-12-15) — and a streamed request of curl_cffi never returns when the
# transfer is over before its caller is scheduled again, which hung a loaded run. `pytest.fail`
# is no Exception, so the refusal fails the test instead of being read as "no answer".
import curl_cffi.requests as _curl_cffi_requests


def _no_real_fetch(url, *args, **kwargs):
    pytest.fail(f"a unit test tried to fetch {url} over the network")


_curl_cffi_requests.get = _no_real_fetch


@pytest.fixture(autouse=True)
def integrations_enabled_unless_said_otherwise():
    """The developer's config.yaml decides `enabled_integrations`; the suite's fake integrations
    must not depend on it. Tests of the switch itself patch `Integration.enabled` closer in."""
    from assistant.integration.Integration import Integration
    stub = classmethod(lambda cls, config: True)
    stub.original = Integration.__dict__["enabled"]   # for the tests of the switch itself
    with patch.object(Integration, "enabled", stub):
        yield


@pytest.fixture(autouse=True)
def first_run_files_stay_out_of_the_tree(tmp_path):
    """The repo root's first_run.json and cache/setup_activity.json are the developer's install;
    a test that does not name its own paths reads and writes a scratch pair instead (a setup
    command notes its activity on every run)."""
    from assistant import FirstRun
    with patch.object(FirstRun, "STATE_FILE", tmp_path / "first_run.json"), \
            patch.object(FirstRun, "SETUP_ACTIVITY_FILE", tmp_path / "setup_activity.json"):
        yield


_tmp_numbers = itertools.count()


@pytest.fixture
def tmp_path(request, tmp_path_factory):
    """The test's scratch folder, in place of pytest's own: that one finds each folder's number
    by listing the worker's whole base folder three times over and then moves a `current`
    symlink, and since the fixtures below ask for a folder for every test, a worker listed some
    thousand entries per test — a third of the suite's time, most of it in the kernel. One mkdir
    under a counter of the process's does the same. The folder of a test that passed is removed
    with it (pytest's `failed` retention): left for the end, the 36 000 entries of a run were
    three seconds of deleting after the summary line, in the one process that prints it. A failed
    test's folder stays in pytest's base folder, kept for three runs."""
    name = re.sub(r"\W", "_", request.node.name)[:30]
    path = tmp_path_factory.getbasetemp() / f"{name}{next(_tmp_numbers)}"
    path.mkdir(mode=0o700)
    yield path
    if request.node.stash.get(_FAILED, False):
        return
    try:
        path.rmdir()
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


_FAILED = pytest.StashKey[bool]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.failed:
        item.stash[_FAILED] = True
    return report


@pytest.fixture(autouse=True)
def file_shelf_of_the_test(tmp_path):
    """Each test has a file shelf of its own, built when something first asks for the
    process's: an id one test was handed names nothing in the next. (Not through monkeypatch:
    asked for this early it would be undone after the fixtures a test's own patches rest on.
    Nor through `patch.dict`, which clears and refills the whole environment, two system calls
    a variable, for every test.)"""
    from assistant import FileShelf
    before = os.environ.get(FileShelf.FOLDER_ENV)
    os.environ[FileShelf.FOLDER_ENV] = str(tmp_path / "shelf")
    try:
        with patch.object(FileShelf.FileShelf, "_shared", None):
            yield
    finally:
        if before is None:
            os.environ.pop(FileShelf.FOLDER_ENV, None)
        else:
            os.environ[FileShelf.FOLDER_ENV] = before


@pytest.fixture
def shelf(file_shelf_of_the_test):
    """The test's file shelf — the one every command under test puts into and resolves from."""
    from assistant.FileShelf import FileShelf
    return FileShelf.shared()


@pytest.fixture(autouse=True)
def reactivation_clock_stays_out_of_the_tree(tmp_path):
    """cache/reactivation.json is the install's record of when its owner last spoke: every
    request a test sends through the Assistant would overwrite it, so each test gets a scratch one."""
    from assistant import Reactivation
    with patch.object(Reactivation, "STATE_FILE", tmp_path / "reactivation.json"):
        yield


@pytest.fixture(autouse=True)
def photo_exports_stay_out_of_the_tree(tmp_path):
    """cache/photo_exports is the install's: a `//wipe` under test would delete the real one."""
    from assistant.integration import PhotoLibrary
    with patch.object(PhotoLibrary, "EXPORTS_DIR", tmp_path / "photo_exports"):
        yield


@pytest.fixture(autouse=True, scope="session")
def isolated_vault_file(tmp_path_factory):
    """No unit test opens the developer's vault.bin (which the cheap key could not read anyway):
    the Vault singleton gets its own, empty file for the session."""
    common.vault.Vault.VAULT_PATH = tmp_path_factory.mktemp("vault") / "vault.bin"


@pytest.fixture(autouse=True, scope="session")
def isolated_job_home_record(tmp_path_factory):
    """No unit test writes or removes the install's cache/job_home_branch — the record a running
    server keeps while one of its Claude Code jobs has the checkout on a work branch."""
    from assistant.agents import CodeQualityMaintainer
    CodeQualityMaintainer.JOB_HOME_FILE = tmp_path_factory.mktemp("job_home") / "job_home_branch"


@pytest.fixture(autouse=True, scope="session")
def a_machine_that_lacks_nothing_for_a_build():
    """No unit test depends on what the machine it runs on has for a build — Claude Code, its
    usage, gh, a git author: a build command and the Self Improvement health check ask
    `BuildPreflight.check`, which answers "nothing missing" under the suite. A test of what a
    machine lacks patches `check`; the preflight's own tests call the real one, which they keep
    from before this fixture ran (test_build_preflight.py)."""
    from assistant.agents.BuildPreflight import BuildPreflight
    BuildPreflight.check = staticmethod(lambda pull_request=True, credits_max_age=0: BuildPreflight())


@pytest.fixture(autouse=True, scope="session")
def a_machine_whose_git_has_an_author():
    """No unit test depends on the git author of the machine it runs on, or asks its gh who is
    logged in: a Claude Code run adds `CommitAuthor.env()` to its environment — nothing on a
    developer's machine, the gh account's on a CI runner, whose git has no author. The module's
    own tests call the real one, kept from before this fixture ran (test_commit_author.py)."""
    from assistant.agents import CommitAuthor
    CommitAuthor.env = lambda: {}


@pytest.fixture(autouse=True, scope="session")
def a_machine_with_room_for_a_build():
    """No unit test depends on the memory of the machine it runs on: a build command answers
    with a warning on a small one (a CI runner has 7 GB, a laptop 64). A test of the warning
    patches `machine_memory` to the machine it means."""
    from assistant.agents import CodeQualityMaintainer
    CodeQualityMaintainer.machine_memory = lambda: (64 * 1024 ** 3, 0)


@pytest.fixture(autouse=True, scope="session")
def isolated_imessage_chat_state(tmp_path_factory):
    """No unit test reads or writes the install's cache/imessage_chat.json — the iMessage chat's
    cursor into the assistant's own Messages account and its send counts: a transport built
    without a path of its own keeps its state in a scratch file."""
    from interfaces.imessage import ChatState
    ChatState.STATE_PATH = tmp_path_factory.mktemp("imessage_chat") / "imessage_chat.json"


@pytest.fixture(autouse=True, scope="session")
def isolated_check_records(tmp_path_factory):
    """No unit test writes into the install's cache/checks — what the commands of the real
    autonomous checks handed back: a check a test records keeps its files in a scratch folder."""
    from assistant.agents.CheckRecord import CheckRecord
    CheckRecord.FOLDER = tmp_path_factory.mktemp("checks")


@pytest.fixture(autouse=True, scope="session")
def isolated_app_chat_transcript(tmp_path_factory):
    """No unit test reads or writes the install's cache/app_chat.json — what the phones show of
    the owner's chat, with its photos beside it: an app interface the launcher builds keeps its
    transcript in a scratch folder."""
    from interfaces.app import AppInterface
    AppInterface.CACHE_DIR = tmp_path_factory.mktemp("app_chat")


@pytest.fixture(autouse=True, scope="session")
def isolated_imessage_typing_record(tmp_path_factory):
    """No unit test reads or writes the install's cache/imessage_typing_windows.json — the names
    of the dots windows a real host left open: a host built without an indicator of its own
    keeps that record in a scratch file."""
    from common.imessage import LocalMessagesHost
    LocalMessagesHost.TYPING_RECORD = tmp_path_factory.mktemp("imessage_typing") / "imessage_typing_windows.json"


@pytest.fixture(autouse=True, scope="session")
def isolated_local_ai(tmp_path_factory):
    """No unit test reaches this Mac's local AI (common/install/LocalRunner). A runner that names
    no home of its own gets a scratch folder for ~/.omlx — the settings oMLX starts on and 18 GB
    of model live there. And what goes out of the process is refused while it is the real thing:
    Hugging Face (a download of the model), Homebrew's installer (fetched and run on the
    terminal) and the oMLX on port 8000 (a completion loads the model into the developer's
    memory). A test that puts its own `requests.get` / `requests.post` or its own
    `huggingface_hub` entry in place is let through to the method under test."""
    import requests
    from common.install import LocalRunner as module
    scratch = tmp_path_factory.mktemp("omlx_home")
    runner, real_init = module.LocalRunner, module.LocalRunner.__init__
    real_get, real_post = requests.get, requests.post

    def init(self, terminal, env, home=None):
        real_init(self, terminal, env, home or scratch)

    def the_real_hub(name):
        import huggingface_hub
        return getattr(huggingface_hub, name).__module__.startswith("huggingface_hub")

    def guarded(method, is_real, what):
        def guard(self, *args, **kwargs):
            if is_real():
                raise RuntimeError(f"a unit test tried to reach {what}")
            return method(self, *args, **kwargs)
        return guard

    runner.__init__ = init
    runner.files = guarded(runner.files, lambda: the_real_hub("HfApi"), "Hugging Face for the local model's files")
    runner.download = guarded(runner.download, lambda: the_real_hub("snapshot_download"), "Hugging Face for a download of the local model")
    runner.install_brew = guarded(runner.install_brew, lambda: requests.get is real_get, "Homebrew's installer")
    runner.models = guarded(runner.models, lambda: requests.get is real_get, "this Mac's oMLX")
    runner.complete = guarded(runner.complete, lambda: requests.post is real_post, "this Mac's oMLX for a completion")


@pytest.fixture(autouse=True, scope="session")
def isolated_push_relay():
    """No unit test reaches the push relay (push.keep-ai.dev), which would hand Apple a
    notification for whatever token the test made up: `interfaces.app.Push.post` is refused
    while `requests.post` is the real thing. A test of the sender puts its own `post` in its
    place; one that puts its own `requests.post` there is let through to the function under test."""
    import requests
    from interfaces.app import Push
    real_post, to_relay = requests.post, Push.post

    def post(body):
        if requests.post is real_post:
            raise RuntimeError("a unit test tried to reach the push relay")
        return to_relay(body)

    Push.post = post


@pytest.fixture(autouse=True, scope="session")
def isolated_launch_agent(tmp_path_factory):
    """No unit test writes or removes the watchdog's plist in ~/Library/LaunchAgents — launchd
    loads whatever lies there at the next login, whoever wrote it: a `Watchdog.sync` that names
    no plist of its own gets a scratch one, and the log the plist names is beside it."""
    from common import Watchdog
    root = tmp_path_factory.mktemp("launch_agent")
    Watchdog.PLIST = root / "LaunchAgents" / Watchdog.PLIST.name
    Watchdog.OUT_LOG = root / "Logs" / Watchdog.OUT_LOG.name


@pytest.fixture(autouse=True, scope="session")
def isolated_memory_stores(tmp_path_factory):
    """No unit test reads or writes the developer's memory/watchlist and memory/procedures (or
    their log/memory trail, or the curator's dream journals in log/memory — a journal written
    there after 04:00 would make the live server skip the night's curation): the stores'
    default directories are empty ones for the session. A test of the stores passes or
    patches its own tmp_path."""
    from assistant import MemoryGrowth, VoiceCandidates, WatchList
    from assistant.Memos import Memos
    from assistant.Procedures import Procedures
    from assistant.agents import LongTermMemoryCurator
    root = tmp_path_factory.mktemp("memory")
    MemoryGrowth.LOG_DIR = root / "log"
    WatchList.WATCHLIST_DIR, WatchList.LOG_DIR = root / "watchlist", root / "log" / "watchlist"
    Procedures.DIR, Procedures.LOG_DIR = root / "procedures", root / "log" / "procedures"
    Memos.DIR, Memos.LOG_DIR = root / "memos", root / "log" / "memos"
    Procedures.USED_FILE, Memos.USED_FILE = root / "procedures_used.json", root / "memos_used.json"
    VoiceCandidates.CANDIDATES_DIR, VoiceCandidates.LOG_DIR = root / "voice_candidates", root / "log" / "voice_id"
    LongTermMemoryCurator.MEMORY_LOG_DIR = root / "log"


@pytest.fixture(autouse=True, scope="session")
def isolated_database(tmp_path_factory):
    """No unit test opens the developer's live floxy.db: the conftest chdirs to AIServer/, so the
    cwd-relative default would be the real one, and anything reaching the singleton — a launcher
    test's `build()`, StartupTracker, a MessageHistory — would write into it. A test that wants
    the singleton gets a fresh, empty database per worker instead."""
    from common.FloxyDatabase import FloxyDatabase
    FloxyDatabase.DB_PATH = str(tmp_path_factory.mktemp("db") / "floxy.db")
    FloxyDatabase.reset_instance()
    yield
    FloxyDatabase.reset_instance()


@pytest.fixture(autouse=True)
def config_singleton_is_the_module_level_config():
    """`ConfigManager.reset_instance()` (the config tests' fixtures) leaves `get_instance()`
    building a second ConfigManager, while everything that did `from common.ConfigManager import
    config` keeps the first. A later test on that worker then patches `config.get` and code
    reading through `get_instance()` never sees it — it reads the developer's config.yaml
    instead (test_launcher's voice-less boot imported the voice stack that way, depending on
    which tests worksteal had put before it)."""
    import common.ConfigManager as config_module
    yield
    config_module.ConfigManager._instance = config_module.config


@pytest.fixture(autouse=True)
def reset_system_note():
    """Every test starts without a SystemNote history. `floxy_ai_server.build()` installs the
    prompt manager's MessageHistory process-wide and nothing detaches it, so without this a
    later test's `system_note()` (an iCloud 2FA test, say) lands in whatever history the last
    launcher test left behind."""
    from assistant import SystemNote
    SystemNote.set_history(None)
    yield
    SystemNote.set_history(None)


@pytest.fixture(autouse=True)
def no_destination_outlives_its_test():
    """The destination registry is process-wide and its list is counted by the tests of the
    prompt's `{DESTINATIONS}` line: an `owner` a hub left registered (a console transport test
    that never stopped its hub) made the iMessage chat's list one entry longer in whichever
    worker ran both. What a test registered is gone when it ends, stopped or not."""
    from assistant import Destinations
    before = list(Destinations._destinations)
    yield
    with Destinations._lock:
        Destinations._destinations[:] = [d for d in Destinations._destinations if d in before]


@pytest.fixture
def temp_config_file(tmp_path):
    """Create a temporary config file for testing"""
    config_content = """
api_keys:
  openai: test_openai_key
  anthropic: test_anthropic_key
  elevenlabs: test_elevenlabs_key
llm:
  models:
    chatgpt:
      model: gpt-4
voice_cache_size_in_gb: 2
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_content)
    return config_file


@pytest.fixture
def file_logging_enabled(monkeypatch):
    """For a test of something the file-logging gate guards (prompt dumps, command replies,
    images, debug WAVs): opens the gate without starting the LogWriter thread, which would
    otherwise appear on the first log line and stay for the worker's lifetime."""
    monkeypatch.setattr(common.logging, "disable_file_logging", False)
    monkeypatch.setattr(common.logging, "_ensure_writer_started", lambda: None)


@pytest.fixture(autouse=True)
def stop_command_workers(monkeypatch):
    """Every CommandProcessor a test builds (directly or through a DialogManager) gets its worker
    thread stopped afterwards, so no test leaves a thread blocked on command_queue.get()."""
    from assistant.commands.CommandProcessor import CommandProcessor
    built = []
    real_init = CommandProcessor.__init__

    def tracking_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(CommandProcessor, "__init__", tracking_init)
    yield
    for processor in built:
        processor._stop_worker()
        processor.worker_thread.join(timeout=2)


@pytest.fixture(autouse=True)
def reset_assistant_observers():
    """Every test starts with an empty observer hub; subscribe a fake to assert on events."""
    from assistant.AssistantEvents import observers
    observers().clear()
    yield
    observers().clear()


@pytest.fixture(autouse=True)
def reset_notifier():
    """Every test starts with the NullNotifier; a test that wants to see notifications
    installs its own fake via set_notifier() or patch('assistant.Notifier._notifier')."""
    from assistant.Notifier import set_notifier
    set_notifier(None)
    yield
    set_notifier(None)


# The unit suite's wall-clock time is the last worker's finish plus the shutdown, so the two
# hooks below spread the slow tests evenly and make the workers exit fast.
SLOW_TESTS_KEY = "floxy/slow-tests"
SLOW_TEST_SECONDS = 0.05
_durations = {}


WONTFIX_MARKER = "wontfix"


def pytest_itemcollected(item):
    """A `wontfix` test is a non-strict xfail: the test documents a bug the maintainer has decided
    not to fix, so neither the bug staying nor its going away may fail the suite. The agents never
    add the marker (the nightly prompts say so); the test health audit removes it from a test that
    passes, so the record does not outlive the bug."""
    marker = item.get_closest_marker(WONTFIX_MARKER)
    if marker is not None:
        reason = marker.kwargs.get("reason") or (marker.args[0] if marker.args else WONTFIX_MARKER)
        item.add_marker(pytest.mark.xfail(strict=False, reason=f"{WONTFIX_MARKER}: {reason}"))


@pytest.hookimpl(tryfirst=True)
def pytest_report_teststatus(report):
    """A `wontfix` test that still shows its bug is counted as "wontfix", not "xfailed": the summary
    line of a green run should not hold a word a reader — or a grep for "failed" — takes for a
    failure. One that passes stays an XPASS, which is what the test health audit looks for."""
    if report.skipped and str(getattr(report, "wasxfail", "")).startswith(f"{WONTFIX_MARKER}:"):
        return WONTFIX_MARKER, "w", "WONTFIX"


def pytest_collection_modifyitems(session, config, items):
    """Spread the previous run's slow tests through the collection, longest first, each placed
    where its share of the slow time falls. xdist hands every worker a contiguous slice of the
    collection (worksteal then steals contiguous tails), so in file order the 3 s crystal test
    sits at item ~5400 of 6400 and starts when the other workers are nearly done, holding the
    run open, and the slow tests clumped in one file (photos, webaccess) all land on one worker.
    The durations are what the controller cached in pytest_sessionfinish; a fresh checkout runs
    in file order once."""
    cache = getattr(config, "cache", None)
    slow = cache.get(SLOW_TESTS_KEY, {}) if cache else {}
    heavy = sorted((item for item in items if item.nodeid in slow), key=lambda item: -slow[item.nodeid])
    if not heavy:
        return
    rest = [item for item in items if item.nodeid not in slow]
    total = sum(slow[item.nodeid] for item in heavy)
    targets, placed = [], 0.0
    for item in heavy:
        targets.append((int(placed / total * len(rest)), item))
        placed += slow[item.nodeid]
    ordered, next_target = [], 0
    for index, item in enumerate(rest):
        while next_target < len(targets) and targets[next_target][0] <= index:
            ordered.append(targets[next_target][1])
            next_target += 1
        ordered.append(item)
    ordered.extend(item for _, item in targets[next_target:])
    items[:] = ordered


def pytest_collection_finish(session):
    """The collected heap goes into the permanent generation, so the collections the tests
    trigger walk only what the tests allocate; the higher threshold makes those rarer too.
    Together ~1 s of the wall time."""
    gc.freeze()
    gc.set_threshold(50000, 20, 100)
    gc.enable()


def pytest_runtest_logreport(report):
    """Only the test's own time counts as slow, never its setup: the setup of the first test of a
    module is the module's shared fixture (a node run, 0.12 s), and a test moved away from its
    module for it pays the fixture again where it lands — until every test of the push relay's
    file was "slow" and each started a node of its own."""
    if report.when == "call":
        _durations[report.nodeid] = report.duration


def pytest_sessionfinish(session):
    """Nothing in the heap (every module, 6400 items, their fixtures) is used after the last
    test, yet pytest's unraisable-exception hook collects it five times at unconfigure and the
    interpreter once more at exit: ~0.5 s per worker, which the controller waits for. Freezing
    it into the permanent generation the collector skips makes both passes free. The price is
    that an unawaited coroutine left in the last test's garbage is no longer reported at exit.
    The controller (or the single process of a `-n 0` run) also records the slow tests for the
    next run's ordering."""
    gc.freeze()
    cache = getattr(session.config, "cache", None)
    if hasattr(session.config, "workerinput") or cache is None:
        return
    slow = cache.get(SLOW_TESTS_KEY, {})
    for nodeid, seconds in _durations.items():
        if seconds >= SLOW_TEST_SECONDS:
            slow[nodeid] = round(seconds, 3)
        else:
            slow.pop(nodeid, None)
    cache.set(SLOW_TESTS_KEY, slow)
