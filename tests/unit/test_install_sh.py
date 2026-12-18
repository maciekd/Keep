"""Tests for install.sh's decision logic: the pip progress read off pip's own log, the
hand-over to the steps Python does (src/common/install: the AI model and config.yaml, tested in
tests/unit/common/install) and the state machine around the checkout (fresh clone, upgrade,
refused directories).

The script's functions are sourced without the trailing `main "$@"` call and driven
one at a time. Stdout is a pipe, so the spinner (a background subshell) is off and
the output is plain text. `curl` and the terminal prompt `ask` are bash functions
sourced before the call (see test_start_sh.py for why functions, not executables);
the repository tests run real git against a throwaway origin in tmp_path.

Either system's branch runs on either system: `KEEP_OS` names it, and the harness pins the Mac's
unless a test asks for Linux. Whatever the Linux branch would do to the machine — `sudo`,
`apt-get`, `dpkg-query`, `apt-cache`, `systemctl`, `loginctl` — is a function of the harness
answering from files in tmp_path, sourced before every call whichever system is asked for: no
test reaches the real one. The same goes for what installs Chrome on a Mac (`hdiutil`, `codesign`,
`ditto`), and the folders a browser is looked for in are tmp_path's, so the machine's own Chrome
is neither found nor replaced. The `keep` launcher goes into a `.local/bin` of tmp_path's too.
"""
import json
import os
import re
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml


from .git_sandbox import History, empty_repo, git, git_env, spawn
from .test_start_sh import UNIT_SAFE_NAMES, UNIT_UNSAFE_NAMES
from .test_role_sh import REFUSED_CONFIGS, ROLE_SH, SATELLITE_CONFIGS, SERVER_CONFIGS, UNREADABLE_CONFIGS, python_reading

INSTALL_SH = Path(__file__).resolve().parents[2] / 'install.sh'
# Executables a test hands the installer are checked in and told where to record by a variable:
# macOS assesses a freshly written one on its first run, ~130 ms a file.
DOUBLES = Path(__file__).parent / 'data' / 'install_sh'
REPO = INSTALL_SH.parent
# `python_steps` as install.sh has it, but for the Python and the tree: this suite's own, on the
# harness's KEEP_DIR. In a session of its own, so that it has no terminal to ask on whatever pytest
# was started from. The steps run here reach no network: `requests` is the refusal in NO_NETWORK,
# where the real package's import was most of the process's time.
NO_NETWORK = DOUBLES / 'no_network'
REAL_PYTHON_STEPS = (
    'python_steps() {\n'
    '  KEEP_DIR="$KEEP_DIR" KEEP_INSTALL_BRANCH="$BRANCH" KEEP_INSTALL_ROLE="$ROLE" KEEP_INSTALL_LOG="$LOG" \\\n'
    '    KEEP_INSTALL_TELEMETRY_ID="$TELEMETRY_ID" KEEP_INSTALL_STEP="$STEP" KEEP_INSTALL_STEPS="$TOTAL_STEPS" \\\n'
    f'    PYTHONPATH="{NO_NETWORK}:{REPO}/src" "{sys.executable}" -P -c \'import os, runpy; os.setsid(); '
    'runpy.run_module("common.install", run_name="__main__")\' </dev/null\n'
    '}\n')
BAR_RE = re.compile(r'^([█░]*) +(\d+)%(?: · [^·]* left)? · (.*)$')
BAR_CELLS = 16      # a fresh Terminal window is 80 columns: the bar leaves room for what the line says
MAC, LINUX = 'Darwin', 'Linux'      # as `uname -s` names them, and KEEP_OS
UBUNTU = 'PRETTY_NAME="Ubuntu 24.04.1 LTS"\nNAME="Ubuntu"\nVERSION_ID="24.04"\nID=ubuntu\nID_LIKE=debian\n'
DEBIAN = 'PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\nNAME="Debian GNU/Linux"\nVERSION_ID="12"\nID=debian\n'
MINT = 'PRETTY_NAME="Linux Mint 22"\nVERSION_ID="22"\nID=linuxmint\nID_LIKE="ubuntu debian"\n'
FEDORA = 'PRETTY_NAME="Fedora Linux 41 (Server Edition)"\nVERSION_ID=41\nID=fedora\n'
BROWSERS = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']
CHROME_APP = 'Google Chrome.app'
CHROME_BINARY = f'{CHROME_APP}/Contents/MacOS/Google Chrome'


def machine_stubs(d: Path) -> str:
    """The Linux machine as bash functions. `installed` lists the packages dpkg has; `sudo` runs
    nothing: an `apt-get install` handed to it adds the named packages to that list. A command
    named in `absent` is not found by `command -v`, whatever the real machine has.

    The lists are read with bash's own `read`, never a grep: the installer asks dpkg about every
    package under two names, three times over in a run that installs something, and a process for
    each answer was most of such a test's time."""
    return f"""
listed() {{
    local line
    [ -f "$2" ] || return 1
    while IFS= read -r line; do [ "$line" != "$1" ] || return 0; done < "$2"
    return 1
}}
command() {{
    if [ "$1" = -v ] && listed "$2" "{d}/absent"; then return 1; fi
    builtin command "$@"
}}
sudo() {{
    echo "$*" >> "{d}/sudo_calls"
    case " $* " in *" -v "*) [ ! -f "{d}/sudo_needs_password" ]; return ;; esac
    if [ -f "{d}/apt_fails" ]; then echo "E: Unable to locate package"; return 100; fi
    if [ -f "{d}/apt_broken" ]; then echo "E: dpkg was interrupted"; return 100; fi
    case " $* " in *" update "*) rm -f "{d}/apt_lists_empty"; return ;; esac
    if [ -f "{d}/apt_lists_empty" ]; then echo "E: Unable to locate package"; return 100; fi
    local a installing=""
    for a in "$@"; do
        if [ -n "$installing" ]; then case "$a" in -*) ;; *) echo "$a" >> "{d}/installed" ;; esac; fi
        [ "$a" != install ] || installing=1
    done
}}
apt-get() {{ echo "$*" >> "{d}/apt_get_calls"; return 1; }}
dpkg-query() {{
    local name; for name in "$@"; do :; done
    listed "$name" "{d}/installed" && printf installed
}}
apt-cache() {{
    if [ -f "{d}/apt_offers_python" ] && [ ! -f "{d}/apt_lists_empty" ]; then echo "  Candidate: 3.12.3-1ubuntu0.5"; else echo "  Candidate: (none)"; fi
}}
systemctl() {{
    echo "$*" >> "{d}/systemctl_calls"
    [ ! -f "{d}/no_user_systemd" ] || {{ echo "Failed to connect to bus: No medium found" >&2; return 1; }}
}}
loginctl() {{ echo "$*" >> "{d}/loginctl_calls"; [ ! -f "{d}/linger_refused" ]; }}
hdiutil() {{
    echo "$*" >> "{d}/hdiutil_calls"
    [ "$1" = attach ] || return 0
    local prev="" a
    for a in "$@"; do
        [ "$prev" != -mountpoint ] || {{ mkdir -p "$a/{CHROME_APP}/Contents/MacOS"; : > "$a/{CHROME_BINARY}"; chmod +x "$a/{CHROME_BINARY}"; }}
        prev=$a
    done
}}
codesign() {{ echo "$*" >> "{d}/codesign_calls"; [ ! -f "{d}/not_googles" ]; }}
ditto() {{ echo "$*" >> "{d}/ditto_calls"; cp -R "$1" "$2"; }}
"""


class InstallShHarness:
    def __init__(self, tmp_path: Path):
        self.dir = tmp_path
        text = INSTALL_SH.read_text()
        assert text.endswith('main "$@"\n'), "install.sh no longer ends with the main call"
        self.fns = tmp_path / 'install_fns.sh'
        self.fns.write_text(text[:-len('main "$@"\n')])
        self.keep_dir = tmp_path / 'Keep'
        self.log = tmp_path / 'install.log'
        self.curl_calls = tmp_path / 'curl_calls'
        self.asked = tmp_path / 'asked'
        self.answers = None
        self.system_apps = tmp_path / 'Applications'
        self.user_apps = tmp_path / 'home' / 'Applications'
        self.snap_bin = tmp_path / 'snap' / 'bin'
        self.home = tmp_path / 'home'
        self.bin_dir = self.home / '.local' / 'bin'
        self.os_release = tmp_path / 'os-release'
        self.os_release.write_text(UBUNTU)
        self.set_curl(('200', ''))

    def flag(self, name: str):
        """One of the files the machine's stubs answer by: `no_user_systemd`, `apt_fails`, …"""
        (self.dir / name).write_text('')

    def installed(self, *packages: str):
        (self.dir / 'installed').write_text(''.join(f'{name}\n' for name in packages))

    def absent(self, *commands: str):
        """Commands `command -v` does not find."""
        with (self.dir / 'absent').open('a') as f:
            f.write(''.join(f'{name}\n' for name in commands))

    def calls(self, tool: str) -> list[str]:
        path = self.dir / f'{tool}_calls'
        return path.read_text().splitlines() if path.exists() else []

    @property
    def apt_installs(self) -> list[list[str]]:
        """The packages of every `apt-get install` handed to sudo."""
        return [call.split('--no-install-recommends ', 1)[1].split() for call in self.calls('sudo') if ' install ' in call]

    def set_curl(self, *responses: tuple[str, str]):
        """What successive curl calls answer, as (status, body) pairs; the last one repeats."""
        for n, (code, body) in enumerate(responses, 1):
            (self.dir / f'curl_{n}.code').write_text(code)
            (self.dir / f'curl_{n}.body').write_text(body)
        (self.dir / 'curl_count').write_text(f'{len(responses)}\n')

    def set_curl_code(self, code: str):
        self.set_curl((code, ''))

    def set_answers(self, *lines: str):
        """What the user types at successive prompts; the prompt is recorded in `asked`."""
        self.answers = self.dir / 'answers'
        self.answers.write_text(''.join(f'{line}\n' for line in lines))

    def run(self, script: str, repo_url: str = '', no_terminal: bool = False, **env) -> subprocess.CompletedProcess:
        """`no_terminal`: in a session of its own, so the script has no controlling terminal
        whatever pytest was started from — ssh without -t, launchd."""
        prelude = (
            f'source "{self.fns}"\n'
            f'KEEP_DIR="{self.keep_dir}"; LOG="{self.log}"; REPO_URL="{repo_url}"; BRANCH=master\n'
            'STEP_NAME=test; STEP=0; TOTAL_STEPS=9; ROLE=server; TELEMETRY_ID=""\n'
            'PY=""; CHILD_PID=""; SPINNER_PID=""; SPINNER_STATUS=""\n'
            'init_ui; TTY=""\n'
            f'OS_RELEASE="{self.os_release}"; CPUINFO="{self.dir}/cpuinfo"; MEMINFO="{self.dir}/meminfo"\n'
            f'SYSTEM_APPS="{self.system_apps}"; USER_APPS="{self.user_apps}"; SNAP_BIN="{self.snap_bin}"\n'
            f'BIN_DIR="{self.bin_dir}"; ARM_BREW="{self.dir}/opt/homebrew/bin/brew"\n'
            + machine_stubs(self.dir) +
            # The n-th call answers with curl_<n>.code and, for its -o target, curl_<n>.body.
            f'curl() {{ echo "$*" >> "{self.curl_calls}"; local n prev="" a\n'
            f'  n=0; [ ! -f "{self.dir}/curl_n" ] || read -r n < "{self.dir}/curl_n"; n=$((n + 1)); echo "$n" > "{self.dir}/curl_n"\n'
            f'  local count; read -r count < "{self.dir}/curl_count"; [ "$n" -le "$count" ] || n=$count\n'
            f'  for a in "$@"; do [ "$prev" = -o ] && cat "{self.dir}/curl_$n.body" > "$a"; prev=$a; done\n'
            f'  printf "%s" "$(< "{self.dir}/curl_$n.code")"; }}\n')
        if self.answers:
            prelude += (
                f'exec 7< "{self.answers}"\n'
                f'ask() {{ echo "$1" >> "{self.asked}"; IFS= read -r "$2" <&7 || eval "$2=\'\'"; }}\n')
        run_env = {k: v for k, v in git_env().items() if k != 'ANTHROPIC_API_KEY'}
        run_env['KEEP_OS'] = MAC
        run_env.update(env)
        return spawn(['bash', '-c', prelude + script], env=run_env, timeout=30, start_new_session=no_terminal)

    @property
    def prompts(self) -> list[str]:
        return self.asked.read_text().splitlines() if self.asked.exists() else []


@pytest.fixture
def harness(tmp_path):
    return InstallShHarness(tmp_path)


PIP_RESOLVING = (
    'Collecting anthropic\n'
    '  Downloading anthropic-0.40.0-py3-none-any.whl.metadata (2 kB)\n'
    'Collecting numpy\n'
    '  Downloading numpy-2.1.0-cp312-cp312-macosx_14_0_arm64.whl.metadata (60 kB)\n')
PIP_DOWNLOADING = PIP_RESOLVING + (
    'Downloading anthropic-0.40.0-py3-none-any.whl (280 kB)\n'
    'Downloading numpy-2.1.0-cp312-cp312-macosx_14_0_arm64.whl (13.5 MB)\n')
PIP_BUILDING = PIP_DOWNLOADING + 'Building wheels for collected packages: pyaudio\n'
PIP_UNPACKING = PIP_BUILDING + 'Installing collected packages: anthropic, numpy, pyaudio\n'


class TestPipStatus:
    """pip only reveals the package total at the end, so the bar is scaled by an expected
    count and spans two passes: metadata resolution ("Collecting", one per package) and
    the wheel downloads (unindented "Downloading", one per package). The 40 s bug this
    guards against: counting one pass only, the bar sat at 100% for the whole download."""

    def raw(self, harness, log: str, expected: int, offset: int = 1) -> str:
        harness.log.write_text(log)
        result = harness.run(f'pip_status {offset} {expected}')
        assert result.returncode == 0, result.stderr
        return result.stdout

    def status(self, harness, log: str, expected: int, offset: int = 1) -> tuple[int, str]:
        out = self.raw(harness, log, expected, offset)
        match = BAR_RE.match(out)
        assert match, f"no progress bar in {out!r}"
        bar, percent, text = match.groups()
        assert len(bar) == BAR_CELLS, f"bar is not {BAR_CELLS} cells wide: {bar!r}"
        assert bar.count('█') == int(percent) * BAR_CELLS // 100, f"the bar and its percentage disagree: {out!r}"
        return bar.count('█'), text

    def test_resolving_pass_fills_the_first_half(self, harness):
        # 2 of 4 expected packages resolved, none downloaded: 2 of 8 units → a quarter of the cells.
        # The indented metadata downloads of the resolve pass must not count as wheels.
        assert self.status(harness, PIP_RESOLVING, expected=4) == (BAR_CELLS // 4, 'resolving 2 packages')

    def test_download_pass_names_the_wheel_and_fills_the_second_half(self, harness):
        assert self.status(harness, PIP_DOWNLOADING, expected=4) == (BAR_CELLS // 2, 'downloading numpy 2.1.0 (13.5 MB)')

    def test_more_packages_than_expected_never_overflow_the_bar(self, harness):
        filled, _ = self.status(harness, PIP_DOWNLOADING, expected=1)
        assert filled == BAR_CELLS

    def test_build_and_unpack_passes_show_as_words(self, harness):
        # pip prints nothing per package in these passes, so a bar would only stand still.
        assert self.raw(harness, PIP_BUILDING, expected=4) == 'building source packages'
        assert self.raw(harness, PIP_UNPACKING, expected=4) == 'unpacking 3 packages'

    def test_offset_ignores_what_the_log_held_before_the_pip_step(self, harness):
        earlier = 'Collecting pip\nDownloading pip-24.2-py3-none-any.whl (1.8 MB)\n'
        _, text = self.status(harness, earlier + PIP_RESOLVING, expected=4, offset=len(earlier) + 1)
        assert text == 'resolving 2 packages'

    def test_the_time_left_follows_from_the_pace_so_far(self, harness):
        """Half done after 100 seconds: about as long again. The third argument is the bash
        SECONDS the pip step started at."""
        harness.log.write_text(PIP_DOWNLOADING)
        result = harness.run('SECONDS=130; pip_status 1 4 30')
        assert result.returncode == 0, result.stderr
        assert '50%' in result.stdout and '2 min left' in result.stdout

    def test_no_time_is_promised_in_the_first_seconds(self, harness):
        harness.log.write_text(PIP_DOWNLOADING)
        assert 'left' not in harness.run('SECONDS=33; pip_status 1 4 30').stdout

    def test_the_line_carries_no_colour_codes(self, harness):
        """The spinner clips its line to the terminal's width by counting characters."""
        harness.log.write_text(PIP_DOWNLOADING + 'Receiving objects:  53% (4/8)\r')
        colours = 'C_CYAN=$(printf "\\033[36m"); C_DIM=$(printf "\\033[2m"); C_RESET=$(printf "\\033[0m"); '
        result = harness.run(colours + 'pip_status 1 4; echo; clone_status')
        assert result.returncode == 0, result.stderr
        assert result.stdout.count('█') == BAR_CELLS and '\033' not in result.stdout


class TestTheBarsOfTheSpinnerLine:
    """`progress_bar`, `time_left` and `clone_status`: what the spinner shows beside its label
    while git clones and pip installs."""

    @pytest.mark.parametrize('percent, filled', [(0, 0), (4, 0), (50, 8), (53, 8), (99, 15), (100, 16), (140, 16)])
    def test_the_bar_keeps_its_width(self, harness, percent, filled):
        bar = harness.run(f'progress_bar {percent}').stdout
        assert (bar.count('█'), bar.count('░')) == (filled, BAR_CELLS - filled)

    @pytest.mark.parametrize('percent, elapsed, said', [(50, 100, '2 min'), (25, 100, '5 min'), (90, 90, 'minute'), (50, 2000, '33 min')])
    def test_the_time_left_is_what_the_pace_so_far_leaves(self, harness, percent, elapsed, said):
        assert said in harness.run(f'time_left {percent} {elapsed}').stdout

    @pytest.mark.parametrize('percent, elapsed', [(5, 100), (50, 5), (100, 300), (0, 300)],
                             ids=['too little done to tell', 'too early to tell', 'done', 'nothing done'])
    def test_no_time_is_guessed_where_there_is_nothing_to_tell_it_from(self, harness, percent, elapsed):
        result = harness.run(f'time_left {percent} {elapsed}; echo "status=$?"')
        assert result.stdout == 'status=0\n'

    @pytest.mark.parametrize('progress, percent, phase', [
        ('Receiving objects:  12% (1/8)\rReceiving objects:  53% (4/8), 1.20 MiB | 3.00 MiB/s\r', 53, 'receiving objects'),
        ('remote: Counting objects: 100% (8/8), done.\nremote: Compressing objects:  40% (2/5)\r', 40, 'compressing objects'),
        ('Receiving objects: 100% (8/8), done.\nResolving deltas:   7% (1/14)\r', 7, 'resolving deltas'),
    ], ids=['receiving', 'the remote compressing', 'the phase after'])
    def test_the_clone_is_as_far_as_gits_last_progress_line_says(self, harness, progress, percent, phase):
        """Contract with `git clone --progress`: "<phase>: <n>% (…)", redrawn with a carriage return."""
        harness.log.write_text("--- git clone (release): git clone --progress\nCloning into '/Users/marcus/Keep'...\n" + progress)
        result = harness.run('clone_status')
        assert result.returncode == 0, result.stderr
        assert result.stdout.count('█') == percent * BAR_CELLS // 100 and f'{phase} {percent}%' in result.stdout

    @pytest.mark.parametrize('log', ["Cloning into '/Users/marcus/Keep'...\n", ''], ids=['before the first progress line', 'an empty log'])
    def test_a_clone_that_has_not_reported_yet_shows_no_bar(self, harness, log):
        harness.log.write_text(log)
        result = harness.run('clone_status; echo "status=$?"')
        assert result.stdout == 'status=0\n'


INSTALL_ID = '11111111-2222-4333-8444-555555555555'
ACCENT_NAMES = ('GREEN', 'RED', 'YELLOW', 'CYAN')


class TestTheTerminalsWidth:
    """`term_cols`: the width the spinner clips its line to, asked the way the spinner asks —
    inside a capture, with stderr thrown away. `tput cols` answers 80 there on any terminal."""

    @staticmethod
    def told(columns=None) -> str:
        """What `term_cols` says in a process whose terminal is `columns` wide, or that has none."""
        import fcntl, struct, termios
        function = re.search(r'^term_cols\(\) \{\n.*?^\}\n', INSTALL_SH.read_text(), re.S | re.M).group(0)
        if columns is None:
            claim, fds = os.setsid, []
        else:
            master, slave = os.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 24, columns, 0, 0))
            fds = [master, slave]

            def claim():
                os.setsid()
                fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
        try:
            return subprocess.run(['/bin/bash', '-c', f'{function}echo "$(term_cols)"'], preexec_fn=claim, pass_fds=fds[1:],
                                  stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, text=True, timeout=30).stdout.strip()
        finally:
            for fd in fds:
                os.close(fd)

    @pytest.mark.parametrize('columns', [132, 60])
    def test_it_is_the_terminals_own_width_wider_or_narrower_than_80(self, columns):
        assert self.told(columns) == str(columns)

    def test_a_terminal_that_reports_no_width_counts_as_80(self):
        assert self.told(0) == '80'

    def test_without_a_terminal_it_is_80_and_nothing_is_said(self):
        assert self.told() == '80'

    def test_the_spinner_asks_it_and_not_tput(self):
        spinner = re.search(r'^start_spinner\(\) \{\n.*?^\}\n', INSTALL_SH.read_text(), re.S | re.M).group(0)
        assert 'term_cols' in spinner and 'tput cols' not in spinner


class TestThePalette:
    """Contract with src/common/Palette.py: install.sh runs before there is a checkout, so it
    carries its own copy of the accents it draws in, at each colour depth — the same ones
    common/install/Terminal.py draws the Python steps in."""

    INIT_UI = INSTALL_SH.read_text().split('\ninit_ui() {', 1)[1].split('\n}\n', 1)[0]

    def carried(self, pattern: str) -> dict:
        return {name: value for name, value in re.findall(r"C_([A-Z]+)=\$'\\033\[" + pattern + "m'", self.INIT_UI)}

    def test_with_every_colour_the_accents_are_the_palettes_own(self):
        from common import Palette
        assert self.carried(r'38;2;(\d+;\d+;\d+)') == {name: '{};{};{}'.format(*getattr(Palette, name)) for name in ACCENT_NAMES}

    def test_with_256_colours_they_are_the_nearest_of_them(self):
        from common import Palette
        assert self.carried(r'38;5;(\d+)') == {name: str(Palette.nearest_256(getattr(Palette, name))) for name in ACCENT_NAMES}

    def test_the_plain_colours_under_that_are_the_ones_python_falls_back_to(self):
        from common.install.Terminal import ACCENTS
        assert self.carried(r'(3\d)') == {name.upper(): basic for name, (_, basic) in ACCENTS.items()}

    @pytest.mark.parametrize('env, code', [
        ({'TERM': 'xterm-256color', 'COLORTERM': 'truecolor'}, '38;2;'), ({'TERM': 'xterm-256color', 'COLORTERM': '24bit'}, '38;2;'),
        ({'TERM': 'xterm-256color', 'COLORTERM': ''}, '38;5;'), ({'TERM': 'xterm', 'COLORTERM': ''}, '[32m'),
    ], ids=['truecolor', '24bit', 'Terminal before macOS 26', 'a terminal of 16'])
    def test_the_depth_is_chosen_as_python_chooses_it(self, env, code):
        """The same variables give the same depth in `Terminal._depth`."""
        from common.install.Terminal import BASIC, CUBE, TRUE_COLOUR, Terminal
        script = ('init_ui() {' + self.INIT_UI.replace('[ -t 1 ]', 'true') + '\n}\ninit_ui; printf "%s" "$C_GREEN"')
        drawn = spawn(['bash', '-c', script], env={'PATH': os.environ['PATH'], **env}, timeout=30).stdout
        assert code in drawn
        assert Terminal._depth(env) == {'38;2;': TRUE_COLOUR, '38;5;': CUBE, '[32m': BASIC}[code]

    def test_a_pipe_gets_no_colour_whatever_the_terminal_claims(self, harness):
        result = harness.run('printf "%s" "[$C_GREEN$C_CYAN$C_BOLD]"', TERM='xterm-256color', COLORTERM='truecolor')
        assert result.stdout == '[]'


def failed_event(harness) -> dict:
    """The one event the run posted."""
    (line,) = harness.curl_calls.read_text().splitlines()
    return json.loads(re.search(r'-d (\{.*\}) https://', line).group(1))


class TestConfigure:
    """`configure`: the hand-over to the steps Python does. What comes back is the exit status —
    and, after a failure Python has already shown, the step and the reason on the log's last two
    lines, which is what the install report carries."""

    @pytest.mark.parametrize('role, counted', [('server', 2), ('imessage_satellite', 1)])
    def test_a_finished_run_moves_the_step_counter_past_the_steps_python_printed(self, harness, role, counted):
        result = harness.run(f'ROLE={role}; STEP=6; python_steps() {{ return 0; }}; configure; echo "step=$STEP"')
        assert result.returncode == 0, result.stdout
        assert result.stdout.endswith(f'step={6 + counted}\n')

    def test_a_failure_python_showed_is_reported_by_its_step_and_reason_and_not_shown_again(self, harness):
        result = harness.run(
            f'TELEMETRY_ID={INSTALL_ID}\n'
            'python_steps() { printf "FAILED in step: Anthropic API key\\nFAILED: No valid API key after 3 attempts.\\n" >> "$LOG"; return 1; }\n'
            'configure; echo went-on')
        assert result.returncode == 1
        assert 'went-on' not in result.stdout
        event = failed_event(harness)
        assert event['event'] == 'install_failed'
        assert event['properties']['step'] == 'Anthropic API key'
        assert event['properties']['reason'] == 'No valid API key after 3 attempts.'
        assert 'No valid API key' not in result.stdout, "the failure Python printed is printed a second time"
        assert str(harness.log) in result.stdout and 'Re-run' in result.stdout

    REPORTING = ('python_steps() { printf "report: ai_offered=yes\nreport: ai_choice=local\n'
                 'report: ai_fallback=oMLX does not answer on port 8000.\nreport: ai_setup_s=312\nreport: owner=Marcus\n" >> "$LOG"; return %d; }\n')

    def test_what_python_logged_for_the_report_goes_out_with_the_finished_install(self, harness):
        """Only this run's lines, and only the ai_ facts: the log still holds an earlier run's."""
        harness.log.write_text('report: ai_choice=cloud\nreport: ai_offered=memory\n')
        result = harness.run(f'TELEMETRY_ID={INSTALL_ID}\n' + self.REPORTING % 0
                             + 'configure; telemetry_event install_finished ${REPORT[@]+"${REPORT[@]}"}')
        assert result.returncode == 0, result.stdout + result.stderr
        properties = failed_event(harness)['properties']
        assert properties['ai_offered'] == 'yes' and properties['ai_choice'] == 'local'
        assert properties['ai_fallback'] == 'oMLX does not answer on port 8000.' and properties['ai_setup_s'] == 312
        assert 'owner' not in properties

    def test_what_python_logged_for_the_report_goes_out_with_the_failed_install_too(self, harness):
        result = harness.run(f'TELEMETRY_ID={INSTALL_ID}\n'
                             + (self.REPORTING % 1).replace('return 1', 'printf "FAILED in step: AI model\nFAILED: No terminal to ask on.\n" >> "$LOG"; return 1')
                             + 'configure')
        assert result.returncode == 1
        event = failed_event(harness)
        assert event['event'] == 'install_failed' and event['properties']['step'] == 'AI model'
        assert event['properties']['ai_choice'] == 'local' and event['properties']['ai_setup_s'] == 312

    def test_a_python_that_died_without_a_word_fails_with_the_installers_own(self, harness):
        """A crash before the package's own handling: the log may still end with an earlier run's lines."""
        result = harness.run(f'TELEMETRY_ID={INSTALL_ID}\n'
                             'python_steps() { echo "Traceback (most recent call last):" >> "$LOG"; return 3; }\n'
                             'trap on_error ERR; configure; echo went-on')
        assert result.returncode == 1
        assert 'went-on' not in result.stdout and 'Unexpected error' not in result.stdout
        event = failed_event(harness)
        assert event['event'] == 'install_failed' and event['properties']['reason']
        assert '✖' in result.stdout, "nothing on the screen says the install failed"

    def test_ctrl_c_in_the_python_steps_is_an_interrupted_install_not_a_failed_step(self, harness):
        result = harness.run(f'TELEMETRY_ID={INSTALL_ID}; python_steps() {{ return 130; }}; configure; echo went-on')
        assert result.returncode == 130
        assert 'went-on' not in result.stdout
        assert failed_event(harness)['properties']['reason'] == 'interrupted'

    def test_the_real_steps_fail_through_configure_as_they_would_at_an_install(self, harness):
        """End to end with the real package: a satellite whose KEEP_LAN_ACCESS is no answer."""
        harness.keep_dir.mkdir()
        result = harness.run(f'TELEMETRY_ID={INSTALL_ID}; ROLE=imessage_satellite; TOTAL_STEPS=7; STEP=6\n'
                             + REAL_PYTHON_STEPS + 'configure', KEEP_LAN_ACCESS='maybe')
        assert result.returncode == 1
        assert result.stdout.count('KEEP_LAN_ACCESS=maybe') == 1
        event = failed_event(harness)
        assert event['properties']['step'] == 'Configuration' and 'KEEP_LAN_ACCESS' in event['properties']['reason']
        assert not (harness.keep_dir / 'config.yaml').exists()


class TestPythonSteps:
    """`python_steps`: the one call into Python, with what the installer knows in the environment."""

    def handed_over(self, harness, script: str = 'python_steps', **env) -> tuple[subprocess.CompletedProcess, dict]:
        venv = harness.keep_dir / '.venv' / 'bin'
        venv.mkdir(parents=True)
        (venv / 'python').symlink_to(DOUBLES / 'python')
        record = harness.dir / 'python_call'
        result = harness.run(f'BRANCH=release; ROLE=imessage_satellite; TELEMETRY_ID={INSTALL_ID}; STEP=6; TOTAL_STEPS=7\n'
                             + script, KEEP_TEST_PYTHON=str(record), **env)
        return result, dict(line.split('=', 1) for line in record.read_text().splitlines())

    def test_the_installs_own_python_runs_the_package_on_the_installs_own_tree(self, harness):
        """Contract with src/common/install/__main__.py, which reads these variables."""
        result, call = self.handed_over(harness)
        assert result.returncode == 0, result.stdout
        assert call['args'].endswith('-m common.install')
        assert '-P' in call['args'].split(), "the folder the installer was started in could shadow `common`"
        assert call['PYTHONPATH'] == f'{harness.keep_dir}/src'
        assert call['KEEP_DIR'] == str(harness.keep_dir) and call['KEEP_INSTALL_LOG'] == str(harness.log)
        assert (call['KEEP_INSTALL_BRANCH'], call['KEEP_INSTALL_ROLE']) == ('release', 'imessage_satellite')
        assert call['KEEP_INSTALL_TELEMETRY_ID'] == INSTALL_ID
        assert (call['KEEP_INSTALL_STEP'], call['KEEP_INSTALL_STEPS']) == ('6', '7')

    def test_what_the_user_set_for_the_ai_model_reaches_python(self, harness):
        """Contract with common/install/AiChoice.py, which reads KEEP_AI; install.sh only passes
        its environment on."""
        _, call = self.handed_over(harness, KEEP_AI='local')
        assert call['KEEP_AI'] == 'local'

    def test_python_is_not_given_the_pipe_the_script_came_through(self, harness):
        """curl | bash: stdin is the script. Whatever reads it must not be the installer's Python.
        The script is a here-string and not an `echo |`: Python reads nothing, so it can be gone
        before the echo writes, and under `pipefail` the echo's SIGPIPE is the pipeline's status."""
        result, call = self.handed_over(harness, script='python_steps <<< "a line of the script"')
        assert result.returncode == 0, result.stdout
        assert call['stdin'] == 'empty'

    def test_its_exit_status_is_what_configure_gets(self, harness):
        result, _ = self.handed_over(harness, script='python_steps || echo "status=$?"', KEEP_TEST_PYTHON_EXIT='4')
        assert result.stdout.endswith('status=4\n')


class TestWhetherThereIsATerminal:
    """`ssh mini 'curl ... | bash'`: /dev/tty is there, readable and writable, and cannot be
    opened. Taking it for a terminal made the first question the end of the install."""

    SHOW = 'init_ui; printf "TTY=[%s]" "$TTY"'

    def test_a_process_without_a_controlling_terminal_has_none_to_ask_on(self, harness):
        result = harness.run(self.SHOW, no_terminal=True)
        assert result.returncode == 0, result.stdout
        assert result.stdout.endswith('TTY=[]')

    def test_a_terminal_that_can_be_opened_is_the_one_to_ask_on(self, harness):
        """`pty.spawn` gives the installer a pseudo-terminal of its own as the controlling one —
        from a Python of its own, so that the worker, which has threads, does not fork."""
        command = f'source "{harness.fns}"; {self.SHOW}'
        result = subprocess.run([sys.executable, '-c', 'import pty, sys; pty.spawn(sys.argv[1:])', '/bin/bash', '-c', command],
                                capture_output=True, text=True, stdin=subprocess.DEVNULL, start_new_session=True, timeout=30)
        assert result.stdout.endswith('TTY=[/dev/tty]'), result.stdout + result.stderr

    def test_a_satellite_installs_without_a_terminal_and_answers_this_mac_only(self, harness):
        """The summary asks nobody anything and has its tests in TestSatelliteInstall: left out here,
        where a session of its own makes the run a fork of the worker and the dearest of the file."""
        main_on_the_real_terminal_check = MAIN.replace('init_ui() { real_init_ui; TTY=""; }\n', 'summary() { :; }\n')
        result = harness.run(main_on_the_real_terminal_check, no_terminal=True, KEEP_ROLE=SATELLITE, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        config = yaml.safe_load((harness.keep_dir / 'config.yaml').read_text())
        assert config['imessage_satellite']['lan_access'] is False

    def test_a_server_install_without_a_terminal_names_the_way_out_instead_of_dying_on_its_question(self, harness):
        harness.keep_dir.mkdir()
        harness.home.mkdir(parents=True, exist_ok=True)      # the gate for local AI looks under ~/.omlx
        result = harness.run(REAL_PYTHON_STEPS + 'trap on_error ERR; init_ui; configure', no_terminal=True, HOME=str(harness.home))
        assert result.returncode == 1
        assert 'ANTHROPIC_API_KEY' in result.stdout or 'environment' in result.stdout
        assert 'Unexpected error' not in result.stdout


FIRST = {'readme.md': 'Keep\n', '.gitignore': 'log/\n'}


def make_origin(path: Path) -> History:
    """A throwaway upstream on `master`, ignoring log/ like the real repository does — the
    installer's own log lives inside the checkout and must not count as a local change."""
    history = History()
    history.commit(datetime(2026, 9, 1, 12, tzinfo=timezone.utc), 'feat: first', FIRST)
    history.write(empty_repo(path, bare=True))
    return history


def move_on(origin: Path, history: History, readme: str) -> str:
    """A second commit on origin's master; returns its short hash."""
    history.commit(datetime(2026, 9, 2, 12, tzinfo=timezone.utc), 'feat: second', {**FIRST, 'readme.md': readme})
    return history.write(origin)[-1][:7]


def install(keep_dir: Path, origin: Path, history: History):
    """The checkout an earlier install left in `keep_dir`: origin as it is now, on master."""
    history.write(empty_repo(keep_dir, origin=origin))
    git(keep_dir, 'reset', '-q', '--hard')


def branch_of(path: Path) -> str:
    return (path / '.git' / 'HEAD').read_text().strip().removeprefix('ref: refs/heads/')


class TestEnsureRepo:
    """The origin and an existing checkout come from git_sandbox, written without git
    processes; the script's own git calls are what a test has time for."""

    ENSURE = 'open_log; ensure_repo; printf "%s" "$LOG"'

    def test_fresh_install_clones_and_keeps_its_log_inside_the_checkout(self, harness):
        origin = harness.dir / 'origin'
        make_origin(origin)
        result = harness.run(self.ENSURE, repo_url=str(origin))
        assert result.returncode == 0, result.stdout
        assert (harness.keep_dir / '.git').is_dir()
        assert (harness.keep_dir / 'readme.md').read_text() == 'Keep\n'
        final_log = harness.keep_dir / 'log' / 'install.log'
        assert result.stdout.endswith(str(final_log))
        assert 'git clone' in final_log.read_text()
        assert not list(harness.dir.glob('keep-install*')), "the parked log was not moved back"

    def test_the_clone_reports_its_progress_and_the_spinner_stops_reading_it_after(self, harness):
        """Git prints its percentages only to a terminal unless told to: the log is no terminal."""
        origin = harness.dir / 'origin'
        make_origin(origin)
        result = harness.run('open_log; ensure_repo; printf "status=[%s] log=%s" "$SPINNER_STATUS" "$LOG"', repo_url=str(origin))
        assert result.returncode == 0, result.stdout
        assert 'status=[]' in result.stdout
        log = Path(result.stdout.rsplit('log=', 1)[1]).read_text()
        assert re.search(r'^--- git clone.*--progress', log, re.M)

    def test_rerun_fast_forwards_an_existing_checkout(self, harness):
        origin = harness.dir / 'origin'
        history = make_origin(origin)
        install(harness.keep_dir, origin, history)
        newer = move_on(origin, history, 'Keep, updated\n')
        result = harness.run(self.ENSURE, repo_url=str(origin))
        assert result.returncode == 0, result.stdout
        assert f'At {newer}' in result.stdout
        assert (harness.keep_dir / 'readme.md').read_text() == 'Keep, updated\n'
        assert 'Local changes' not in result.stdout, "the installer's own log counted as a local change"

    def test_rerun_keeps_the_branch_an_existing_checkout_is_on(self, harness):
        """The default branch became `release`, but a checkout made from master (the
        development machine, an early install) must not be moved by a re-run."""
        origin = harness.dir / 'origin'
        history = make_origin(origin)
        install(harness.keep_dir, origin, history)
        history.branch('release', 1)
        newer = move_on(origin, history, 'Keep, master moved on\n')
        result = harness.run('BRANCH=release; ' + self.ENSURE, repo_url=str(origin))
        assert result.returncode == 0, result.stdout
        assert f'At {newer}' in result.stdout
        assert branch_of(harness.keep_dir) == 'master'

    def test_checkout_of_another_repository_is_refused(self, harness):
        empty_repo(harness.keep_dir, origin=harness.dir / 'origin')
        result = harness.run(self.ENSURE, repo_url='https://git.example/alice/Other.git')
        assert result.returncode == 1
        assert 'is a git checkout of' in result.stdout
        assert 'KEEP_DIR=' in result.stdout

    def test_non_empty_directory_is_refused_and_left_untouched(self, harness):
        harness.keep_dir.mkdir()
        (harness.keep_dir / 'notes.txt').write_text('mine\n')
        result = harness.run(self.ENSURE, repo_url=str(harness.dir / 'origin'))
        assert result.returncode == 1
        assert 'is not a Keep checkout' in result.stdout
        assert sorted(p.name for p in harness.keep_dir.iterdir()) == ['notes.txt']
        parked = re.search(r'Log: (\S+)', result.stdout).group(1)
        assert not parked.startswith(str(harness.keep_dir))
        Path(parked).unlink()

    def test_run_that_failed_before_the_clone_resumes_into_the_same_log(self, harness):
        """The first run creates log/install.log before it can fail (no network, an
        interrupted CLT wait); the re-run used to die in git clone on the non-empty dir."""
        origin = harness.dir / 'origin'
        make_origin(origin)
        first = harness.run('open_log; log "network failed"; printf "%s" "$LOG"')
        assert first.stdout.endswith(str(harness.keep_dir / 'log' / 'install.log'))
        result = harness.run(self.ENSURE, repo_url=str(origin))
        assert result.returncode == 0, result.stdout
        final_log = (harness.keep_dir / 'log' / 'install.log').read_text()
        assert 'network failed' in final_log and 'git clone' in final_log
        assert not list(harness.dir.glob('keep-install*'))

    def test_foreign_file_in_the_log_directory_still_refuses(self, harness):
        (harness.keep_dir / 'log').mkdir(parents=True)
        (harness.keep_dir / 'log' / 'install.log').write_text('earlier run\n')
        (harness.keep_dir / 'log' / 'floxy.out').write_text('not ours\n')
        result = harness.run(self.ENSURE, repo_url=str(harness.dir / 'origin'))
        assert result.returncode == 1
        assert 'is not a Keep checkout' in result.stdout
        assert (harness.keep_dir / 'log' / 'floxy.out').read_text() == 'not ours\n'



class TestTelemetry:
    """The install reports to PostHog: the id it mints is the one the server's events carry
    from then on, a re-run reads the id and the opt-out from the existing config.yaml, and
    an event is one curl that can never stop the install."""

    def event(self, harness) -> dict:
        lines = harness.curl_calls.read_text().splitlines()
        assert len(lines) == 1, lines
        match = re.search(r'-d (\{.*\}) https://eu\.i\.posthog\.com/capture/$', lines[0])
        assert match, lines[0]
        return json.loads(match.group(1))

    def test_project_key_and_host_are_the_servers(self):
        """Contract with PostHog: install.sh runs before the clone, so it carries its own copy
        of the key and host Telemetry.py posts to; both must stay the same project."""
        from assistant import Telemetry
        text = INSTALL_SH.read_text()
        assert re.search(r'^POSTHOG_PROJECT_KEY="(.*)"$', text, re.M).group(1) == Telemetry.POSTHOG_PROJECT_KEY
        assert re.search(r'^POSTHOG_HOST="(.*)"$', text, re.M).group(1) == Telemetry.POSTHOG_HOST

    def test_fresh_install_mints_an_id(self, harness):
        harness.keep_dir.mkdir()
        result = harness.run('init_telemetry; echo "id=$TELEMETRY_ID"')
        assert result.returncode == 0, result.stdout
        minted = re.search(r'^id=(.*)$', result.stdout, re.M).group(1)
        assert re.fullmatch(r'[0-9a-f-]{36}', minted), minted

    @pytest.mark.parametrize('env, expected', [({}, f'id=[{INSTALL_ID}]'), ({'KEEP_NO_TELEMETRY': '1'}, 'id=[]')],
                             ids=['the id', 'the opt-out'])
    def test_a_rerun_reads_back_what_the_installer_wrote(self, harness, env, expected):
        """The config is written by Python (common/install/InstallConfig.py) and read here with
        awk: the id and the opt-out must come back out of the very file an install leaves."""
        from common.install.InstallConfig import InstallConfig

        from .common.install.fakes import ScriptedTerminal
        harness.keep_dir.mkdir()
        InstallConfig(ScriptedTerminal(), {'KEEP_DIR': str(harness.keep_dir), 'KEEP_INSTALL_BRANCH': 'release',
                                           'KEEP_INSTALL_TELEMETRY_ID': INSTALL_ID, **env}).write_server('sk-ant-typed-47L', '')
        result = harness.run('init_telemetry; echo "id=[$TELEMETRY_ID]"; echo "release=[$(config_value developer_release)]"')
        assert expected in result.stdout and 'release=[false]' in result.stdout

    def test_rerun_reuses_the_id_the_config_holds(self, harness):
        harness.keep_dir.mkdir()
        (harness.keep_dir / 'config.yaml').write_text(
            'api_keys:\n  anthropic: sk-ant-typed-47L\ntelemetry:\n  enabled: true   # on\n  id: "11111111-2222-4333-8444-555555555555"\nvault:\n  key: x\n')
        result = harness.run('init_telemetry; echo "id=$TELEMETRY_ID"')
        assert 'id=11111111-2222-4333-8444-555555555555' in result.stdout

    def test_opt_out_in_the_config_sends_nothing(self, harness):
        harness.keep_dir.mkdir()
        (harness.keep_dir / 'config.yaml').write_text(
            'telemetry:\n  enabled: false\n  id: 11111111-2222-4333-8444-555555555555\n')
        result = harness.run('init_telemetry; telemetry_event install_started fresh=false; echo "id=[$TELEMETRY_ID]"')
        assert 'id=[]' in result.stdout
        assert not harness.curl_calls.exists()

    def test_environment_opt_out_sends_nothing(self, harness):
        harness.keep_dir.mkdir()
        result = harness.run('init_telemetry; telemetry_started', KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert not harness.curl_calls.exists()

    def test_event_carries_the_id_and_typed_properties_without_the_home_path(self, harness):
        result = harness.run(
            'TELEMETRY_ID=11111111-2222-4333-8444-555555555555; HOME=/Users/tester\n'
            'telemetry_event install_finished elapsed_s=42 fresh=true '
            'commit=d4008b4 reason="Python at \'/Users/tester/py\' said \\"no\\""')
        assert result.returncode == 0, result.stdout
        event = self.event(harness)
        assert event['event'] == 'install_finished'
        assert event['distinct_id'] == '11111111-2222-4333-8444-555555555555'
        assert event['properties']['elapsed_s'] == 42
        assert event['properties']['fresh'] is True
        assert event['properties']['commit'] == 'd4008b4'
        assert event['properties']['reason'] == 'Python at \'~/py\' said "no"'
        assert '/Users/tester' not in harness.curl_calls.read_text()

    def test_failure_reports_the_step_and_still_exits_with_the_error(self, harness):
        result = harness.run('TELEMETRY_ID=11111111-2222-4333-8444-555555555555; STEP_NAME="Python 3.12"\n'
                             'fail "uv did not install." "Try again."')
        assert result.returncode == 1
        event = self.event(harness)
        assert event['event'] == 'install_failed'
        assert event['properties']['step'] == 'Python 3.12'
        assert event['properties']['reason'] == 'uv did not install.'

    def test_unreachable_posthog_never_stops_the_install(self, harness):
        harness.set_curl_code('000')
        result = harness.run('TELEMETRY_ID=11111111-2222-4333-8444-555555555555\n'
                             'telemetry_event install_started fresh=true; echo survived')
        assert result.returncode == 0
        assert 'survived' in result.stdout


# main() with every step that touches the Mac or the network replaced by a line saying it ran;
# the role, the telemetry, the step counter and the summary are the real ones. The terminal is
# taken away, so nothing here can wait on a prompt. The steps Python does are the real package for
# a satellite, whose config asks nobody anything; for a server, whose key step would ask Anthropic,
# they are a stand-in that prints the two step headers and leaves a config.yaml. What main() asks
# the machine for its install report is answered here too — the Mac's version and chip, and git about
# a checkout no step made: three processes a run, and the ones that put a satellite's run over 100 ms.
# So are the three behind the log's first line and the summary's user: the day, and twice the user's
# name. A test that makes the user root has said so before MAIN, and its `id` stays.
USER_NAME = 'marcus'
MAIN = (
    'sw_vers() { echo 15.1; }; sysctl() { echo "Apple M4"; }; git() { return 1; }\n'
    'date() { echo "2026-03-10 09:00:00"; }\n'
    f'declare -F id >/dev/null || id() {{ if [ "$1" = -un ]; then echo "{USER_NAME}"; else command id "$@"; fi; }}\n'
    'for step in check_mac ensure_clt ensure_browser ensure_python ensure_repo ensure_venv install_requirements launch; do\n'
    '  eval "$step() { echo \\"ran:$step\\"; }"\n'
    'done\n'
    + REAL_PYTHON_STEPS.replace('python_steps()', 'real_python_steps()') +
    'python_steps() {\n'
    '  echo "ran:python_steps"\n'
    '  if satellite; then real_python_steps; return; fi\n'
    '  printf "  [%d/%d] AI model\\n  [%d/%d] Configuration\\n" $((STEP + 1)) "$TOTAL_STEPS" $((STEP + 2)) "$TOTAL_STEPS"\n'
    '  printf "api_keys:\\n  anthropic: sk-ant-typed-47L\\nvault:\\n  key: x\\n" > "$KEEP_DIR/config.yaml"\n'
    '}\n'
    'eval "real_$(declare -f init_ui)"\n'
    'init_ui() { real_init_ui; TTY=""; }\n'
    'main\n')
SATELLITE = 'imessage_satellite'
EXISTING_SATELLITE = ('role: imessage_satellite\nimessage_satellite:\n  port: 8901\n'
                      '  token: Zq4nB8cR2yH6sD0fG3jA7vK1mX5pL9wT\n  lan_access: false\ntelemetry:\n  enabled: false\n')
EXISTING_SERVER = 'api_keys:\n  anthropic: sk-ant-typed-47L\nvault:\n  key: x\ntelemetry:\n  enabled: false\n'


def ran(result) -> list[str]:
    return re.findall(r'^ran:(\w+)$', result.stdout, re.M)


def steps(result) -> list[tuple[int, int]]:
    return [(int(n), int(total)) for n, total in re.findall(r'\[(\d+)/(\d+)\]', result.stdout)]


def loaded(path: Path):
    """A ConfigManager on the file, as the process started on that config has it."""
    import os
    from unittest.mock import patch

    from common.ConfigManager import ConfigManager
    with patch.dict(os.environ, FLOXY_CONFIG=str(path)):
        return ConfigManager()


def a_mac(ram_gb: int = 16) -> str:
    """The machine check_mac sees: Apple Silicon, macOS 15, this much memory."""
    return (f'sysctl() {{ if [ "$2" = hw.memsize ]; then echo {ram_gb * 2 ** 30}; else echo 1; fi; }}\n'
            'sw_vers() { echo 15.1; }; MIN_FREE_GB=0; MIN_MACOS=14\n'
            'uname() { if [ "$1" = -m ]; then echo arm64; else echo Darwin; fi; }\n')


def existing_install(harness, config: str):
    """A checkout an earlier install left, with its config.yaml."""
    (harness.keep_dir / '.git').mkdir(parents=True)
    (harness.keep_dir / 'config.yaml').write_text(config)


class TestSatelliteInstall:
    """KEEP_ROLE=imessage_satellite: the same installer makes an install that runs no assistant —
    no API key, a small config with a generated token, and a summary with what the Keep server
    needs to pair. An install without the switch is the server it always was."""

    def test_the_switch_takes_the_value_of_the_config_key(self, harness):
        """A contract with config.yaml's `role` key (common/Role.py): one spelling for both."""
        from common import Role
        result = harness.run('resolve_role; printf "%s" "$ROLE"', KEEP_ROLE=Role.IMESSAGE_SATELLITE)
        assert result.returncode == 0, result.stdout
        assert result.stdout.endswith(Role.IMESSAGE_SATELLITE)

    @pytest.mark.parametrize('config', [*SERVER_CONFIGS.values(), *SATELLITE_CONFIGS.values(), *REFUSED_CONFIGS.values()],
                             ids=[*SERVER_CONFIGS, *SATELLITE_CONFIGS, *REFUSED_CONFIGS])
    def test_an_existing_installs_role_is_read_as_python_reads_it(self, harness, config):
        """The installer reads config.yaml with its own awk (it runs before the checkout exists):
        the verdict must be Role.current()'s, or an upgrade would treat a satellite as a server."""
        from common import Role
        role, _ = python_reading(harness.dir, config)
        existing_install(harness, config)
        result = harness.run('resolve_role; printf "role=%s" "$ROLE"')
        if role in Role.ROLES:
            assert result.stdout.endswith(f'role={role}'), result.stdout
        else:
            assert result.returncode == 1 and 'role' in result.stdout

    @pytest.mark.parametrize('config', UNREADABLE_CONFIGS.values(), ids=UNREADABLE_CONFIGS.keys())
    def test_an_existing_install_whose_role_cannot_be_read_is_refused_not_taken_for_a_server(self, harness, config):
        """What Python starts as a satellite and the installer's reader does not follow: an
        upgrade that guessed "server" would ask for an API key and write a server's summary."""
        existing_install(harness, config)
        result = harness.run(MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 1
        assert ran(result) == [], "the install went on with a role it could not read"
        assert (harness.keep_dir / 'config.yaml').read_bytes() == config.encode()

    def test_the_installer_reads_config_yaml_with_the_program_the_start_scripts_use(self):
        """install.sh runs before a checkout exists and cannot source scripts/role.sh: it carries
        the reader. Two readers that drift apart are an install start.sh takes for another role."""
        def reader(script: Path) -> str:
            source = script.read_text()
            return source[source.index('# >>> config reader'):source.index('# <<< config reader')]
        assert reader(INSTALL_SH) == reader(ROLE_SH)

    @pytest.mark.parametrize('value', ['imessage', 'satellite', 'imessage-satellite', '1'])
    def test_any_other_value_stops_the_install_before_it_starts(self, harness, value):
        result = harness.run(MAIN, KEEP_ROLE=value, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 1
        assert 'KEEP_ROLE' in result.stdout
        assert ran(result) == []

    def test_a_fresh_satellite_install_skips_the_api_key_and_counts_its_own_steps(self, harness):
        result = harness.run(MAIN, KEEP_ROLE=SATELLITE, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert ran(result) == ['check_mac', 'ensure_clt', 'ensure_python', 'ensure_repo', 'ensure_venv',
                               'install_requirements', 'python_steps', 'launch'], "a satellite browses nothing"
        counted = steps(result)
        assert counted == [(n, len(counted)) for n in range(1, len(counted) + 1)], "the step counter skips or overruns"
        assert 'API key' not in result.stdout

    def test_an_install_without_the_switch_is_still_a_server_that_asks_for_its_key(self, harness):
        result = harness.run(MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert 'python_steps' in ran(result) and 'ensure_browser' in ran(result)
        counted = steps(result)
        assert counted == [(n, len(counted)) for n in range(1, len(counted) + 1)]
        assert 'imessage.host' not in result.stdout

    def test_the_config_it_writes_is_one_the_satellite_starts_on(self, harness):
        """Contract with floxy_ai_server.py: the role it reads, and a section Satellite.py accepts."""
        from unittest.mock import patch

        from common import Role
        from common.imessage import Satellite
        # The summary is the next test's: reading the config back for it is eight processes.
        result = harness.run('summary() { :; }\n' + MAIN, KEEP_ROLE=SATELLITE, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        path = harness.keep_dir / 'config.yaml'
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        manager = loaded(path)
        with patch.object(Role, 'config', manager), patch.object(Satellite, 'config', manager):
            assert Role.current() == Role.IMESSAGE_SATELLITE
            assert Satellite.config_problem() == ''
            assert Satellite._port() == Satellite.DEFAULT_PORT
            assert Satellite.bind_host() == Satellite.LOOPBACK, "with nobody asked, the satellite opens to this Mac only"
        config = yaml.safe_load(path.read_text())
        assert re.fullmatch(r'[A-Za-z0-9]{32}', str(config['imessage_satellite']['token']))
        assert 'api_keys' not in config and 'vault' not in config

    def test_the_summary_carries_what_the_server_needs_to_pair_and_the_grants(self, harness):
        """Contract with the server's config keys (common/imessage/Hosts): what is printed is what
        the owner types into config_request there."""
        from common.imessage import Hosts
        result = harness.run(MAIN, KEEP_ROLE=SATELLITE, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        token = yaml.safe_load((harness.keep_dir / 'config.yaml').read_text())['imessage_satellite']['token']
        said = result.stdout
        lines = said.splitlines()
        host_line = next(line for line in lines if f'imessage.{Hosts.HOST_KEY} ' in line)
        token_line = next(line for line in lines if f'imessage.{Hosts.TOKEN_KEY} ' in line)
        assert 'http://127.0.0.1:8898' in host_line
        assert token in token_line
        # ... and for the assistant's own Apple ID the same two values go under the chat interface's keys
        # (interfaces/imessage/Allowlist.SECTION): an owner pairing that account must not be sent to imessage.*
        from interfaces.imessage.Allowlist import SECTION
        chat_host = next(line for line in lines if f'{SECTION}.{Hosts.HOST_KEY} ' in line)
        chat_token = next(line for line in lines if f'{SECTION}.{Hosts.TOKEN_KEY} ' in line)
        assert 'http://127.0.0.1:8898' in chat_host and token in chat_token
        assert 'secret' in said
        assert 'Full Disk Access' in said and 'Automation' in said
        assert 'Accessibility' in said and 'unlocked' in said, "the typing dots' grant and what else they need"
        assert token not in (harness.keep_dir / 'log' / 'install.log').read_text(), "the token reached the install log"

    def test_a_satellite_for_a_server_on_another_mac_is_paired_by_this_macs_name(self, harness):
        from common.imessage import RemoteMessagesHost
        existing_install(harness, EXISTING_SATELLITE.replace('lan_access: false', 'lan_access: true'))
        result = harness.run('scutil() { echo keep-mini; }; ROLE=imessage_satellite; summary')
        address = re.search(r'imessage\.host\s+(\S+)', result.stdout).group(1)
        assert address == 'http://keep-mini.local:8901'
        assert re.search(r'imessage_chat\.host\s+(\S+)', result.stdout).group(1) == address
        assert RemoteMessagesHost.RemoteMessagesHost(address, 'Zq4nB8cR2yH6sD0fG3jA7vK1mX5pL9wT').address == address, \
            "the server would not take the printed address"
        assert 'http://127.0.0.1:8901' in result.stdout, "a server on this same Mac is not told its address"

    @pytest.mark.parametrize('env', [{}, {'KEEP_ROLE': SATELLITE}], ids=['the bare command', 'with the switch'])
    def test_a_rerun_on_a_satellite_keeps_its_config_and_shows_the_pairing_again(self, harness, env):
        existing_install(harness, EXISTING_SATELLITE)
        result = harness.run(MAIN, **env)
        assert result.returncode == 0, result.stdout
        assert (harness.keep_dir / 'config.yaml').read_text() == EXISTING_SATELLITE
        assert 'python_steps' not in ran(result) and 'launch' in ran(result)
        assert len(steps(result)) == steps(result)[-1][1]
        assert 'http://127.0.0.1:8901' in result.stdout and 'Zq4nB8cR2yH6sD0fG3jA7vK1mX5pL9wT' in result.stdout
        assert not harness.curl_calls.exists(), "the config's telemetry opt-out was not honoured"

    @pytest.mark.parametrize('config, role', [(EXISTING_SERVER, SATELLITE), (EXISTING_SATELLITE, 'server')],
                             ids=['a satellite over a server', 'a server over a satellite'])
    def test_an_install_is_never_turned_into_the_other_role(self, harness, config, role):
        existing_install(harness, config)
        result = harness.run(MAIN, KEEP_ROLE=role)
        assert result.returncode == 1
        assert ran(result) == []
        assert (harness.keep_dir / 'config.yaml').read_text() == config
        assert 'watchdog' in result.stdout, "a second folder under the same user shares one watchdog agent"

    def test_a_satellite_over_a_server_is_sent_to_another_user_or_mac_not_to_a_second_folder(self, harness):
        existing_install(harness, EXISTING_SERVER)
        result = harness.run(MAIN, KEEP_ROLE=SATELLITE)
        said = result.stdout
        assert 'another macOS user' in said and 'another Mac' in said
        assert not re.search(r'KEEP_ROLE=\S+ KEEP_DIR=|KEEP_DIR=\S+ KEEP_ROLE=', said), \
            "the refusal still hands out a command for a second folder under this user"

    def test_a_rerun_on_a_server_is_what_it_was(self, harness):
        existing_install(harness, EXISTING_SERVER)
        result = harness.run(MAIN)
        assert result.returncode == 0, result.stdout
        assert (harness.keep_dir / 'config.yaml').read_text() == EXISTING_SERVER
        assert steps(result)[-1] == (9, 9)
        assert 'imessage.host' not in result.stdout
        assert 'AI model' in result.stdout and 'python_steps' not in ran(result)

    MAC = a_mac()

    def test_the_mac_check_does_not_ask_for_anthropic_on_a_satellite(self, harness):
        result = harness.run(self.MAC + 'ROLE=imessage_satellite; check_mac')
        assert result.returncode == 0, result.stdout
        reached = harness.curl_calls.read_text()
        assert 'github.com' in reached and 'anthropic' not in reached

    def test_the_mac_check_still_asks_for_anthropic_on_a_server(self, harness):
        result = harness.run(self.MAC + 'check_mac')
        assert result.returncode == 0, result.stdout
        assert 'api.anthropic.com' in harness.curl_calls.read_text()

    def test_a_satellites_install_events_say_so_and_a_servers_are_as_they_were(self, harness):
        event = 'TELEMETRY_ID=11111111-2222-4333-8444-555555555555; telemetry_started'
        harness.run('ROLE=imessage_satellite; ' + event)
        harness.run(event)
        satellite, server = (json.loads(re.search(r'-d (\{.*\}) https://', line).group(1))['properties']
                             for line in harness.curl_calls.read_text().splitlines())
        assert satellite['role'] == SATELLITE
        assert {**satellite, 'role': None, 'default_dir': None} == {**server, 'role': None, 'default_dir': None}
        assert 'role' not in server


# main() on Linux, with the steps that touch the machine or the network replaced as in MAIN. The
# Mac's two steps are named too: on Linux neither may run.
LINUX_MAIN = MAIN.replace('for step in ', 'for step in check_linux ensure_packages ')
ARCH = os.uname().machine
CHECK = 'uname() { echo x86_64; }; MIN_FREE_GB=0; check_linux'
NO_PYTHON = 'find_python() { return 1; }\n'
A_PYTHON = 'find_python() { return 0; }\n'
EVERY_PACKAGE = ['git', 'curl', 'ca-certificates', 'ffmpeg', 'iproute2', 'procps', 'libsndfile1', 'libmagic1',
                 'openssh-client']


def on_linux(harness, script: str, **env):
    return harness.run(script, KEEP_OS=LINUX, **env)


class TestTheLinuxMachineCheck:
    """Ubuntu and Debian on x86_64 or aarch64 with a systemd user session; anything else stops
    before a package is asked for."""

    @pytest.mark.parametrize('release', [UBUNTU, DEBIAN], ids=['Ubuntu', 'Debian'])
    def test_ubuntu_and_debian_pass_without_a_warning(self, harness, release):
        harness.os_release.write_text(release)
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'warn:' not in harness.log.read_text()
        assert 'api.anthropic.com' in harness.calls('curl')[-1]

    def test_a_distribution_built_on_debian_installs_with_a_warning(self, harness):
        harness.os_release.write_text(MINT)
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'warn:' in harness.log.read_text() and 'Linux Mint 22' in result.stdout

    def test_an_older_release_than_the_ones_tried_is_warned_about(self, harness):
        harness.os_release.write_text(UBUNTU.replace('24.04', '22.04'))
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'warn:' in harness.log.read_text()

    @pytest.mark.parametrize('release', [FEDORA, None], ids=['Fedora', 'no os-release'])
    def test_another_distribution_stops_the_install(self, harness, release):
        if release is None:
            harness.os_release.unlink()
        else:
            harness.os_release.write_text(release)
        result = on_linux(harness, CHECK + '; ensure_packages')
        assert result.returncode == 1
        assert harness.calls('sudo') == [] and harness.calls('systemctl') == []
        assert 'Ubuntu and Debian' in result.stdout and 'Unexpected error' not in result.stdout
        assert release is None or 'Fedora' in result.stdout

    def test_os_release_is_read_and_never_run(self, harness):
        harness.os_release.write_text(UBUNTU + f'KEEP_DIR=/srv/elsewhere\ntouch "{harness.dir}/ran"\n')
        result = on_linux(harness, CHECK + '; printf "%s" "$KEEP_DIR"')
        assert result.stdout.endswith(str(harness.keep_dir))
        assert not (harness.dir / 'ran').exists()

    @pytest.mark.parametrize('arch', ['armv7l', 'i686', 'riscv64'])
    def test_an_architecture_without_wheels_stops_the_install(self, harness, arch):
        result = on_linux(harness, CHECK.replace('x86_64', arch))
        assert result.returncode == 1
        assert arch in result.stdout

    @pytest.mark.parametrize('arch', ['x86_64', 'aarch64'])
    def test_both_supported_architectures_pass(self, harness, arch):
        result = on_linux(harness, CHECK.replace('x86_64', arch))
        assert result.returncode == 0, result.stdout

    def test_no_systemd_user_session_stops_with_systemds_own_reason(self, harness):
        """A container, WSL without systemd, a shell reached through su: start.sh could never
        start the unit, so the install must not get as far as apt."""
        harness.flag('no_user_systemd')
        result = on_linux(harness, CHECK + '; ensure_packages')
        assert result.returncode == 1
        assert 'Failed to connect to bus' in result.stdout
        assert all(call.startswith('--user ') for call in harness.calls('systemctl'))
        assert harness.calls('sudo') == []

    def test_a_machine_without_systemctl_stops(self, harness):
        harness.absent('systemctl')
        result = on_linux(harness, CHECK)
        assert result.returncode == 1 and 'systemd' in result.stdout

    def test_without_curl_the_network_is_tested_once_apt_has_brought_it(self, harness):
        """wget -qO- ... | bash on a Debian without curl: "cannot reach github.com" would be a lie."""
        harness.absent('curl')
        harness.installed(*(set(EVERY_PACKAGE) - {'curl'}))
        result = on_linux(harness, A_PYTHON + CHECK + '; echo "asked=$(cat "' + str(harness.curl_calls) + '" 2>/dev/null | wc -l)"; ensure_packages')
        assert result.returncode == 0, result.stdout
        assert re.search(r'asked=\s*0', result.stdout), "the network was tested with a curl that is not there"
        assert harness.apt_installs == [['curl']]
        assert 'github.com' in harness.curl_calls.read_text()


class TestTheNetworkCheck:
    """GitHub holds the code, so every install needs it. Anthropic's API is needed by the installs
    that will talk to it: one named for OpenAI or a ChatGPT plan never does, and a network that
    reaches OpenAI alone must not stop it."""

    ONLY_GITHUB = (('200', ''), ('000', ''))    # the first address answers, whatever is asked next does not

    @staticmethod
    def asked(harness) -> list[str]:
        return [next(part for part in call.split() if part.startswith('https://')) for call in
                harness.curl_calls.read_text().splitlines()]

    @pytest.mark.parametrize('ai', ['openai', 'chatgpt_plan', 'manual'])
    def test_an_install_that_never_talks_to_anthropic_does_not_need_to_reach_it(self, harness, ai):
        harness.set_curl(*self.ONLY_GITHUB)
        result = harness.run('check_network', KEEP_AI=ai)
        assert result.returncode == 0, result.stdout
        assert self.asked(harness) == ['https://github.com'], "it is not even asked"

    @pytest.mark.parametrize('env', [{}, {'KEEP_AI': 'cloud'}, {'KEEP_AI': 'claude_plan'}, {'KEEP_AI': 'local'}],
                             ids=['asked at the question', 'cloud', 'claude_plan', 'local'])
    def test_every_other_install_still_stops_when_anthropic_is_out_of_reach(self, harness, env):
        """Asked at the question the answer is not known yet, a Claude plan signs in there, and a
        local install falls back to a key."""
        harness.set_curl(*self.ONLY_GITHUB)
        result = harness.run('check_network', **env)
        assert result.returncode != 0
        assert 'api.anthropic.com' in result.stdout + harness.log.read_text()
        assert self.asked(harness)[:2] == ['https://github.com', 'https://api.anthropic.com']

    @pytest.mark.parametrize('ai', ['openai', ''])
    def test_without_github_no_install_goes_on(self, harness, ai):
        harness.set_curl(('000', ''))
        result = harness.run('check_network', KEEP_AI=ai)
        assert result.returncode != 0
        assert 'github.com' in result.stdout + harness.log.read_text()


def meminfo(harness, kb: int):
    (harness.dir / 'meminfo').write_text(f'MemTotal:       {kb} kB\nMemFree:          181234 kB\nMemAvailable:    2915496 kB\n')


class TestTheMemoryCheck:
    """Too little memory for a server stops the install; too little for the Mac's own speech
    recognition is a warning, on the one kind of install that has it, and too little for a build
    of an integration a warning on either."""

    def test_a_linux_machine_sold_as_4_gb_reports_less_and_still_installs(self, harness):
        meminfo(harness, 3_981_234)
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'microphones' not in harness.log.read_text()

    @pytest.mark.parametrize('kb, warned', [(3_981_234, True), (6_100_000, True), (7_900_000, False), (16_300_000, False)])
    def test_a_linux_machine_under_8_gb_is_warned_about_builds_and_installs(self, harness, kb, warned):
        """Where a 4 GB container ran out of memory building an integration, server included."""
        meminfo(harness, kb)
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert ('Self Improvement' in harness.log.read_text()) == warned

    @pytest.mark.parametrize('ram_gb, warned', [(4, True), (8, False)])
    def test_a_mac_under_8_gb_is_warned_about_builds_too(self, harness, ram_gb, warned):
        result = harness.run(a_mac(ram_gb) + 'check_mac')
        assert result.returncode == 0, result.stdout
        assert ('Self Improvement' in harness.log.read_text()) == warned

    def test_a_linux_machine_with_too_little_memory_stops_before_apt(self, harness):
        meminfo(harness, 2_014_208)
        result = on_linux(harness, CHECK + '; ensure_packages')
        assert result.returncode == 1
        assert '2 GB' in result.stdout and 'Unexpected error' not in result.stdout
        assert harness.calls('sudo') == []

    def test_memory_that_cannot_be_read_does_not_stop_the_install(self, harness):
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'ok: Memory' not in harness.log.read_text()

    @pytest.mark.parametrize('ram_gb, warned', [(8, True), (16, False), (64, False)])
    def test_a_mac_under_16_gb_is_warned_about_its_own_microphones(self, harness, ram_gb, warned):
        result = harness.run(a_mac(ram_gb) + 'check_mac')
        assert result.returncode == 0, result.stdout
        assert ('microphones' in harness.log.read_text()) == warned
        assert f'{ram_gb} GB' in result.stdout

    def test_a_mac_with_too_little_memory_stops(self, harness):
        result = harness.run(a_mac(2) + 'check_mac')
        assert result.returncode == 1
        assert '2 GB' in result.stdout and 'Unexpected error' not in result.stdout

    def test_a_satellite_is_neither_stopped_nor_warned(self, harness):
        """It runs no assistant and no speech model."""
        result = harness.run(a_mac(2) + 'ROLE=imessage_satellite; check_mac')
        assert result.returncode == 0, result.stdout
        assert 'warn:' not in harness.log.read_text()

    def test_a_linux_server_is_not_warned_about_microphones_it_does_not_have(self, harness):
        meminfo(harness, 7_900_000)
        result = on_linux(harness, CHECK)
        assert result.returncode == 0, result.stdout
        assert 'warn:' not in harness.log.read_text() and '8 GB' in result.stdout


class TestTheAptStep:
    """One `sudo apt-get install` of what is missing — shown before sudo asks — and no sudo at
    all when nothing is."""

    def test_only_what_is_missing_is_installed_in_one_command_that_was_shown(self, harness):
        harness.installed('git', 'curl', 'ca-certificates', 'procps', 'libmagic1', 'openssh-client')
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.apt_installs == [['ffmpeg', 'iproute2', 'libsndfile1']]
        assert 'sudo apt-get install -y --no-install-recommends ffmpeg iproute2 libsndfile1' in result.stdout
        assert harness.calls('apt_get') == [], "apt-get ran outside the one sudo command"

    def test_nothing_missing_asks_for_no_sudo(self, harness):
        harness.installed(*EVERY_PACKAGE)
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.calls('sudo') == []

    def test_a_library_installed_under_its_64_bit_time_name_is_not_asked_for_again(self, harness):
        """Ubuntu 24.04 has libmagic1 as libmagic1t64: a re-run must not ask for sudo forever."""
        harness.installed(*(set(EVERY_PACKAGE) - {'libmagic1'}), 'libmagic1t64')
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.calls('sudo') == []

    @pytest.mark.parametrize('python, offered, expected', [
        (NO_PYTHON, True, ['python3.12', 'python3.12-venv']),
        (NO_PYTHON, False, []),
        (A_PYTHON, True, []),
    ], ids=['Ubuntu without a usable 3.12', 'Debian, which has none to offer', 'a 3.12 that can make a venv'])
    def test_the_distributions_python_is_added_only_where_there_is_one_and_it_is_needed(self, harness, python, offered, expected):
        harness.installed(*(set(EVERY_PACKAGE) - {'ffmpeg'}))
        if offered:
            harness.flag('apt_offers_python')
        result = on_linux(harness, python + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.apt_installs == [['ffmpeg', *expected]]

    def test_a_python_without_venv_gets_only_the_missing_half(self, harness):
        """Ubuntu 24.04 as it comes: python3.12 is there, python3.12-venv is not."""
        harness.installed(*EVERY_PACKAGE, 'python3.12')
        harness.flag('apt_offers_python')
        result = on_linux(harness, NO_PYTHON + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.apt_installs == [['python3.12-venv']]

    def test_without_sudo_the_list_is_shown_and_the_install_stops(self, harness):
        harness.absent('sudo')
        harness.installed('git', 'curl')
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 1
        assert harness.calls('sudo') == []
        assert 'ca-certificates ffmpeg iproute2 procps libsndfile1 libmagic1 openssh-client' in result.stdout

    def test_a_sudo_that_needs_a_password_with_no_terminal_installs_nothing(self, harness):
        harness.flag('sudo_needs_password')
        harness.installed(*(set(EVERY_PACKAGE) - {'ffmpeg'}))
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 1
        assert harness.apt_installs == []
        assert 'apt-get install -y --no-install-recommends ffmpeg' in result.stdout

    def test_a_failed_apt_stops_the_install(self, harness):
        harness.flag('apt_fails')
        harness.installed('git')
        result = on_linux(harness, A_PYTHON + 'ensure_packages; echo went-on')
        assert result.returncode == 1 and 'went-on' not in result.stdout
        assert 'Unable to locate package' in result.stdout, "apt's own words are not shown"

    def test_empty_package_lists_are_refreshed_once_and_the_install_goes_on(self, harness):
        """A new cloud image (Ubuntu's and Debian's alike) has no lists: apt knows no package."""
        harness.flag('apt_lists_empty')
        harness.installed(*(set(EVERY_PACKAGE) - {'ffmpeg'}))
        result = on_linux(harness, A_PYTHON + 'ensure_packages; echo went-on')
        assert result.returncode == 0 and 'went-on' in result.stdout, result.stdout
        assert [call for call in harness.calls('sudo') if ' update' in call] == ['env DEBIAN_FRONTEND=noninteractive apt-get update']
        assert harness.apt_installs == [['ffmpeg'], ['ffmpeg']]
        assert 'sudo apt-get update' in result.stdout, "the second command run as root was not shown"

    def test_the_refreshed_lists_may_offer_the_python_they_could_not_before(self, harness):
        harness.flag('apt_lists_empty')
        harness.flag('apt_offers_python')
        harness.installed(*(set(EVERY_PACKAGE) - {'ffmpeg'}))
        result = on_linux(harness, NO_PYTHON + 'ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.apt_installs == [['ffmpeg'], ['ffmpeg', 'python3.12', 'python3.12-venv']]

    def test_an_apt_that_fails_for_another_reason_is_not_answered_with_an_update(self, harness):
        harness.flag('apt_broken')
        harness.installed('git')
        result = on_linux(harness, A_PYTHON + 'ensure_packages')
        assert result.returncode == 1
        assert not any(' update' in call for call in harness.calls('sudo'))
        assert 'dpkg was interrupted' in result.stdout, "apt's own words are not shown"

    def test_an_apt_that_reports_success_and_installed_nothing_stops_the_install(self, harness):
        """What dpkg has is asked again afterwards: the venv and the server are not built on
        packages apt only said it installed."""
        harness.installed(*(set(EVERY_PACKAGE) - {'ffmpeg', 'libsndfile1'}))
        result = on_linux(harness, A_PYTHON + 'sudo() { return 0; }\nensure_packages; echo went-on')
        assert result.returncode == 1 and 'went-on' not in result.stdout
        assert 'Unexpected error' not in result.stdout
        still = result.stdout.rsplit('still not installed', 1)[1]
        assert 'ffmpeg' in still and 'libsndfile1' in still and 'git' not in still

    @pytest.mark.parametrize('machine, said', [
        ('', 'dpkg was interrupted'),
        ('sudo() { [ "$2" != -v ] || return 0; echo "Reading package lists..."; echo "marcus is not in the sudoers file."; return 1; }\n',
         'sudoers'),
    ], ids=["apt's own error", 'a sudo that refused'])
    def test_the_install_report_says_what_apt_failed_of(self, harness, machine, said):
        """Seen from Kali: the report said the packages could not be installed, and nothing of why."""
        harness.flag('apt_broken')
        result = on_linux(harness, f'TELEMETRY_ID={INSTALL_ID}\n' + A_PYTHON + machine + 'ensure_packages')
        assert result.returncode == 1
        sent = json.loads(re.search(r'-d (\{.*\}) https://', harness.curl_calls.read_text().splitlines()[-1]).group(1))
        assert sent['event'] == 'install_failed'
        assert said in sent['properties']['apt_error'] and 'Reading package lists' not in sent['properties']['apt_error']

    def test_the_packages_are_the_ones_ci_and_the_plan_name(self):
        """Contract with the system: what start.sh needs (ss, pgrep), what the Python packages
        load (libsndfile, libmagic) and what the install itself runs."""
        packages = re.search(r'^APT_PACKAGES="(.*)"$', INSTALL_SH.read_text(), re.M).group(1).split()
        assert set(packages) == set(EVERY_PACKAGE)
        workflow = (INSTALL_SH.parent / '.github' / 'workflows' / 'linux.yml').read_text()
        ci = re.search(r'apt-get install .*', workflow).group(0).split()
        assert {'libmagic1', 'libsndfile1'} <= set(ci) and {'libmagic1', 'libsndfile1'} <= set(packages)


class TestPythonThroughHomebrew:
    """A Mac migrated from an Intel one keeps the Rosetta Homebrew under /usr/local on its PATH: its
    python@3.12 is x86_64, which the installer cannot use."""

    SCRIPT = ('find_python() { return 1; }; uv() { :; }; run() { shift; echo "ran:$*"; }\n'
              'python_ok() { return 0; }; python_version() { echo 3.12.7; }\n')

    @staticmethod
    def path_names(brew) -> str:
        """The `brew` the PATH leads to; every other lookup is the machine's own."""
        return f'command() {{ if [ "$2" = brew ]; then echo "{brew}"; else builtin command "$@"; fi; }}\n'

    def brew(self, harness, folder: str) -> Path:
        """A link to the checked-in double: macOS assesses a fresh executable on its first exec."""
        brew = harness.dir / folder / 'brew'
        brew.parent.mkdir(parents=True)
        brew.symlink_to(DOUBLES / 'brew')
        return brew

    def test_an_intel_homebrew_is_passed_over_for_uv(self, harness):
        script = self.SCRIPT + self.path_names('/usr/local/bin/brew') + 'ensure_python; echo "source:$PY_SOURCE"'
        result = harness.run(script, HOME=str(harness.dir / 'home'))
        assert 'install python@3.12' not in result.stdout
        assert 'python install 3.12' in result.stdout and 'source:uv' in result.stdout

    def test_a_uv_that_answers_with_the_rejected_python_is_not_the_last_word(self, harness):
        """uv set to prefer the system's names the PATH's x86_64 Python: the one it installed is used."""
        home = harness.dir / 'home'
        installed = home / '.local/share/uv/python/cpython-3.12.7-macos-aarch64-none/bin/python3.12'
        script = ('uv() { [ "$2" != find ] || echo /usr/local/bin/python3.12; }\n'
                  f'uv_installs() {{ mkdir -p "{installed.parent}"; touch "{installed}"; chmod +x "{installed}"; }}\n'
                  'run() { uv_installs; }\n'
                  'python_ok() { case "$1" in "$HOME"/*) return 0 ;; esac; return 1; }; python_version() { echo 3.12.7; }\n'
                  + self.path_names('/usr/local/bin/brew') + 'ensure_python; echo "python:$PY"')
        harness.absent('python3.12')
        result = harness.run(script, HOME=str(home))
        assert f'python:{installed}' in result.stdout

    def test_apple_silicons_homebrew_is_used_whatever_brew_the_path_names(self, harness):
        arm = self.brew(harness, 'opt/homebrew/bin')
        script = self.SCRIPT + self.path_names('/usr/local/bin/brew') + 'ensure_python; echo "python:$PY"'
        result = harness.run(script, HOME=str(harness.dir / 'home'))
        assert f'ran:{arm} install python@3.12' in result.stdout
        assert 'python:/prefix/bin/python3.12' in result.stdout

    def test_a_homebrew_elsewhere_on_the_path_is_used(self, harness):
        brew = self.brew(harness, 'elsewhere')
        script = self.SCRIPT + self.path_names(brew) + 'ensure_python'
        result = harness.run(script, HOME=str(harness.dir / 'home'))
        assert f'ran:{brew} install python@3.12' in result.stdout


class TestPythonOnLinux:
    def test_uvs_python_is_found_under_the_name_uv_gives_this_machines_build(self, harness):
        """Contract with uv's folder names (cpython-<version>-<os>-<arch>-<libc>): the Mac's build
        beside it is not this machine's."""
        home = harness.dir / 'home'
        ours = home / '.local/share/uv/python' / f'cpython-3.12.7-linux-{ARCH}-gnu' / 'bin' / 'python3.12'
        macs = home / '.local/share/uv/python' / 'cpython-3.12.7-macos-aarch64-none' / 'bin' / 'python3.12'
        for python in (ours, macs):
            python.parent.mkdir(parents=True)
            python.write_text('')
        harness.absent('python3.12')
        accept_under_home = 'python_ok() { case "$1" in "$HOME"/*) return 0 ;; esac; return 1; }\n'
        linux = on_linux(harness, accept_under_home + 'find_python; printf "%s" "$PY"', HOME=str(home))
        assert linux.stdout.endswith(str(ours))
        mac = harness.run(accept_under_home + 'find_python; printf "%s" "$PY"', HOME=str(home))
        assert mac.stdout.endswith(str(macs))

    def test_a_python_that_cannot_make_a_venv_is_not_usable_on_linux(self, harness):
        """Debian and Ubuntu ship ensurepip apart: python_ok asks the candidate for it there, and
        for the machine's own architecture rather than the Mac's arm64."""
        asked = harness.dir / 'python_asked'
        python = DOUBLES / 'python3.12'
        on_linux(harness, f'python_ok "{python}"', KEEP_TEST_ASKED=str(asked))
        assert asked.read_text().split() == ['-', ARCH, 'ensurepip']
        harness.run(f'python_ok "{python}"', KEEP_TEST_ASKED=str(asked))
        assert asked.read_text().split() == ['-', 'arm64']

    def test_homebrew_is_not_the_way_to_a_python_on_linux(self, harness):
        script = ('find_python() { return 1; }; brew() { echo "ran:brew $*"; }; uv() { :; }; run() { echo "ran:$*"; }\n'
                  'python_ok() { return 0; }; python_version() { echo 3.12.7; }\n'
                  'ensure_python')
        result = on_linux(harness, script, HOME=str(harness.dir / 'home'))
        assert 'ran:brew' not in result.stdout and 'uv python install 3.12' in result.stdout

    def test_the_voice_requirements_come_with_pytorchs_cpu_index_on_linux_only(self, harness):
        """Contract with common/RequirementsChecker.TORCH_CPU_INDEX: an update must not swap the
        build the install chose — and on x86_64 the default build is the multi-GB CUDA one."""
        from common.RequirementsChecker import TORCH_CPU_INDEX
        harness.log.write_text('')
        script = 'PIP_EXPECTED_PACKAGES=1; run() { echo "run:$*"; }; install_requirements'
        linux = next(line for line in on_linux(harness, script).stdout.splitlines() if 'requirements-voice.txt' in line)
        assert f'--extra-index-url {TORCH_CPU_INDEX} ' in linux
        mac = next(line for line in harness.run(script).stdout.splitlines() if 'requirements-voice.txt' in line)
        assert 'index-url' not in mac


AS_ROOT = 'id() { if [ "$1" = -u ]; then echo 0; else command id "$@"; fi; }; '


class TestAnInstallAsRoot:
    """Where a new VM leaves its owner: told what it means and asked once, then installed without sudo."""

    ASKED = AS_ROOT + 'TTY=/dev/tty; confirm_root; echo went-on'

    def test_with_no_terminal_to_ask_on_the_install_goes_on_and_says_it_is_root(self, harness):
        result = on_linux(harness, AS_ROOT + LINUX_MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert 'check_linux' in ran(result) and 'launch' in ran(result)
        assert 'root' in result.stdout and harness.prompts == []

    def test_enter_is_a_yes(self, harness):
        harness.set_answers('')
        result = on_linux(harness, self.ASKED)
        assert result.returncode == 0 and 'went-on' in result.stdout
        assert len(harness.prompts) == 1

    @pytest.mark.parametrize('answers', [['n'], ['what', 'hm', '?']], ids=['no', 'no answer that is one'])
    def test_a_no_stops_before_a_folder_is_made_in_roots_home(self, harness, answers):
        """Seen on Ubuntu, of the refusal this question replaced: it left /root/Keep/log behind."""
        harness.set_answers(*answers)
        result = on_linux(harness, AS_ROOT + 'TTY=/dev/tty; refuse_before_anything; open_log; echo went-on')
        assert result.returncode == 1 and 'went-on' not in result.stdout
        assert not harness.keep_dir.exists()

    def test_anyone_else_is_asked_nothing(self, harness):
        result = on_linux(harness, 'TTY=/dev/tty; confirm_root; echo "sudo:[$SUDO]"')
        assert result.returncode == 0 and 'sudo:[sudo ]' in result.stdout
        assert harness.prompts == [] and 'root' not in result.stdout

    def test_root_installs_the_packages_itself_on_a_machine_with_no_sudo(self, harness):
        """A Debian installed with a root password has no sudo at all."""
        harness.installed('git', 'curl', 'ca-certificates', 'procps', 'libmagic1', 'openssh-client')
        harness.absent('sudo')
        apt = (f'env() {{ shift; "$@"; }}\n'
               f'apt-get() {{ echo "$*" >> "{harness.dir}/apt_get_calls"; local a on=""\n'
               f'  for a in "$@"; do\n'
               f'    if [ -n "$on" ]; then case "$a" in -*) ;; *) echo "$a" >> "{harness.dir}/installed" ;; esac; fi\n'
               f'    [ "$a" != install ] || on=1\n'
               f'  done; }}\n')
        result = on_linux(harness, AS_ROOT + A_PYTHON + apt + 'confirm_root; ensure_packages')
        assert result.returncode == 0, result.stdout
        assert harness.calls('sudo') == []
        assert [call.split('--no-install-recommends ', 1)[1].split() for call in harness.calls('apt_get')] \
            == [['ffmpeg', 'iproute2', 'libsndfile1']]
        assert 'sudo' not in result.stdout, "root was shown a command with sudo in it"

    def test_the_mac_still_refuses_root(self, harness):
        result = harness.run(AS_ROOT + 'check_mac; echo went-on')
        assert result.returncode == 1 and 'went-on' not in result.stdout


class TestWhereALinuxInstallIsRefused:
    def test_a_satellite_is_a_mac(self, harness):
        result = on_linux(harness, LINUX_MAIN, KEEP_ROLE=SATELLITE, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 1
        assert ran(result) == [] and 'Mac' in result.stdout
        assert not harness.keep_dir.exists(), "a folder was made for an install that is refused"

    def test_an_existing_satellite_config_is_refused_and_left_as_it_is(self, harness):
        """A folder copied over from a Mac."""
        existing_install(harness, EXISTING_SATELLITE)
        result = on_linux(harness, LINUX_MAIN)
        assert result.returncode == 1
        assert ran(result) == []
        assert (harness.keep_dir / 'config.yaml').read_text() == EXISTING_SATELLITE

    @pytest.mark.parametrize('name', ['My Keep', 'Keep 100%', "Marcus' Keep", 'Keep\\backup'])
    def test_a_folder_start_sh_would_refuse_is_refused_before_anything_is_made(self, harness, name):
        """The names test_start_sh.py has scripts/service.sh refuse: an install there would be
        cloned, built and then never start."""
        harness.keep_dir = harness.dir / name
        result = on_linux(harness, LINUX_MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 1
        assert ran(result) == [] and not harness.keep_dir.exists()
        assert 'KEEP_DIR=' in result.stdout

    def test_a_plain_name_that_is_a_symlink_to_such_a_folder_is_refused_too(self, harness):
        """start.sh writes the unit for the folder it is really in (`pwd -P`)."""
        (harness.dir / 'My Keep').mkdir()
        harness.keep_dir.symlink_to(harness.dir / 'My Keep')
        result = on_linux(harness, LINUX_MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 1
        assert ran(result) == [] and list((harness.dir / 'My Keep').iterdir()) == []
        assert 'systemd' in result.stdout and 'KEEP_DIR=' in result.stdout

    @pytest.mark.parametrize('name, unsafe', [*((name, True) for name in UNIT_UNSAFE_NAMES),
                                              *((name, False) for name in UNIT_SAFE_NAMES)],
                             ids=[repr(name) for name in UNIT_UNSAFE_NAMES + UNIT_SAFE_NAMES])
    def test_the_installer_refuses_exactly_the_folders_service_sh_refuses(self, harness, name, unsafe):
        """The two scripts carry the set apart (the installer runs before a checkout exists):
        test_start_sh.py asks scripts/service.sh about the same names."""
        result = on_linux(harness, 'if unit_unsafe "$FOLDER"; then printf refused; else printf fine; fi',
                          FOLDER=f'/home/marcus/{name}')
        assert result.stdout.endswith('refused' if unsafe else 'fine')

    def test_such_a_folder_is_fine_on_a_mac(self, harness):
        harness.keep_dir = harness.dir / 'My Keep'
        assert ran(harness.run(MAIN, KEEP_NO_TELEMETRY='1'))

    def test_letters_outside_ascii_are_fine_on_linux(self, harness):
        harness.keep_dir = harness.dir / 'Kęp-ö'
        assert ran(on_linux(harness, LINUX_MAIN, KEEP_NO_TELEMETRY='1', LC_ALL='C'))


# Seen from a terminal: the harness's `ask` answers from its file whatever TTY names.
ASKED = 'TTY=/dev/tty; ensure_browser; echo "state:$BROWSER_STATE"; summary'
ARM_UBUNTU, ARM_DEBIAN, X86 = (UBUNTU, 'aarch64'), (DEBIAN, 'aarch64'), (UBUNTU, 'x86_64')


class TestTheBrowserStep:
    """Without a Chrome or Chromium the installer offers one and installs it after a yes; the server
    runs without, so neither a no nor a failed install stops the install."""

    def linux(self, harness, machine, script=ASKED, sudo_installs=True, **env):
        """`sudo_installs`: a sudo that is handed an install leaves a Chromium where the snap puts it."""
        release, arch = machine
        harness.os_release.write_text(release)
        harness.absent(*BROWSERS)
        installs = (f'eval "real_$(declare -f sudo)"\n'
                    f'sudo() {{ real_sudo "$@" || return; case " $* " in *" install "*) mkdir -p "$SNAP_BIN"; '
                    f': > "$SNAP_BIN/chromium"; chmod +x "$SNAP_BIN/chromium" ;; esac; }}\n') if sudo_installs else ''
        return on_linux(harness, f'uname() {{ echo {arch}; }}\n{installs}{script}', **env)

    def mac(self, harness, script=ASKED, **env):
        harness.absent(*BROWSERS)
        harness.system_apps.mkdir(exist_ok=True)
        return harness.run(script, **env)

    @pytest.mark.parametrize('machine, command', [
        (X86, 'apt-get install -y'), (ARM_DEBIAN, 'apt-get install -y chromium'), (ARM_UBUNTU, 'snap install chromium'),
    ], ids=['x86_64', 'Debian on ARM', 'Ubuntu on ARM'])
    def test_a_yes_installs_the_browser_of_the_machine_with_sudo(self, harness, machine, command):
        harness.answers = harness.dir / 'answers'
        harness.answers.write_text('y\n')
        result = self.linux(harness, machine)
        assert result.returncode == 0, result.stdout
        assert 'state:installed' in result.stdout and len(harness.prompts) == 1
        (install,) = [call for call in harness.calls('sudo') if ' install ' in call]
        assert command in install
        assert 'cannot search or browse' not in result.stdout

    def test_on_x86_64_what_apt_installs_is_the_deb_downloaded_from_google(self, harness):
        harness.answers = harness.dir / 'answers'
        harness.answers.write_text('\n')
        self.linux(harness, X86)
        (download,) = [call for call in harness.curl_calls.read_text().splitlines() if '.deb' in call]
        saved_as = re.search(r'-o (\S+\.deb) https://dl\.google\.com/', download).group(1)
        (install,) = [call for call in harness.calls('sudo') if ' install ' in call]
        assert install.endswith(saved_as), "apt was handed something else than the file curl wrote"
        assert not Path(saved_as).exists(), "the downloaded package was left behind"

    @pytest.mark.parametrize('answers', ['n\n', 'what\nhm\n?\n'], ids=['no', 'no answer that is one'])
    def test_a_no_installs_nothing_and_the_summary_says_how_to(self, harness, answers):
        harness.answers = harness.dir / 'answers'
        harness.answers.write_text(answers)
        result = self.linux(harness, ARM_DEBIAN)
        assert result.returncode == 0, result.stdout
        assert 'state:declined' in result.stdout and harness.calls('sudo') == []
        assert 'cannot search or browse' in result.stdout and 'apt-get install -y chromium' in result.stdout

    @pytest.mark.parametrize('system', [MAC, LINUX])
    def test_without_a_terminal_nothing_is_asked_and_nothing_installed(self, harness, system):
        harness.answers = harness.dir / 'answers'
        harness.answers.write_text('y\n')
        harness.absent(*BROWSERS)
        result = harness.run('ensure_browser; echo "state:$BROWSER_STATE"', KEEP_OS=system)
        assert result.returncode == 0, result.stdout
        assert 'state:unasked' in result.stdout and harness.prompts == []
        assert harness.calls('sudo') == [] and harness.calls('hdiutil') == []
        assert 'KEEP_BROWSER' in result.stdout, "the way to have it installed unattended is not said"

    @pytest.mark.parametrize('value, state, installs', [('1', 'installed', 1), ('0', 'declined', 0)])
    def test_keep_browser_answers_the_question(self, harness, value, state, installs):
        result = self.linux(harness, ARM_UBUNTU, KEEP_BROWSER=value)
        assert f'state:{state}' in result.stdout and harness.prompts == []
        assert len([call for call in harness.calls('sudo') if ' install ' in call]) == installs

    def test_a_keep_browser_that_is_neither_stops_before_anything_is_installed(self, harness):
        result = self.linux(harness, ARM_UBUNTU, KEEP_BROWSER='maybe')
        assert result.returncode == 1 and 'KEEP_BROWSER' in result.stdout
        assert harness.calls('sudo') == []

    @pytest.mark.parametrize('system', [MAC, LINUX])
    def test_a_browser_that_is_there_is_not_asked_about(self, harness, system):
        harness.absent(*BROWSERS[1:])
        result = harness.run(f'{BROWSERS[0]}() {{ :; }}; TTY=/dev/tty; ensure_browser; echo "state:$BROWSER_STATE"',
                             KEEP_OS=system)
        assert 'state:found' in result.stdout and harness.prompts == []

    def test_an_install_that_fails_does_not_stop_the_install(self, harness):
        harness.flag('apt_broken')
        result = self.linux(harness, ARM_DEBIAN, sudo_installs=False, KEEP_BROWSER='1')
        assert result.returncode == 0, result.stdout
        assert 'state:failed' in result.stdout
        assert 'dpkg was interrupted' in result.stdout, "apt's own words are not shown"
        assert 'apt-get install -y chromium' in result.stdout.split('Keep is installed')[1]

    def test_apt_lists_that_know_no_package_are_refreshed_once(self, harness):
        harness.flag('apt_lists_empty')
        result = self.linux(harness, ARM_DEBIAN, KEEP_BROWSER='1')
        assert 'state:installed' in result.stdout
        assert [call.split('apt-get ')[1].split()[0] for call in harness.calls('sudo')] == ['install', 'update', 'install']

    def test_sudo_that_cannot_ask_for_its_password_installs_nothing(self, harness):
        harness.flag('sudo_needs_password')
        result = self.linux(harness, ARM_DEBIAN, script='ensure_browser; echo "state:$BROWSER_STATE"', KEEP_BROWSER='1')
        assert result.returncode == 0 and 'state:failed' in result.stdout
        assert not any(' install ' in call for call in harness.calls('sudo'))

    def test_a_snap_chromium_is_found_where_the_shell_has_no_snap_folder_on_its_path(self, harness):
        """The service's PATH has /snap/bin (scripts/service.sh); an ssh command's may not."""
        harness.absent(*BROWSERS)
        harness.snap_bin.mkdir(parents=True)
        (harness.snap_bin / 'chromium').write_text('')
        (harness.snap_bin / 'chromium').chmod(0o755)
        result = on_linux(harness, 'ensure_browser; echo "state:$BROWSER_STATE"')
        assert 'state:found' in result.stdout

    def test_on_a_mac_a_yes_puts_googles_chrome_in_applications(self, harness):
        harness.answers = harness.dir / 'answers'
        harness.answers.write_text('yes\n')
        result = self.mac(harness)
        assert result.returncode == 0, result.stdout
        assert 'state:installed' in result.stdout
        assert os.access(harness.system_apps / CHROME_BINARY, os.X_OK)
        assert 'dl.google.com' in harness.curl_calls.read_text()
        assert harness.calls('sudo') == [], "a Mac's install needs no password"
        assert 'cannot search or browse' not in result.stdout
        assert any(call.startswith('detach') for call in harness.calls('hdiutil')), "the disk image was left mounted"

    def test_the_signature_asked_for_is_that_of_googles_developer_id(self, harness):
        """Contract with Apple's code signing: EQHXZ8M8AV is the team Google signs Chrome with."""
        self.mac(harness, KEEP_BROWSER='1')
        (check,) = harness.calls('codesign')
        assert 'EQHXZ8M8AV' in check and check.endswith(CHROME_APP)

    def test_an_app_that_is_not_googles_is_not_copied(self, harness):
        harness.flag('not_googles')
        result = self.mac(harness, KEEP_BROWSER='1')
        assert result.returncode == 0, result.stdout
        assert 'state:failed' in result.stdout and harness.calls('ditto') == []
        assert list(harness.system_apps.iterdir()) == []
        assert 'cannot search or browse' in result.stdout

    @pytest.mark.skipif(os.geteuid() == 0, reason='root writes to any folder')
    def test_a_user_who_may_not_write_to_applications_gets_it_in_their_own(self, harness):
        harness.system_apps.mkdir()
        harness.system_apps.chmod(0o555)
        result = self.mac(harness, KEEP_BROWSER='1')
        assert 'state:installed' in result.stdout
        assert os.access(harness.user_apps / CHROME_BINARY, os.X_OK)

    def test_an_app_of_that_name_that_cannot_be_run_is_left_as_it_is(self, harness):
        (harness.system_apps / CHROME_APP).mkdir(parents=True)
        (harness.system_apps / CHROME_APP / 'kept').write_text('x')
        result = self.mac(harness, KEEP_BROWSER='1')
        assert result.returncode == 0 and 'state:failed' in result.stdout
        assert [path.name for path in (harness.system_apps / CHROME_APP).iterdir()] == ['kept']

    def test_every_mac_app_webaccess_would_start_is_found(self, harness, monkeypatch):
        """Contract with WebAccess: an app it probes that the installer missed would be installed twice."""
        from assistant.tools.WebAccess import WebAccess
        from common import Platform
        monkeypatch.setattr(Platform, 'current', lambda: Platform.MAC)
        monkeypatch.setenv('HOME', str(harness.user_apps.parent))
        probed = WebAccess._chrome_search_paths()
        assert any(path.startswith(str(harness.user_apps)) for path in probed)
        harness.absent(*BROWSERS)
        for path in probed:
            here = Path(str(path).replace('/Applications/', f'{harness.system_apps}/', 1)) if path.startswith('/Applications/') else Path(path)
            here.parent.mkdir(parents=True)
            here.write_text('')
            here.chmod(0o755)
            result = harness.run('ensure_browser; echo "state:$BROWSER_STATE"')
            assert 'state:found' in result.stdout, path
            here.unlink()


class TestTheLinuxInstallEndToEnd:
    def test_the_linux_steps_run_in_order_and_the_macs_two_do_not(self, harness):
        result = on_linux(harness, LINUX_MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert ran(result) == ['check_linux', 'ensure_packages', 'ensure_browser', 'ensure_python', 'ensure_repo',
                               'ensure_venv', 'install_requirements', 'python_steps', 'launch']
        counted = steps(result)
        assert counted == [(n, len(counted)) for n in range(1, len(counted) + 1)]

    def test_lingering_is_asked_for_the_installing_user_without_sudo(self, harness):
        on_linux(harness, LINUX_MAIN, KEEP_NO_TELEMETRY='1')
        (call,) = harness.calls('loginctl')
        assert call.split()[-2:] == ['enable-linger', USER_NAME]
        assert harness.calls('sudo') == []

    def test_a_mac_install_asks_neither_systemd_nor_apt_anything(self, harness):
        result = harness.run(MAIN, KEEP_NO_TELEMETRY='1')
        assert result.returncode == 0, result.stdout
        assert not any(harness.calls(tool) for tool in ('sudo', 'apt_get', 'systemctl', 'loginctl'))

    SUMMARY = 'BROWSER=/usr/bin/chromium; LINGER=on; summary'

    def test_the_summary_says_how_to_look_at_stop_and_reach_the_service(self, harness):
        said = on_linux(harness, self.SUMMARY).stdout
        for fact in ('systemctl --user status keep', 'journalctl --user -u keep', f'{harness.keep_dir}/log/raw-floxy.log',
                     'systemctl --user disable keep.service', f'{harness.keep_dir}/stop.sh', 'ssh -t',
                     f'{harness.keep_dir}/keep.sh'):
            assert fact in said, fact
        for mac_only in ('Terminal', 'Full Disk Access', 'microphone', 'macOS'):
            assert mac_only not in said, mac_only
        assert 'enable-linger' not in said and 'apt-get' not in said

    def test_the_macs_summary_names_no_systemd(self, harness):
        said = harness.run(self.SUMMARY).stdout
        assert 'systemctl' not in said and 'ssh' not in said and f'{harness.keep_dir}/start.sh' in said
        assert 'lan_access' not in said, "the Mac's summary changed"

    @pytest.mark.parametrize('config, answers', [
        ('api_keys:\n  anthropic: x\n', 'this machine only'),
        ('interfaces:\n  lan_access: false\n', 'this machine only'),
        ('interfaces:\n  lan_access: true\n', 'the whole network'),
    ], ids=['a fresh config', 'off', 'on'])
    def test_the_summary_says_who_reaches_the_server_as_config_yaml_has_it(self, harness, config, answers):
        """A Linux server has no screen: the phone app is how most people would reach it, and it
        cannot until interfaces.lan_access is on."""
        harness.keep_dir.mkdir(parents=True, exist_ok=True)
        (harness.keep_dir / 'config.yaml').write_text(config)
        said = on_linux(harness, self.SUMMARY).stdout
        assert 'interfaces.lan_access' in said and answers in said and 'phone app' in said

    def test_a_refused_linger_is_said_with_the_command_that_turns_it_on(self, harness):
        """Without it the server stops when the ssh session that installed it ends."""
        harness.flag('linger_refused')
        said = on_linux(harness, 'enable_linger; summary').stdout
        assert 'sudo loginctl enable-linger' in said

    @pytest.mark.parametrize('release, arch, advice, unwanted', [
        (UBUNTU, 'x86_64', 'google-chrome-stable_current_amd64.deb', 'snap'),
        (DEBIAN, 'aarch64', 'apt-get install -y chromium', 'google-chrome'),
        (UBUNTU, 'aarch64', 'snap', 'amd64'),
    ], ids=['x86_64', 'Debian on ARM', 'Ubuntu on ARM'])
    def test_without_a_browser_the_summary_says_what_to_install_and_installs_nothing(self, harness, release, arch, advice, unwanted):
        harness.os_release.write_text(release)
        harness.absent(*BROWSERS)
        result = on_linux(harness, f'uname() {{ echo {arch}; }}; find_browser; summary')
        assert result.returncode == 0, result.stdout
        assert advice in result.stdout and unwanted not in result.stdout
        assert harness.calls('sudo') == [] and harness.calls('apt_get') == []

    def test_a_browser_webaccess_would_find_is_found(self, harness):
        """Contract with WebAccess, which looks for Chrome under the same names."""
        from assistant.tools.WebAccess import WebAccess
        assert list(WebAccess._CHROME_PATH_NAMES) == BROWSERS
        harness.absent(*BROWSERS[:-1])
        result = on_linux(harness, f'{BROWSERS[-1]}() {{ :; }}; find_browser; summary')
        assert 'apt-get' not in result.stdout and BROWSERS[-1] in result.stdout

    def start_script(self, harness) -> Path:
        """A start.sh that only says it ran, and whether it was given a terminal."""
        harness.keep_dir.mkdir()
        (harness.keep_dir / 'start.sh').symlink_to(DOUBLES / 'start.sh')
        return harness.dir / 'started'

    def test_without_a_terminal_a_linux_install_still_starts_the_service(self, harness):
        """ssh box 'curl ... | ANTHROPIC_API_KEY=... bash': the unit needs no window, unlike the Mac's Terminal launch."""
        started = self.start_script(harness)
        result = on_linux(harness, 'launch', KEEP_TEST_STARTED=str(started))
        assert result.returncode == 0, result.stdout
        assert started.read_text().strip() == 'none'
        assert f'{harness.keep_dir}/keep.sh' in result.stdout

    def test_without_a_terminal_a_mac_install_does_not_start(self, harness):
        started = self.start_script(harness)
        assert harness.run('launch', KEEP_TEST_STARTED=str(started)).returncode == 0
        assert not started.exists()

    def test_keep_no_start_starts_nothing_on_linux_either(self, harness):
        started = self.start_script(harness)
        assert on_linux(harness, 'launch', KEEP_NO_START='1', KEEP_TEST_STARTED=str(started)).returncode == 0
        assert not started.exists()

    @pytest.mark.parametrize('answer, starts', [('manual', False), ('env_manual', False), ('anthropic', True)],
                             ids=['a custom setup at the question', 'KEEP_AI=manual', 'an API key'])
    def test_an_install_whose_owner_writes_the_model_in_is_not_started(self, harness, answer, starts):
        """`ai_choice` is a contract with common/install/__main__.py, which logs the answer: a
        start would meet a config.yaml that names no model."""
        started = self.start_script(harness)
        steps = f'python_steps() {{ printf "report: ai_offered=mac\\nreport: ai_choice={answer}\\n" >> "$LOG"; }}\n'
        result = on_linux(harness, steps + 'configure; launch', KEEP_TEST_STARTED=str(started))
        assert result.returncode == 0, result.stdout
        assert started.exists() is starts
        assert ('config.yaml' in result.stdout) is not starts


class TestLinuxTelemetry:
    EVENT = 'TELEMETRY_ID=11111111-2222-4333-8444-555555555555; telemetry_started'

    def properties(self, harness) -> dict:
        (line,) = harness.curl_calls.read_text().splitlines()
        return json.loads(re.search(r'-d (\{.*\}) https://', line).group(1))['properties']

    def test_the_chip_is_the_architecture_and_the_cpu_model(self, harness):
        (harness.dir / 'cpuinfo').write_text('processor\t: 0\nvendor_id\t: GenuineIntel\n'
                                             'model name\t: Fictional Core 47L @ 2.40GHz\nflags\t\t: fpu vme\n')
        on_linux(harness, self.EVENT)
        properties = self.properties(harness)
        assert properties['chip'] == f'{ARCH} Fictional Core 47L @ 2.40GHz'
        assert properties['os'] == 'Linux' and properties['distribution'] == 'Ubuntu 24.04.1 LTS'
        assert 'macos' not in properties

    def test_a_board_whose_cpuinfo_names_no_model_reports_the_architecture(self, harness):
        (harness.dir / 'cpuinfo').write_text('processor\t: 0\nBogoMIPS\t: 50.00\nFeatures\t: fp asimd\n')
        on_linux(harness, self.EVENT)
        assert self.properties(harness)['chip'] == ARCH

    def test_an_install_id_is_minted_where_there_is_no_uuidgen(self, harness):
        """Debian has uuidgen in a package of its own; the id must not come out empty, or the
        install is never heard of."""
        (harness.dir / 'uuid').write_text('11111111-2222-4333-8444-555555555555\n')
        result = on_linux(harness, f'uuidgen() {{ return 127; }}; KERNEL_UUID="{harness.dir}/uuid"; init_telemetry; echo "id=$TELEMETRY_ID"')
        assert 'id=11111111-2222-4333-8444-555555555555' in result.stdout


BARE_PATH = '/usr/bin:/bin'     # no `keep` of the machine's own on it, and not the launcher's folder


class TestTheKeepCommand:
    """`keep` from any folder: a launcher in ~/.local/bin, and a summary that names the command
    only where the shell would find it."""
    INSTALLED = 'ensure_launcher; BROWSER=/usr/bin/chromium; LINGER=on; summary'

    def install(self, harness, system=MAC, shell='/bin/zsh', on_path=False, script=INSTALLED):
        harness.home.mkdir(exist_ok=True)
        harness.keep_dir.mkdir(exist_ok=True)
        path = f'{harness.bin_dir}:{BARE_PATH}' if on_path else BARE_PATH
        result = harness.run(script, KEEP_OS=system, HOME=str(harness.home), SHELL=shell, PATH=path)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    def tip(self, said: str) -> list[str]:
        return [line.strip() for line in said.splitlines() if line.strip().startswith('echo ')]

    def test_the_launcher_runs_the_installs_keep_sh_from_any_folder_with_its_arguments(self, harness):
        """keep.sh finds its checkout by its own path, so it must be run by that path — in a folder
        whose name the shell would split."""
        keep_dir = harness.dir / "Marcus's Keep"
        keep_dir.mkdir()
        (keep_dir / 'keep.sh').write_text('echo "ran:$0"; printf "arg:%s\\n" "$@"\n')
        (keep_dir / 'keep.sh').chmod(0o755)
        self.install(harness, script=f'KEEP_DIR="{keep_dir}"; ensure_launcher')
        launcher = harness.bin_dir / 'keep'
        assert launcher.stat().st_mode & stat.S_IXUSR
        result = spawn(['bash', str(launcher), 'one two', 'three'])
        assert result.stdout.splitlines() == [f'ran:{keep_dir}/keep.sh', 'arg:one two', 'arg:three']

    @pytest.mark.parametrize('system', [MAC, LINUX])
    def test_on_the_path_the_summary_says_keep_and_gives_no_tip(self, harness, system):
        said = self.install(harness, system, on_path=True)
        assert re.search(r'^\s*Console\s+keep\b', said, re.M) and f'{harness.keep_dir}/keep.sh' not in said.split('ssh -t')[0]
        assert self.tip(said) == []

    @pytest.mark.parametrize('system, shell, existing, profile', [
        (MAC, '/bin/zsh', (), '.zprofile'),
        (LINUX, '/usr/bin/zsh', (), '.zshrc'),
        (LINUX, '/bin/bash', (), '.profile'),
        (MAC, '/bin/bash', ('.bash_profile',), '.bash_profile'),
    ], ids=['zsh on a Mac', 'zsh on Linux', 'bash', 'bash with a .bash_profile'])
    def test_off_the_path_the_tip_is_a_line_that_puts_keep_on_it(self, harness, system, shell, existing, profile):
        """The line is run as shown, and a shell that then reads the profile finds the launcher."""
        harness.home.mkdir()
        for name in existing:
            (harness.home / name).write_text('# the profile this user already has\n')
        said = self.install(harness, system, shell)
        assert f'{harness.keep_dir}/keep.sh' in said, 'the command that works right now is still shown'
        (line,) = self.tip(said)
        # The prelude moves the launcher's folder into tmp_path; an install's own is under $HOME.
        line = line.replace(str(harness.bin_dir), '$HOME/.local/bin')
        env = {'HOME': str(harness.home), 'PATH': BARE_PATH}
        assert spawn(['bash', '-c', line], env=env).returncode == 0
        found = spawn(['bash', '-c', f'. "$HOME/{profile}"; command -v keep'], env=env).stdout.strip()
        assert found == str(harness.bin_dir / 'keep')

    def test_an_installs_own_tip_names_the_folder_by_home(self, harness):
        """As the installer runs for real: the folder under $HOME, written so that the profile
        line holds no user name."""
        said = self.install(harness, script=f'BIN_DIR="$HOME/.local/bin"; {self.INSTALLED}')
        (line,) = self.tip(said)
        assert '"$HOME/.local/bin:$PATH"' in line and str(harness.home) not in line

    @pytest.mark.parametrize('system', [MAC, LINUX])
    def test_a_profile_that_already_names_the_folder_is_not_added_to(self, harness, system):
        """Ubuntu's ~/.profile puts ~/.local/bin on PATH at a login that finds the folder: a second
        line would be noise, a new login is all that is missing."""
        harness.home.mkdir()
        (harness.home / '.profile').write_text(f'if [ -d "{harness.bin_dir}" ]; then PATH="{harness.bin_dir}:$PATH"; fi\n')
        said = self.install(harness, system, '/bin/bash')
        assert self.tip(said) == [] and '~/.profile' in said

    def test_a_shell_whose_profile_is_not_known_gets_no_line_to_paste(self, harness):
        said = self.install(harness, shell='/usr/bin/fish')
        assert self.tip(said) == [] and str(harness.bin_dir) in said

    @pytest.mark.parametrize('foreign', ['a file', 'a link'])
    def test_a_keep_that_is_somebody_elses_is_left_as_it_is(self, harness, foreign):
        harness.bin_dir.mkdir(parents=True)
        target, other = harness.bin_dir / 'keep', harness.dir / 'another_keep'
        other.write_text('#!/bin/sh\necho the password manager\n')
        if foreign == 'a link':
            target.symlink_to(other)
        else:
            target.write_text(other.read_text())
        said = self.install(harness, on_path=True)
        assert target.is_symlink() == (foreign == 'a link') and target.read_text() == other.read_text()
        assert f'{harness.keep_dir}/keep.sh' in said and self.tip(said) == []

    def test_a_rerun_from_another_folder_points_the_launcher_there(self, harness):
        self.install(harness)
        moved = harness.dir / 'KeepMoved'
        moved.mkdir()
        self.install(harness, script=f'KEEP_DIR="{moved}"; ensure_launcher')
        assert f'{moved}/keep.sh' in (harness.bin_dir / 'keep').read_text()
        assert f'{harness.keep_dir}/keep.sh' not in (harness.bin_dir / 'keep').read_text()

    def test_another_keep_earlier_on_the_path_is_not_what_the_summary_names(self, harness):
        """`keep` would start that program: the summary gives the path, and no line that would not help."""
        earlier = harness.dir / 'earlier'
        earlier.mkdir()
        (earlier / 'keep').symlink_to(DOUBLES / 'start.sh')
        harness.home.mkdir()
        harness.keep_dir.mkdir()
        result = harness.run(self.INSTALLED, HOME=str(harness.home), SHELL='/bin/zsh',
                             PATH=f'{earlier}:{harness.bin_dir}:{BARE_PATH}')
        assert not re.search(r'^\s*Console\s+keep\b', result.stdout, re.M) and self.tip(result.stdout) == []
        assert f'{harness.keep_dir}/keep.sh' in result.stdout

    def test_a_folder_that_cannot_be_made_does_not_stop_the_install(self, harness):
        harness.home.mkdir()
        (harness.home / '.local').write_text('a file where the folder would go\n')
        said = self.install(harness)
        assert f'{harness.keep_dir}/keep.sh' in said and self.tip(said) == []

    @pytest.mark.parametrize('role, written', [({}, True), ({'KEEP_ROLE': SATELLITE}, False)], ids=['server', 'satellite'])
    def test_an_install_writes_the_launcher_for_a_server_and_not_for_a_satellite(self, harness, role, written):
        """A satellite has no console to open."""
        result = harness.run(MAIN, KEEP_NO_TELEMETRY='1', **role)
        assert result.returncode == 0, result.stdout
        assert (harness.bin_dir / 'keep').exists() == written


LOCAL_SERVER = ('local_backend: openai\nopenai_compatible:\n  model: Qwen3.8-27B-oQ4e-mtp\nvault:\n  key: x\n'
                f'telemetry:\n  enabled: true\n  id: {INSTALL_ID}\n')
CLOUD_SERVER = f'api_keys:\n  anthropic: sk-ant-typed-47L\nvault:\n  key: x\ntelemetry:\n  enabled: true\n  id: {INSTALL_ID}\n'


class TestALocalAiInstall:
    """What bash says of an install on a local model: it reads `local_backend` back from the
    config.yaml Python wrote (src/common/install), for the summary and the install report."""

    def finished(self, harness) -> dict:
        events = [json.loads(re.search(r'-d (\{.*\}) https://', line).group(1)) for line in harness.curl_calls.read_text().splitlines()]
        return next(event for event in events if event['event'] == 'install_finished')['properties']

    @pytest.mark.parametrize('config, kind', [
        (LOCAL_SERVER, 'ai=local'), ('local_backend: ollama\n', 'ai=local'), ('local_backend: "ds4"   # ours\n', 'ai=local'),
        ('local_backend: None\n', 'ai=cloud'), ('local_backend: none   # the default\n', 'ai=cloud'), (CLOUD_SERVER, 'ai=cloud'),
    ], ids=['openai', 'ollama', 'ds4, quoted', 'None', 'none with a comment', 'no key'])
    def test_local_is_any_backend_but_none(self, harness, config, kind):
        """Contract with config.yaml's `local_backend` key (config.example.yaml)."""
        existing_install(harness, config)
        assert harness.run('printf "[%s]" "$(telemetry_ai)"').stdout == f'[{kind}]'

    def test_a_satellite_thinks_nowhere(self, harness):
        existing_install(harness, EXISTING_SATELLITE)
        assert harness.run('ROLE=imessage_satellite; printf "[%s]" "$(telemetry_ai)"').stdout == '[]'

    def test_the_config_python_wrote_is_read_back_as_local_with_its_model(self, harness):
        from common.install.InstallConfig import InstallConfig
        from common.install.LocalRunner import LocalModel

        from .common.install.fakes import ScriptedTerminal
        harness.keep_dir.mkdir()
        env = {'KEEP_DIR': str(harness.keep_dir), 'KEEP_INSTALL_BRANCH': 'release', 'KEEP_INSTALL_TELEMETRY_ID': INSTALL_ID}
        InstallConfig(ScriptedTerminal(), env).write_server('', '', LocalModel('Qwen3.8-27B-oQ4e-mtp', 'http://127.0.0.1:8011/v1', 'omlx-key-47L'))
        result = harness.run('echo "backend=[$(config_value local_backend)] model=[$(config_value openai_compatible model)]"; '
                             'echo "$(telemetry_ai)"; init_telemetry; echo "id=[$TELEMETRY_ID]"')
        assert 'backend=[openai] model=[Qwen3.8-27B-oQ4e-mtp]' in result.stdout
        assert 'ai=local' in result.stdout and f'id=[{INSTALL_ID}]' in result.stdout

    @pytest.mark.parametrize('config, kind', [(LOCAL_SERVER, 'local'), (CLOUD_SERVER, 'cloud')])
    def test_the_install_report_says_where_the_install_thinks(self, harness, config, kind):
        existing_install(harness, config)
        result = harness.run(MAIN)
        assert result.returncode == 0, result.stdout
        assert self.finished(harness)['ai'] == kind

    def test_a_satellites_report_carries_no_ai(self, harness):
        existing_install(harness, EXISTING_SATELLITE.replace('enabled: false', f'enabled: true\n  id: {INSTALL_ID}'))
        result = harness.run(MAIN, KEEP_ROLE=SATELLITE)
        assert result.returncode == 0, result.stdout
        assert 'ai' not in self.finished(harness)

    def test_the_summary_says_the_model_runs_here_and_how_to_go_back(self, harness):
        existing_install(harness, LOCAL_SERVER)
        said = harness.run('summary').stdout
        assert 'Qwen3.8-27B-oQ4e-mtp' in said and 'oMLX' in said
        assert 'local_backend: none' in said and 'api_keys.anthropic' in said
        its_own = harness.run('local_ai_summary').stdout
        assert its_own.strip() and its_own in said
        assert 'privat' not in its_own.lower(), "telemetry is on: a local install is not called private"

    def test_a_cloud_installs_summary_says_nothing_of_it(self, harness):
        existing_install(harness, CLOUD_SERVER)
        result = harness.run('summary')
        assert result.returncode == 0, result.stdout
        assert 'oMLX' not in result.stdout and 'local_backend' not in result.stdout

    def test_a_linux_servers_summary_says_nothing_of_it_either(self, harness):
        existing_install(harness, CLOUD_SERVER)
        result = harness.run('LINGER=on; summary', KEEP_OS=LINUX)
        assert result.returncode == 0, result.stdout
        assert 'oMLX' not in result.stdout

    @pytest.mark.parametrize('system', [{}, {'KEEP_OS': LINUX}], ids=['a Mac', 'Linux'])
    def test_a_custom_setups_summary_says_the_model_is_still_to_be_written_in(self, harness, system):
        existing_install(harness, f'vault:\n  key: x\ntelemetry:\n  enabled: true\n  id: {INSTALL_ID}\n')
        answered = harness.run('LINGER=on; REPORT=(ai_offered=yes ai_choice=manual); summary', **system)
        keyed = harness.run('LINGER=on; REPORT=(ai_offered=yes ai_choice=anthropic); summary', **system)
        assert answered.returncode == 0 and keyed.returncode == 0, answered.stdout + keyed.stdout
        assert 'config.example.yaml' in answered.stdout and 'config.example.yaml' not in keyed.stdout
