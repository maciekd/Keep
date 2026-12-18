# Manual installation

These are the steps the [installer](../install.sh) runs for you. Follow them to install Keep by hand, or read them to see what the installer does.

You need a Mac with Apple Silicon (macOS 14 or newer) or Ubuntu/Debian, and 10 GB of free disk.

## 1. Get git and Python 3.12

**Mac**, with [Homebrew](https://brew.sh):
```bash
xcode-select --install
brew install python@3.12
```

**Ubuntu 24.04**:
```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates ffmpeg iproute2 procps libsndfile1 libmagic1 openssh-client python3.12 python3.12-venv
```
Debian has no Python 3.12 package: leave out the last two and get it with [uv](https://docs.astral.sh/uv/) (`uv python install 3.12`).

Keep searches the web with Chrome or Chromium. Install one if you have neither; the rest of Keep works without it.

## 2. Download Keep

```bash
git clone --branch release https://github.com/maciekd/Keep.git ~/Keep
cd ~/Keep
```

## 3. Install the Python packages

They go into `~/Keep/.venv`, apart from any other Python on your machine.

**Mac**:
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-voice.txt
```

**Linux**:
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-voice.txt
```

## 4. Choose your AI

Create `~/Keep/config.yaml`:
```yaml
api_keys:
  anthropic: YOUR_ANTHROPIC_API_KEY
vault:
  key: CHANGE_ME   # a long random password; it encrypts the secrets Keep stores for you
telemetry:
  enabled: true    # false turns it off
```

The [privacy section](../readme.md#privacy) says what telemetry sends. Keep a copy of the vault key: without it the stored secrets are lost.

Not using an Anthropic API key? Leave out `api_keys` and add one of these:

| You have | Add to `config.yaml` | Also |
|---|---|---|
| Claude plan | `cloud_backend: claude_plan` | Install [Claude Code](https://claude.com/claude-code) and run `claude auth login` |
| ChatGPT plan | `cloud_backend: chatgpt_plan` | Type `//chatgpt_login` in the chat once Keep runs |
| OpenAI API key | `cloud_backend: openai` | Put the key in `api_keys` as `openai:` |
| Local model | See [local AI](local-ai.md) | |

Then make the file readable by you only:
```bash
chmod 600 config.yaml
```

## 5. Start Keep

```bash
./start.sh
```

The chat opens in your terminal, and Keep takes you through the rest. `./stop.sh` stops it, `./keep.sh` opens the chat again.

On Linux Keep runs as a service of your own user. To keep it running while you are logged out:
```bash
loginctl enable-linger
```

## What the installer does on top

- Checks your system, memory, disk and network first.
- Uses the Python 3.12 you have. If there is none, it installs one with Homebrew or uv, next to your other versions.
- Asks before it installs Chrome or Chromium.
- Asks which AI you want, tests it, and writes `config.yaml` with a random vault key.
- Adds a `keep` command in `~/.local/bin` that opens the chat.
- Reports whether the install worked, or the step it failed in. To turn this and Keep's own telemetry off, end the install command with `| KEEP_NO_TELEMETRY=1 bash`.

On Linux it uses `sudo` for the system packages and the browser, and shows you each command first. Run as root — where a new VM often leaves you — it first says that Keep and its assistant then have full control of the machine and asks whether to continue; it then runs those commands itself. On a Mac it never runs as root. On a Mac it uses no `sudo`; if you choose local AI and don't have Homebrew, Homebrew's own installer asks for your password.

Everything it did is in `~/Keep/log/install.log`.

<img src="https://count.keep-ai.dev/manual-install.gif" width="1" height="1" alt="">
