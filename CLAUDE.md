# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Keep this file short.** It is loaded whole into every session. It holds the rules, the commands and the map. How a
thing works belongs in its module's docstring, why it is built that way in its plan (`docs/plans/`): a new feature gets
at most a line here.

## Code
Claude: this codebase is yours - how it's built is your call, and you'll keep building on it. Feel free to simplify, clean up and refactor when appropriate.

## Project Overview

Keep is an AI assistant: a Python server (`floxy_ai_server.py`) with multiple LLM backends (Claude,
GPT, Gemini, local models). This repository is the server. Its clients are called "Outposts" and act as mics: local
ones are microphones on the server machine, remote ones (the Android / iOS apps, not in this repository) run on-device
STT and send text. The other ways in are chats — the iPhone app, Telegram, the terminal console (`tui.py`), iMessage —
and HTTP.

The repository is public: every commit, branch, tag, issue and PR body is public the moment it reaches GitHub.

## Git Workflow

- **Only commit when explicitly asked** — never commit automatically after completing work.
- **Always use the `/commit` command** when committing changes. Never commit manually.
- **A push to master succeeds.** The remote prints "Changes must be made through a pull request" on every
  push — it is a notice, not a rejection; check `git log origin/master` before concluding a push failed.
- **Never `git reset --hard`, `git checkout -- <file>` or `git stash` a tree with changes you did not make.**
  Other sessions work in this same checkout; their uncommitted edits are on disk and nowhere else.

## Releases

Development happens on `master`; installs track the `release` branch and move only to a tip whose signed tag verifies
(`common/SignedRelease.py`). `scripts/release.sh` is the whole release. Installs update through `common/Updater.py`
(`restart_server`, and nightly at 03:00), which syncs the venv to the pulled pins, so a release may bump a pin freely.

Never hard-code `master` in a git command: `CodeQualityMaintainer.target_branch()` is the branch to pull,
`_current_branch()` the one to come back to after a Claude Code run.

## Code Style

- Keep code concise and readable
- Keep it simple
- NO trivial comments - only add comments when they add real value
- Python: Class files use uppercase naming (e.g., `VoiceSynthesizer.py` contains `class VoiceSynthesizer`)
- A new module's docstring opens with one plain sentence: the Keep Atlas shows it
- Paths come from `common/Paths.py`, never from `Path(__file__).parents[N]`
- Whatever writes config.yaml or a copy of it goes through `common/PrivateFile.py` (it holds the secrets)

## Logging
Always add `info()` / `trace()` calls for important operations, decision points, and "nothing to do" 
outcomes (e.g., empty query results, skipped items). We are aiming for a system that's very easy to debug - good logging
helps with this!

## Prompt texts

Whatever the assistant's LLM reads — `res/prompt.md`, a toolkit, a section, a note appended to a
check, a command's result — is SHORT. The reader is an Opus-class model or better, and long
context makes it less intelligent, not more.

- **Write only what the model cannot know**: a fact of this install or this moment (who, how
  long, what state), the command to use, the outcome wanted, a limit the code enforces.
- **Leave out what it works out itself**: how to do the thing well, what to look for, tone, what
  to avoid, examples, reasons, anything the history or the rest of the prompt already says.
- **The test for every sentence**: could the model have written it? Then cut it.

The texts are rendered for several command syntaxes: mention a command as its bare backticked name, and never say how
to type a call (`FORMAT_NEUTRAL_TEXTS_PLAN.md`). What only Keep's syntax, a Mac or a Linux server needs stands between
`<!-- keep -->`, `<!-- mac -->` or `<!-- linux -->` and its closing line.

## Mac and Linux

The server runs on a Mac and, newer, on Linux (`LINUX_PLAN.md`, whose section 4 lists what Linux leaves out).

- The OS is asked only in `common/Platform.py`: branch on `Platform.is_mac()` / `Platform.current()`, and patch
  `Platform.current` in a test so each branch runs on both systems. A test of what only a Mac does takes the
  `on_a_mac` fixture.
- The Mac does not change: a Linux behaviour is a branch beside the Mac's.
- What Linux lacks is told to the user and the LLM, never a failure.
- Shell scripts branch on `os` from `scripts/role.sh` and look processes up through its `own_listeners` /
  `own_processes`, never a bare `pgrep -f` or `lsof -i`: a satellite usually shares its Mac with a server.

## Development Commands

**Working directory**: the repository root — cwd-relative names (`log/…`, `res/…`) assume it
**Python venv**: always `source .venv/bin/activate` first. To create it: `python3.12 -m venv .venv && pip install -r requirements.txt -r requirements-voice.txt`
(on Linux add `--extra-index-url https://download.pytorch.org/whl/cpu`)
**Config**: `$FLOXY_CONFIG` if set, else `config.yaml` in the root. **When adding or changing a config key, update the
example that holds it**: `config.example.yaml`, or `src/integrations/<folder>/config.example.yaml` for an integration's
own section.
**Debugging**: `log/floxy.out` is the log of the server's latest run
**Dependencies**: `requirements.txt` (must stay free of torch), `requirements-voice.txt` (the voice stack), and
`src/integrations/<folder>/requirements.txt` for what only one integration imports, included from the root file with
`-r`. A pin only a Mac can use carries `; sys_platform == "darwin"`. The unit suite also runs on clean Ubuntu and macOS
runners (`.github/workflows/`).

## Architecture

**Request flow**: an interface builds a `RequestContext` → `Assistant.stream()` → `RequestProcessor` → `DialogManager`
→ LLM; commands run through `assistant/commands/CommandProcessor`, each round's result is kept as a `command` history
row, and the events stream back to the interface.

The root holds the entry points, `scripts/` what a person or the tree calls, `tools/` standalone maintainer scripts the
server never imports. The packages under `src/` are imported without a `src.` prefix (`from common.x import …`).
Plans named below are in `docs/plans/`.

- `floxy_ai_server.py` — the launcher; the config key `role` makes the same install an iMessage satellite instead
- `src/common/` — what needs no assistant: logging, config, the database, updates, the vault
  - `install/` — the installer's steps that need a Python; new installer logic that talks to a person or an API goes
    here, not into `install.sh` (`LOCAL_AI_INSTALL_PLAN.md`). A change to what the installer does, in either
    place, is also made in `docs/manual-install.md`
  - `imessage/` — `MessagesHost`, the one way to a Mac's Messages account, in-process or on a satellite
    (`IMESSAGE_HOST_PLAN.md`)
- `src/assistant/` — the assistant proper
  - `commands/` — the core `cmd_*` commands and their dispatch, the toolkits, the call syntaxes (`formats/`)
  - `prompt/` — assembles the prompt from `res/prompt.md` and the live sections
  - `llm/` — one class per backend behind `AbstractLLM`; `local_backend` / `cloud_backend` choose (`SUBSCRIPTIONS_PLAN.md`)
  - `agents/` — the autonomous check, the nightly memory curation, `CodeQualityMaintainer` (Claude Code on this repository)
  - `integration/` — the integration framework, and the contracts several integrations implement (home, cars, cameras,
    photos, music, mail, calendar)
  - `MemoryFile.py`, `Procedures.py`, `Memos.py`, `WatchList.py` — the long-term memory, in `memory/` (`MEMOS_PLAN.md`)
  - `Dashboard.py`, `MemoryView.py`, `ActivityView.py` — what the console and the apps both show, worked out once;
    `PhotosView.py` — the app's Photos tab (`APP_PHOTOS_PLAN.md`)
  - `FileShelf.py` — every file the assistant met, under a short id (`FILE_SHELF_PLAN.md`)
  - `Destinations.py` — where `post_message` can reach; `Reactivation.py` — messages to a quiet owner (`REACTIVATION_PLAN.md`)
- `src/interfaces/` — one package per way in, each an `Interface`
  - `chat/` — the contract every chat shares (`ChatTransport`, `ChatSession`, `ChatHub`); `telegram/`, `console/` (the
    TUI), `app/` and `imessage/` are transports over it
  - `app/` — the phone app's chat and its `/app` routes (`APP_*_PLAN.md`)
  - `voice/` — `SpeechInterface` (TTS, voice id: every server), `VoiceInterface` (the Mac's own mics and speakers)
- `src/integrations/` — one folder per outside service

**Rules that hold across modules:**
- `assistant/` never imports `interfaces.*`. `common/imessage` and `common/install` import nothing of `assistant`,
  `integrations` or `interfaces`.
- Core reaches an integration through a contract or discovery, never by folder name. `tests/unit/test_integration_folders.py`
  holds the by-name imports that are left: shrink the lists, never grow them.
- Mail and calendars are reached through `MailAccess.current()` / `CalendarAccess.current()`, rooms and speakers through
  `MusicSystem.speakers()`.
- The fields of the `/app` routes and of the shared views are a contract with the released apps. What a screen is
  to show is added to the view, not to the screen.
- A secret never reaches a log line, and the LLM sees only its placeholder. Its reply comes back with the real value in
  it, so whatever stores or shows text from a reply goes through `common/vault/Redactor.py` (`redact_for_storage`,
  `mask_for_display`).
- A config key that decides where a token or messages go, or who may command the house, is typed by the owner:
  `ConfigStore.OWNER_TYPED` / `DENIED_PREFIXES`, never open to `config_set`.
- Only `VoiceInterface` may import a library that opens an audio device.
- A disabled integration is visible to the LLM nowhere but in `list_integrations`.

### Integration folders

Adding an integration is adding a folder; the core finds each piece by its file name. Everything but `*Tab.py` is the
assistant's and never imports `interfaces.*`. Only the first file is required:

- `<Name>Integration.py` — the `Integration` class; helper modules beside it
- `<Name>Commands.py` — its commands, a `CommandSet`. It uses only public members of its host. A command more than one
  integration is behind stays in `Commands.py`
- `<Name>SectionGenerator.py` — its prompt data, a `PromptSectionGenerator`. It runs only while the integration is on
- `<Name>Tab.py` — its console tab, an `IntegrationTab`
- `toolkit.md` — the LLM's command reference, when the folder alone owns the toolkit
- `config.example.yaml` — its config section and the how-to comments over it, nothing else
- `requirements.txt` — pins of packages only this folder imports

An install's own folders can live outside the checkout (`extra_integration_dirs`, `common/IntegrationDirs.py`).

**Adding an integration**: a folder with `__init__.py` and the pieces it needs, then:
- The class: constants `name` (what `enabled_integrations` lists) and `category` (one of `GROUPS` in
  `docs/integrations/build.py`), and a docstring of three paragraphs — what it is in a few words, what it does for the
  user in one to three sentences, then notes for whoever reads the code. The first two are its card in the console and
  on the website.
- If it signs in: `wipe_targets()` lists the session files it keeps in the tree, `log_out()` ends the session, and
  `login_hint` names its login command.
- The registry lines, as far as they apply: a blurb in `GROUPS` of `docs/atlas/descriptions.py`; the toolkit's place in
  `Toolkits.INDEX_ORDER`; the section's place in `PromptManager.SECTION_ORDER`; a `# >> section: path` line in the root
  `config.example.yaml`; a `-r` line in `requirements.txt`.
- Tests in `tests/unit/integrations/<folder>/`.

## Testing Strategy

Unit tests are pytest under `tests/unit`. Before reporting a module as untested, search for its name across all of `tests/`.

**Test data is fictional — the unit tests are public.** Never copy a value from `config.yaml`, `memory/`,
`floxy.db`, the vault, the logs or a real conversation into a test, a fixture or a comment; invent one that
exercises the same code path. Use the standing cast and nothing from the real household:
- people: the owner **Marcus** (the unit conftest pins `owner_name` to it), family **Charlotte**, **Frances**,
  **Ingeborg**; outsiders Alice, Bob, Carol, Dave
- phone `+46701740605` (the 070-174 06 05…99 range is reserved for fiction), mail `m@mlab.test` or
  `*@example.com`, plate `KEP 47L`, personal id `19850203-1234`, hosts `*.local` / `*.example`, IPs from
  `192.0.2.0/24` or `100.64.0.0/10`, the house in `tests/unit/data/home/` (synthetic — regenerate its
  `*rendered.md` with the real renderer, never by hand)
- a test must pass with any `config.yaml`, the example one included (`FLOXY_CONFIG=config.example.yaml`): the
  conftest's `CAST_CONFIG` pins a few keys; patch any other config value a test depends on

**Tests not to write.** A test must assert something the author had to *derive*, never something copied from the
line it checks. Do NOT write a test that:
- asserts a constant, default or attribute equals its own definition (`assert DEFAULT_X == "xxx"`, `SUPPORTS_Y is True`)
- only checks a constructor stored its argument (`assert obj.llm is mock_llm`)
- mocks the collaborator and then asserts the mock handed back what it was told to (mock config in → same literals out)
- compares a user-facing string byte for byte (log lines, notices, help text) — assert the fact it carries, not the wording
- depends on the real clock (a sleep or a short timeout before a positive assertion, an assertion on elapsed time) — run the thread's body or fire the timer yourself, fake the clock of the module under test, and bound a wait that has to be real with `FAILURE_BOUND` / `wait_until` from `tests/unit/waiting.py`, never a literal

The exception is a value that is a contract with something outside the repo (a `config.yaml` key, a wire-format field
an Outpost parses, a path another system reads): pin it, and say in the test name what it is a contract with.

**A test never touches the machine it runs on** — Messages, login items, launchd, systemd, audio, the Photos library, a
real git pull or pip install. `tests/unit/conftest.py` refuses what it knows of; whatever adds a new way of reaching the
machine adds its refusal there. No real sleep or timeout above ~50 ms.

**Always run unit tests** — they take about 15 seconds:
```bash
source .venv/bin/activate && python -m pytest tests/unit --override-ini="log_cli=false" -q --tb=short 2>&1 | grep -E "^(FAILED|ERROR) |^=+ .*(passed|failed|error)"
```

**When to run them — the "code first, tests in the background" flow.**
1. Implement the whole change without touching or running tests.
2. When the code is done, run the unit suite **once** and report to the user: what was built plus the count and shape of the failures.
3. Spawn a **forked** background agent (`subagent_type: "fork"`) to fix the failures. Keep taking new work meanwhile; relay the agent's result when it reports.
4. The agent edits files under `tests/` **only**. If a failure looks like a real bug in the new code, it reports that back instead of bending the test to match the bug.
5. While the agent runs, avoid editing the files its failures point at, and say so if asked for changes there.

Fix the failures inline instead when they are few and trivial, or when the user is about to leave: the agent dies with the session.

**The private suites** — everything in `tests/` outside `tests/unit`, and `tests/unit/private` — are not part of this
repository: they are built from a real household's data and linked in on the maintainer's machine only. They are slow
and call an LLM: run them only when a change affects LLM communication or prompts, and one run at a time per machine
(they share fixed ports). It is the command above with `tests/` in place of `tests/unit`. The prompt they run against,
`testsuite_prompt.md`, is built: after a change to `res/prompt.md` run the private tree's `testsuite_prompt/build.py`,
never edit it by hand.

## Website

keep-ai.dev is built from `docs/` and published on every push to master; `python3 docs/site.py` previews it. The Atlas
(`docs/atlas/`) and the integrations page (`docs/integrations/`) are generated from docstrings. In
`docs/atlas/descriptions.py`, add a blurb to `GROUPS` when you create a package and update `TOUR` when a module it names
moves. A new file in `MEDIA` of `docs/site.py` also goes into the `paths` of `.github/workflows/pages.yml`.
