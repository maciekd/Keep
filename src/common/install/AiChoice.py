"""What a new install thinks with — a Claude or ChatGPT plan, an API key, a model on this Mac, or
whatever its owner writes into config.yaml by hand: the gate for the local model, and the question."""
import shutil
import textwrap
from pathlib import Path

from common import ClaudeCli, Platform
from common.install import LocalRunner
from common.install.AnthropicKey import ENV_KEY
from common.install.Terminal import InstallFailed, Terminal

# What `choose()` returns. All but LOCAL and MANUAL are a `cloud_backend` of config.yaml by the same
# name; MANUAL is an install that ends without a model, for whoever edits config.yaml themselves.
ANTHROPIC, CLAUDE_PLAN, CHATGPT_PLAN, OPENAI, LOCAL = "anthropic", "claude_plan", "chatgpt_plan", "openai", "local"
MANUAL = "manual"
PLANS = (CLAUDE_PLAN, CHATGPT_PLAN)
CLOUD = "cloud"           # what KEEP_AI called ANTHROPIC before the plans; still taken
BY_NAME = {CLOUD: ANTHROPIC, **{name: name for name in (ANTHROPIC, CLAUDE_PLAN, CHATGPT_PLAN, OPENAI, LOCAL, MANUAL)}}
ENV_CHOICE = "KEEP_AI"
MIN_MACOS = 15            # the oMLX formula's own floor
MIN_MEMORY_GB = 32        # the model and a long prompt take about 21 GB
MIN_FREE_GB = 30          # the model, oMLX and its disk cache; what is here of the model already counts
ATTEMPTS = 3
# What the install report says beside the names above: option 1 apart from option 4, and nobody asked.
CREDITS, NOT_ASKED = "anthropic_credits", "not_asked"
BEST = "the fastest and most capable option"    # the words of option 1 the question shows undimmed
ASK_KEEP = "start on a cloud model and ask Keep to move you to local AI"


class AiChoice:
    """`choose()` returns ANTHROPIC, CLAUDE_PLAN, CHATGPT_PLAN, OPENAI, LOCAL or MANUAL. LOCAL is what
    the installer sets up itself, and it is offered only on a Mac that can carry it. Without a person
    to ask — no terminal, or an Anthropic key already in the environment — the answer is
    ANTHROPIC, unless `KEEP_AI` names another."""

    def __init__(self, terminal: Terminal, env: dict):
        self.terminal = terminal
        self.env = env
        self.wanted = env.get(ENV_CHOICE, "").strip().lower()
        self.lacks = ""             # for the install report: the requirement not met, as one word
        self.answer = NOT_ASKED     # and what was answered; env_… from KEEP_AI
        self.offers_local = False   # whether the question has the local option
        self.either_key = False     # the key prompt takes an OpenAI key as well as an Anthropic one

    @property
    def explicit(self) -> bool:
        """A setup the installer does itself was asked for by name: a failure of it is then the
        install's, not a reason to go on with something else unasked."""
        return BY_NAME.get(self.wanted) in (LOCAL, *PLANS)

    def choose(self) -> str:
        t = self.terminal
        if self.wanted and self.wanted not in BY_NAME:
            raise InstallFailed(f"{ENV_CHOICE}={self.env[ENV_CHOICE]} is none of {', '.join(BY_NAME)}.")
        named = BY_NAME.get(self.wanted)
        missing = self.missing()
        self.offers_local = not missing
        if named == LOCAL:
            if missing:
                raise InstallFailed(f"{ENV_CHOICE}={LOCAL}, but {missing}.",
                                    f"For your own local model, {ASK_KEEP}: it sets it up with you.")
            t.dim(f"{ENV_CHOICE}={LOCAL}: setting up {LocalRunner.MODEL_LABEL} on this Mac.")
        if named:
            self.answer = f"env_{self.wanted}"
            return named
        if missing:
            t.dim(f"Local AI is not set up by the installer here: {missing}.")
            t.dim(f"To run Keep on a local model, {ASK_KEEP}.")
        if self.env.get(ENV_KEY) or not t.interactive:
            return ANTHROPIC
        return self.ask()

    def missing(self) -> str:
        """The first requirement this machine does not meet, in words; "" when it meets them all."""
        self.lacks = ""
        if not Platform.is_mac():
            self.lacks = "mac"
            return "it sets one up on a Mac only"
        if not Platform.is_apple_silicon():
            self.lacks = "apple_silicon"
            return "this Mac has an Intel chip, and the model needs Apple Silicon"
        version, memory, free = Platform.macos_version(), Platform.memory_gb(), self.free_gb()
        have = min(self.downloaded_gb(), LocalRunner.DOWNLOAD_GB)
        if version < MIN_MACOS:
            self.lacks = "macos"
            return f"this Mac runs macOS {version or '?'}, and local AI needs macOS {MIN_MACOS}"
        if memory < MIN_MEMORY_GB:
            self.lacks = "memory"
            return f"this Mac has {memory or '?'} GB of memory, and local AI needs {MIN_MEMORY_GB} GB"
        if free < MIN_FREE_GB - have:
            self.lacks = "disk"
            return f"the disk has {free} GB free, and local AI needs {MIN_FREE_GB - have} GB"
        return ""

    def downloaded_gb(self) -> int:
        """What is here of the model already. An oMLX whose settings cannot be read counts as
        none: that is the local setup's failure to report, not one of an install on Claude."""
        try:
            return self.runner().downloaded_gb()
        except InstallFailed as e:
            self.terminal.log(f"AI choice: what is downloaded of the model is unknown ({e}), counting none")
            return 0

    def runner(self) -> "LocalRunner.LocalRunner":
        return LocalRunner.LocalRunner(self.terminal, self.env)

    @staticmethod
    def free_gb() -> int:
        return shutil.disk_usage(Path.home()).free // 2 ** 30

    def options(self) -> list[tuple[str, list[str], str, str]]:
        """The question's options in order, each (name, the lines under it, what `choose()` returns,
        what the install report is told)."""
        claude_plan = ["Your plan's own limits, through Claude Code.", "Slower and without Fable, but still an excellent option."]
        if not ClaudeCli.path():
            claude_plan.append("Installs Claude Code.")
        options = [
            ("I have a Claude Max, Ultra or Team plan",
             ["Will use an API key that the plan's free monthly credits pay for.",
              f"Runs on an Opus/Fable hybrid: {BEST}."], ANTHROPIC, CREDITS),
            ("I have a Claude Pro plan", claude_plan, CLAUDE_PLAN, CLAUDE_PLAN),
            ("I have ChatGPT Plus, Pro or Business",
             ["Your plan's own limits, through a ChatGPT sign-in. Very capable."], CHATGPT_PLAN, CHATGPT_PLAN),
            ("I have an API key", ["Anthropic or OpenAI, pay as you go."], ANTHROPIC, ANTHROPIC),
        ]
        if self.offers_local:
            local = [f"{LocalRunner.MODEL_LABEL} on this Mac: an {LocalRunner.DOWNLOAD_GB} GB download, 100% local AI."]
            if not LocalRunner.find_brew():
                local.append("Installs Homebrew, which asks for your password.")
            options.append(("I want local AI, set up for me", local, LOCAL, LOCAL))
        options.append(("Custom setup (advanced)",
                        ["Any other model or server. You'll need to edit config.yaml yourself."], MANUAL, MANUAL))
        return options

    def ask(self) -> str:
        """The question; asked again by `__main__` after a plan's setup failed."""
        t = self.terminal
        options = self.options()
        t.note("What should Keep think with?")
        t.note()
        for number, (name, lines, _, _) in enumerate(options, 1):
            self._option(str(number), name, lines)
        t.note()
        chosen = options[0]
        for attempt in range(1, ATTEMPTS + 1):
            answer = "".join(t.ask("Choice [1]:").split()) or "1"
            if answer.isascii() and answer.isdigit() and 1 <= int(answer) <= len(options):
                chosen = options[int(answer) - 1]
                break
            if attempt < ATTEMPTS:
                t.warn(f"Please answer 1 to {len(options)}.")
        else:
            t.warn(f"No 1 to {len(options)} after {ATTEMPTS} attempts: going on with Claude and an API key.")
        _, _, backend, self.answer = chosen
        # Option 1 is an Anthropic key by its name; whoever answers with a key may hold either vendor's.
        self.either_key = self.answer == ANTHROPIC
        return backend

    def _option(self, number: str, name: str, lines: list[str]) -> None:
        """The name on a line, its lines under it, dimmed and wrapped to the terminal: beside the
        name they would break mid-line on a fresh Terminal window's 80 columns. BEST is left
        undimmed, wherever the wrapping puts it."""
        t = self.terminal
        t.note(f"  {t.bold(number)}  {name}")
        width = max(30, min(t.columns(), 100) - 11)
        for line in lines:
            start = line.find(BEST)
            bright = range(start, start + len(BEST)) if start >= 0 else range(0)
            at = 0
            for piece in textwrap.wrap(line, width):
                first, last = max(bright.start - at, 0), min(bright.stop - at, len(piece))
                parts = [(piece[:first], True), (piece[first:last], False), (piece[last:], True)] if first < last else [(piece, True)]
                t.note("     " + "".join(t.styled('dim', text) if dimmed else text for text, dimmed in parts if text))
                at += len(piece) + 1
