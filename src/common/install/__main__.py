"""The installer's steps that need a Python, in order: for a Keep server what it thinks with — an
API key, a Claude or ChatGPT plan's login, a model set up on this Mac, or nothing yet for an owner
who writes it into config.yaml — and the config, for an iMessage satellite the config alone.

`install.sh` hands over what it knows in the environment — `KEEP_DIR`, `KEEP_INSTALL_BRANCH`,
`KEEP_INSTALL_ROLE`, `KEEP_INSTALL_LOG`, `KEEP_INSTALL_TELEMETRY_ID`, and where its step counter
stands (`KEEP_INSTALL_STEP` of `KEEP_INSTALL_STEPS`) — beside the user's own variables (`ANTHROPIC_API_KEY`, `KEEP_AI` …). It reads
back the exit status and config.yaml, after a failure the log's last two lines, and for its install
report the `report:` lines this run logged (`Terminal.report`: what local AI was offered, what was
answered, why a setup fell back, how long it took)."""
import os
import sys
import traceback

from common.install.AiChoice import ANTHROPIC, CHATGPT_PLAN, CLAUDE_PLAN, LOCAL, OPENAI, AiChoice
from common.install.AnthropicKey import AnthropicKey, OpenAIKeyTyped
from common.install.ChatGPTPlan import ChatGPTPlan
from common.install.ClaudePlan import ClaudePlan
from common.install.InstallConfig import SATELLITE_ROLE, InstallConfig
from common.install.LocalRunner import LocalModel, LocalRunner
from common.install.OpenAIKey import OpenAIKey
from common.install.Terminal import InstallFailed, Terminal

INTERRUPTED = 130
ROUNDS = 3      # how often the question is asked while the plan chosen cannot be set up


def run(terminal: Terminal, env: dict) -> None:
    config = InstallConfig(terminal, env)
    if env.get("KEEP_INSTALL_ROLE") == SATELLITE_ROLE:
        terminal.step("Configuration")
        config.write_satellite()
        return
    terminal.step("AI model")
    choice = AiChoice(terminal, env)
    setups = Setups(terminal, choice)
    try:
        backend, local = where_it_thinks(terminal, env, choice, setups)
    finally:        # whatever came of it, the install report says what was on offer and what was answered
        terminal.report("ai_offered", choice.lacks or "yes")
        terminal.report("ai_choice", choice.answer)
        setups.report()
    backend, api_key, workspace = api_key_of(terminal, env, choice, backend)
    terminal.step("Configuration")
    config.write_server(api_key, workspace, local, backend)


def where_it_thinks(terminal: Terminal, env: dict, choice: AiChoice, setups: "Setups") -> tuple[str, LocalModel | None]:
    """The backend the install runs on, with its model when that is a local one. A local setup that
    fails goes on with Claude. A plan that cannot be set up is said and the question asked again —
    whoever chose a ChatGPT plan has no Anthropic key to give — and after ROUNDS the install goes
    on with an API key."""
    plans = {CLAUDE_PLAN: ClaudePlan, CHATGPT_PLAN: ChatGPTPlan}
    chosen = choice.choose()
    for round_ in range(1, ROUNDS + 1):
        if chosen == LOCAL:
            local = setups.attempt(lambda: LocalRunner(terminal, env).set_up())
            if local:
                return LOCAL, local
            terminal.note("Local AI is not set up. The install goes on with Claude; Keep can move you to local AI later.")
            terminal.note()
            return ANTHROPIC, None
        if chosen not in plans or setups.attempt(lambda: plans[chosen](terminal, env).set_up()):
            return chosen, None
        if round_ == ROUNDS or not terminal.interactive:
            break
        terminal.note("That plan is not set up. Choose again:")
        terminal.note()
        chosen = choice.ask()
    terminal.note("No plan is set up. The install goes on with an API key.")
    terminal.note()
    choice.either_key = True
    return ANTHROPIC, None


def api_key_of(terminal: Terminal, env: dict, choice: AiChoice, backend: str) -> tuple[str, str, str]:
    """(backend, API key, workspace id) — nothing to ask for on a plan, a local model or a setup
    by hand. Where the question left the vendor open, the key typed says which backend it is."""
    if backend == OPENAI:
        return OPENAI, OpenAIKey(terminal, env).obtain(), ""
    if backend != ANTHROPIC:
        return backend, "", ""
    try:
        return (ANTHROPIC, *AnthropicKey(terminal, env, env["KEEP_DIR"], either=choice.either_key).obtain())
    except OpenAIKeyTyped as typed:
        return OPENAI, OpenAIKey(terminal, env).obtain(typed.key), ""


class Setups:
    """The setups the installer does itself — a local model, a plan's login. A broken one costs
    its option, never the install: `attempt` says why and returns None, and the install goes on
    another way. Asked for by name (`KEEP_AI`), its failure is the install's — nobody is there to
    choose again."""

    def __init__(self, terminal: Terminal, choice: AiChoice):
        self.terminal = terminal
        self.choice = choice
        self.seconds = None         # None: no setup ran
        self.fallbacks: list[str] = []

    def attempt(self, set_up):
        t = self.terminal
        started = t.clock()
        try:
            return set_up()
        except InstallFailed as failure:
            if self.choice.explicit:
                raise
            self.fallbacks.append(failure.reason)
            t.warn(failure.reason)
            for line in failure.notes:
                t.note(line)
        except Exception as e:
            if self.choice.explicit:
                raise
            t.log(traceback.format_exc())
            self.fallbacks.append(f"unexpected {type(e).__name__}")
            t.warn(f"The setup stopped on an unexpected error ({type(e).__name__}: {e}).")
        finally:
            self.seconds = (self.seconds or 0) + t.clock() - started
        return None

    def report(self) -> None:
        """One line each for the install report, however many setups were tried."""
        if self.fallbacks:
            self.terminal.report("ai_fallback", " | ".join(self.fallbacks))
        if self.seconds is not None:
            self.terminal.report("ai_setup_s", int(self.seconds))


def main(env=None) -> int:
    env = os.environ if env is None else env
    terminal = Terminal(log_path=env.get("KEEP_INSTALL_LOG", ""), step=int(env.get("KEEP_INSTALL_STEP") or 0),
                        steps=int(env.get("KEEP_INSTALL_STEPS") or 0), env=env)
    try:
        run(terminal, env)
    except InstallFailed as failure:
        terminal.failed(failure)
        return 1
    except KeyboardInterrupt:
        return INTERRUPTED
    except Exception as e:
        terminal.log(traceback.format_exc())
        terminal.failed(InstallFailed(f'Unexpected error in step "{terminal.step_name}" ({type(e).__name__}: {e}).'))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
