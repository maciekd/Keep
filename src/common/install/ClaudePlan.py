"""Sets a new install up on a Claude plan: Claude Code, its login, and one call as the proof."""
import subprocess

from common import ClaudeCli
from common.install.Terminal import InstallFailed, Terminal

INSTALLER = "https://claude.ai/install.sh"      # Anthropic's own
INSTALL = f"curl -fsSL {INSTALLER} | bash"


def plan_name(plan: str) -> str:
    """ "Claude Pro" from the "pro" Claude Code names the subscription by."""
    return f"Claude {plan.replace('_', ' ').title()}"


class ClaudePlan:
    """`set_up()` returns the plan's name once a request on its login was answered; anything that
    stops it is an `InstallFailed` saying what. Claude Code is installed where it is missing, and
    its own login runs on the terminal where nobody is logged in. A login that is there is the
    user's and is kept: one without a subscription is said, never replaced."""

    def __init__(self, terminal: Terminal, env: dict):
        self.terminal = terminal
        self.env = env

    def set_up(self) -> str:
        binary = self.ensure_cli()
        name = plan_name(self.ensure_login(binary).plan)
        self.prove(binary, name)
        return name

    def ensure_cli(self) -> str:
        t = self.terminal
        binary = ClaudeCli.path()
        if binary:
            return binary
        done = t.run("Install Claude Code (Anthropic's own installer)", ["/bin/bash", "-c", f"set -o pipefail; {INSTALL}"])
        binary = ClaudeCli.path()
        if not done or not binary:
            raise InstallFailed("Claude Code's installer did not complete.",
                                f"Install it yourself ({INSTALL}) and re-run the installer.")
        return binary

    def status(self, binary: str) -> ClaudeCli.AuthStatus:
        """Who is logged in, asked without a key in the environment answering for the login."""
        with self.terminal.hushed():
            return ClaudeCli.auth_status(env=ClaudeCli.plan_env(), binary=binary)

    def ensure_login(self, binary: str) -> ClaudeCli.AuthStatus:
        t = self.terminal
        status = self.status(binary)
        if not status.problem and not status.logged_in:
            if not t.interactive:
                raise InstallFailed("Claude Code is not logged in, and there is no terminal for its login to ask on.",
                                    "Run `claude auth login`, then the installer again.")
            t.note("Claude Code is not logged in. Its own login runs now: it opens a browser, or shows an")
            t.note("address to open and asks for the code from it.")
            t.note()
            t.log("--- claude auth login")
            code = self.log_in(binary)
            t.note()
            status = self.status(binary)
            if not status.problem and not status.logged_in:
                raise InstallFailed(f"The Claude Code login did not complete (exit {code}).")
        if status.problem:
            raise InstallFailed(f"Claude Code does not say who is logged in: {status.problem}.")
        if not status.on_plan:
            raise InstallFailed("Claude Code is logged in without a Claude subscription, so there is no plan to run on.",
                                "Log in with your plan (claude auth logout, then claude auth login) and re-run the "
                                "installer, or choose an API key.")
        t.ok(f"Claude Code is logged in on a {plan_name(status.plan)} plan")
        return status

    def log_in(self, binary: str) -> int:
        """Claude Code's login for a subscription, on the terminal itself: it asks and it prints."""
        device = self.terminal.device()
        self.terminal.log(f"claude auth login reads {device}")
        with open(device) as keyboard:
            return subprocess.run([binary, "auth", "login", "--claudeai"], stdin=keyboard, env=ClaudeCli.plan_env()).returncode

    def prove(self, binary: str, name: str) -> None:
        t = self.terminal

        def ask() -> str:
            try:
                ClaudeCli.prove(binary=binary)
            except ClaudeCli.ProofFailed as e:
                return str(e)
            return ""

        with t.hushed():
            failure = t.wait("Asking Claude for a first answer on the plan", ask)
        if failure:
            raise InstallFailed(f"Claude did not answer on the plan: {failure}.",
                                "The plan's limit may be reached: claude.ai → Settings → Usage shows it.")
        t.ok(f"{name} plan verified")
