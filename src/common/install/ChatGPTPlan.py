"""Sets a new install up on a ChatGPT plan: the sign-in by a code, and one call as the proof."""
from common import ChatGPTLogin
from common.install.Terminal import InstallFailed, Terminal

PROOF_MODEL = "gpt-6-luna"      # the smallest: the proof is of the login, not of a model


def plan_name(plan: str | None) -> str:
    """ "ChatGPT Plus" from the "plus" the login names the plan by; "ChatGPT" where it names none."""
    return f"ChatGPT {plan.replace('_', ' ').title()}" if plan else "ChatGPT"


class ChatGPTPlan:
    """`set_up()` returns the plan's name once a request on its login was answered; anything that
    stops it is an `InstallFailed` saying what. The sign-in needs nothing typed here — the user
    types a code at OpenAI's page, on any device — so it runs without a terminal too. A sign-in
    that is already kept is used, and replaced only when OpenAI no longer takes it."""

    def __init__(self, terminal: Terminal, env: dict):
        self.terminal = terminal
        self.env = env

    def set_up(self) -> str:
        t = self.terminal
        with t.hushed():
            kept = ChatGPTLogin.signed_in()
        if kept:
            t.ok("Already signed in to ChatGPT")
            try:
                return self.prove()
            except ChatGPTLogin.NotSignedIn:
                t.warn("OpenAI no longer takes that sign-in: signing in again.")
        self.sign_in()
        try:
            return self.prove()
        except ChatGPTLogin.NotSignedIn as e:
            raise InstallFailed(f"The ChatGPT sign-in did not hold: {e}.")

    def sign_in(self) -> None:
        t = self.terminal
        try:
            with t.hushed():
                code = ChatGPTLogin.begin()
            t.note("Sign in to ChatGPT, in a browser on any device:")
            t.note(f"  open   {t.bold(code.url)}")
            t.note(f"  enter  {t.bold(code.user_code)}")
            t.note()
            t.log("ChatGPT sign-in: the code is shown, waiting for it to be entered")
            with t.hushed():
                t.wait("Waiting for you to enter the code", lambda: ChatGPTLogin.wait(code))
        except ChatGPTLogin.LoginError as e:
            raise InstallFailed(f"The ChatGPT sign-in did not complete: {e}.")
        t.ok("Signed in to ChatGPT")

    def prove(self) -> str:
        """The plan's name after one answered request. `NotSignedIn` is the caller's: the login
        is gone, and only a new sign-in helps."""
        t = self.terminal
        try:
            with t.hushed():
                t.wait("Asking ChatGPT for a first answer on the plan", lambda: ChatGPTLogin.prove(PROOF_MODEL))
                name = plan_name(ChatGPTLogin.plan())
        except ChatGPTLogin.NotSignedIn:
            raise
        except ChatGPTLogin.LoginError as e:
            raise InstallFailed(f"ChatGPT did not answer on the plan: {e}.",
                                "The plan's limit may be reached: chatgpt.com → Settings → Usage shows it.")
        t.ok(f"{name} plan verified")
        return name
