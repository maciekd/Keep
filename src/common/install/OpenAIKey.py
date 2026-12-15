"""The OpenAI API key of a new install: taken from the key prompt or the environment, and checked
with OpenAI."""
import json

import requests

from common.install.AnthropicKey import OPENAI_KEYS_URL
from common.install.Terminal import InstallFailed, Terminal

RESPONSES_URL = "https://api.openai.com/v1/responses"
BILLING_URL = "https://platform.openai.com/settings/organization/billing"
CHECK_MODEL = "gpt-6-luna"
CHECK_TOKENS = 16         # the least the Responses API takes
OK, NO_CREDIT = "200", "no-credit"
REJECTED = ("401",)
KEY_ATTEMPTS = 3          # keys OpenAI was asked about
SLIPS = 10                # empty or malformed entries in a row: nobody is typing
ENV_KEY = "OPENAI_API_KEY"


class OpenAIKey:
    """`obtain()` returns the key: the one already typed at the key prompt (*first*), the one in
    `OPENAI_API_KEY` — read only when `KEEP_AI=openai` sent the install here, since people export
    that variable for other tools — or one typed now. OpenAI is asked about it either way; a key
    that cannot be checked right now is kept, one that is rejected is asked for again."""

    def __init__(self, terminal: Terminal, env: dict):
        self.terminal = terminal
        self.env = env
        self.said = ""          # OpenAI's own words about the last key checked

    def obtain(self, first: str = "") -> str:
        t = self.terminal
        from_env = "" if first else self.env.get(ENV_KEY, "")
        key = first or from_env
        if from_env:
            t.dim(f"Using {ENV_KEY} from the environment.")
        elif not key:
            t.note(f"Keep will run on OpenAI's models through an API key. Create one at {t.bold(OPENAI_KEYS_URL)}")
            t.note("(it starts with sk-). Typing is hidden.")
            t.note()
        attempt = slips = 0
        while True:
            if not key:
                if attempt >= KEY_ATTEMPTS:
                    raise InstallFailed(f"No valid API key after {KEY_ATTEMPTS} attempts.", self._rerun_hint())
                if slips >= SLIPS:
                    raise InstallFailed("No API key entered.", self._rerun_hint())
                key = "".join(t.ask("OpenAI API key:", secret=True).split())
            if not key.startswith("sk-") or key.startswith("sk-ant-"):
                t.warn("That is an Anthropic key; an OpenAI one starts with sk- alone." if key.startswith("sk-ant-")
                       else "That does not look like an OpenAI key (they start with sk-)." if key else "Nothing entered.")
                if from_env:
                    raise InstallFailed(f"{ENV_KEY} from the environment is not an OpenAI key.")
                key = ""
                slips += 1
                continue
            slips = 0
            attempt += 1
            code = self.verify(key)
            if code == OK:
                t.ok("Key verified with the OpenAI API")
                return key
            if code == NO_CREDIT:
                t.warn("The key works, but its account has no API credit. Keeping it: Keep cannot answer until "
                       f"there is some ({BILLING_URL}).")
                return key
            if code not in REJECTED:
                t.warn(f"Could not verify the key right now (HTTP {code or 'none'}{': ' + self.said if self.said else ''}); "
                       "keeping it, the server will tell you if it is wrong.")
                return key
            t.warn(f"OpenAI rejected that key (HTTP {code}). Check for a typo or create a new one.")
            key = ""
            if from_env:
                raise InstallFailed(f"{ENV_KEY} from the environment was rejected.")

    def verify(self, key: str) -> str:
        """What OpenAI made of the key: the HTTP status as text ("" when there was no answer), or
        NO_CREDIT when the key is good and its account has nothing to spend. OpenAI's own words
        are left in `said`."""
        code, body = self.post(key)
        kind, self.said = self._error(body)
        # A rejection's words repeat a part of the key: the status alone is logged for it.
        self.terminal.log(f"key check: HTTP {code or 'none'}" + (f" - {self.said}" if self.said and code not in REJECTED else ""))
        if code == "429" and kind == "insufficient_quota":
            return NO_CREDIT
        return code

    def post(self, key: str) -> tuple[str, str]:
        """(status, body) of a real request of a few tokens on the smallest model: only a request
        that is billed shows a key without credit."""
        request = {"model": CHECK_MODEL, "input": "hi", "max_output_tokens": CHECK_TOKENS, "store": False}
        try:
            response = requests.post(RESPONSES_URL, headers={"Authorization": f"Bearer {key}"}, json=request, timeout=30)
        except requests.RequestException as e:
            self.terminal.log(f"key check: no answer ({type(e).__name__})")
            return "", ""
        return str(response.status_code), response.text

    @staticmethod
    def _error(body: str) -> tuple[str, str]:
        """(the error's code or type, its message) of a failed answer; ("", "") for anything else."""
        try:
            error = json.loads(body)["error"]
            kind, message = error.get("code") or error.get("type") or "", error.get("message") or ""
        except (ValueError, KeyError, TypeError, AttributeError):
            return "", ""
        return (kind if isinstance(kind, str) else ""), (message if isinstance(message, str) else "")

    def _rerun_hint(self) -> str:
        return f"Re-run the installer when you have one, or pass it as {ENV_KEY}=... with KEEP_AI=openai in the environment."
