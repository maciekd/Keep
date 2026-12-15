"""Finds the Claude Code CLI on this machine, asks it who is logged in and says what a child of it gets.

Three callers share it: the Claude Code runs on the repository (`CodeQualityMaintainer`), the
plan route (`assistant/llm/ClaudeCodeLLM`, one `claude -p` per completion on the plan's login —
docs/plans/SUBSCRIPTIONS_PLAN.md) and the installer, which is why nothing here reads the config
or imports the assistant."""
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

from common.logging import error, info, trace

FALLBACK_PATH = os.path.expanduser("~/.local/bin/claude")   # where claude.ai/install.sh puts it
# Where else an install puts it, for a server started with a short PATH.
INSTALL_PLACES = (FALLBACK_PATH, "/opt/homebrew/bin/claude", "/usr/local/bin/claude")
AUTH_STATUS_TIMEOUT = 30
USAGE_TIMEOUT = 60
PROOF_TIMEOUT = 120
PROOF_MODEL = "claude-haiku-5-5"     # the smallest call the plan's login can be shown to answer

# A print-mode child that is nothing but a completion: no tools, no settings, MCP servers,
# slash commands or session file of the machine's own, stream-json both ways.
PRINT_FLAGS = ("-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
               "--no-session-persistence")

# What a plan child keeps of the server's CLAUDE* and ANTHROPIC* variables: where the login is.
# Every other one goes — an ANTHROPIC_API_KEY would be billed per token in the login's place,
# and a server started from a Claude Code session would hand its own switches on.
KEPT_VARIABLES = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN")
# The switches of a plan child: nothing of the machine's memory or CLAUDE.md files joins the
# prompt, an `@name` in a message is text and not a file to attach, no update, no telemetry.
QUIET = {
    "DISABLE_AUTOUPDATER": "1", "DISABLE_FEEDBACK_COMMAND": "1", "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1", "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_FILE_MENTIONS": "1", "CLAUDE_CODE_DISABLE_ARTIFACT": "1",
    "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
}
# The caller's name as Anthropic's metering reads it.
ENTRYPOINT = "keep"
# Off for a completion, on for the usage probe: the probe's answer is such traffic.
NONESSENTIAL_OFF = "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"


def path() -> Optional[str]:
    """The `claude` binary, resolved now rather than at import so an install after the server
    started is found: the PATH first, then the places an install puts it."""
    found = shutil.which("claude")
    if found:
        return found
    for place in INSTALL_PLACES:
        if os.path.isfile(place) and os.access(place, os.X_OK):
            return place
    return None


def plan_env(extra: Optional[dict] = None, nonessential_traffic: bool = False) -> dict:
    """The environment of a child that runs on the plan's login (see KEPT_VARIABLES, QUIET)."""
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("CLAUDE", "ANTHROPIC")) or name in KEPT_VARIABLES}
    env.update(QUIET)
    env["CLAUDE_CODE_ENTRYPOINT"] = ENTRYPOINT
    if not nonessential_traffic:
        env[NONESSENTIAL_OFF] = "1"
    env.update(extra or {})
    return env


@dataclass(frozen=True)
class AuthStatus:
    """What `claude auth status` says about the CLI on this machine."""
    path: Optional[str]          # None when the binary is missing
    logged_in: bool = False
    plan: str = ""               # the subscription — "pro", "max", "team" —, "" for a login without one
    account: str = ""            # the login's address, or how it signed in; for the owner's own screens only
    provider: str = ""           # whose API the login reaches ("firstParty"), as the CLI names it
    problem: str = ""            # why the status could not be read at all, "" when it was

    @property
    def on_plan(self) -> bool:
        """Logged in with a subscription whose limits a plan child draws on."""
        return self.logged_in and bool(self.plan)


def auth_status(env: Optional[dict] = None, cwd: Optional[str] = None,
                timeout: float = AUTH_STATUS_TIMEOUT, binary: Optional[str] = None) -> AuthStatus:
    """A quick, free check that the CLI is installed and has a login — `claude auth status
    --json`, no model call. `env` None inherits the server's; the plan route passes `plan_env()`
    so that a key in the environment does not answer for the login. `binary` is the CLI a
    caller already found."""
    binary = binary or path()
    if binary is None:
        info("Claude Code status: CLI not found on the PATH or at " + ", ".join(INSTALL_PLACES))
        return AuthStatus(None)
    try:
        result = subprocess.run([binary, "auth", "status", "--json"], cwd=cwd, env=env, capture_output=True,
                                text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        error(f"Claude Code status: `claude auth status` timed out after {timeout}s")
        return AuthStatus(binary, problem=f"`claude auth status` timed out after {timeout}s")
    except OSError as e:
        error(f"Claude Code status: could not run {binary}: {e}")
        return AuthStatus(binary, problem=f"could not run {binary}: {e}")
    try:
        data = json.loads(result.stdout or "")
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except ValueError:
        output = (result.stderr or result.stdout or "").strip().replace("\n", " ")[:200]
        error(f"Claude Code status: `claude auth status` gave no JSON (exit {result.returncode}): {output}")
        return AuthStatus(binary, problem=f"`claude auth status` failed (exit {result.returncode}): {output}")
    if not data.get("loggedIn"):
        trace(f"Claude Code status: not logged in ({binary})")
        return AuthStatus(binary)
    return AuthStatus(binary, True, str(data.get("subscriptionType") or ""),
                      str(data.get("email") or data.get("authMethod") or ""), str(data.get("apiProvider") or ""))


def usage(timeout: float = USAGE_TIMEOUT) -> Optional[dict]:
    """The plan's limits as Claude Code reads them — its `get_usage` control request, answered
    without a model call: the dict with `subscription_type` and `rate_limits` (`five_hour`,
    `seven_day`, each a utilization in percent and a reset). None when there is no CLI, no
    login or no answer."""
    binary = path()
    if binary is None:
        trace("Claude Code usage: no CLI on this machine, nothing to ask")
        return None
    request = json.dumps({"type": "control_request", "request_id": "keep-usage",
                          "request": {"subtype": "get_usage", "skip_behaviors": True}}) + "\n"
    try:
        with tempfile.TemporaryDirectory(prefix="keep-claude-usage-") as folder:
            done = subprocess.run([binary, *PRINT_FLAGS, "--mcp-config", '{"mcpServers":{}}'], input=request,
                                  capture_output=True, text=True, cwd=folder,
                                  env=plan_env(nonessential_traffic=True), timeout=timeout)
    except subprocess.TimeoutExpired:
        error(f"Claude Code usage: no answer within {timeout}s")
        return None
    except OSError as e:
        error(f"Claude Code usage: could not run {binary}: {e}")
        return None
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            frame = json.loads(line)
        except ValueError:
            continue
        if frame.get("type") != "control_response":
            continue
        outer = frame.get("response") if isinstance(frame.get("response"), dict) else {}
        answer = outer.get("response")
        if outer.get("subtype") == "success" and isinstance(answer, dict):
            trace(f"Claude Code usage: answered ({answer.get('subscription_type') or 'no subscription named'})")
            return answer
        info(f"Claude Code usage: the request was refused ({str(outer.get('error') or outer.get('subtype'))[:200]})")
        return None
    info(f"Claude Code usage: no answer (exit {done.returncode}): {(done.stderr or '').strip()[-200:]}")
    return None


class ProofFailed(Exception):
    """The plan's login did not answer the proof request; the text is fit for the owner."""


def prove(model: str = PROOF_MODEL, timeout: float = PROOF_TIMEOUT, binary: Optional[str] = None) -> None:
    """One smallest completion on the plan's login, as proof that the route answers — what the
    installer asks before it writes `cloud_backend: claude_plan`. Raises `ProofFailed` saying
    why when it does not."""
    binary = binary or path()
    if binary is None:
        raise ProofFailed("Claude Code is not installed")
    frame = json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}) + "\n"
    command = [binary, *PRINT_FLAGS, "--model", model, "--max-turns", "1",
               "--system-prompt", "Reply with the single word OK."]
    try:
        with tempfile.TemporaryDirectory(prefix="keep-claude-proof-") as folder:
            done = subprocess.run(command, input=frame, capture_output=True, text=True, cwd=folder,
                                  env=plan_env(), timeout=timeout)
    except subprocess.TimeoutExpired:
        error(f"Claude Code proof: no answer within {timeout}s")
        raise ProofFailed(f"no answer within {timeout:.0f} s")
    except OSError as e:
        error(f"Claude Code proof: could not run {binary}: {e}")
        raise ProofFailed(f"could not run {binary}: {e}")
    failure = ""
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            frame = json.loads(line)
        except ValueError:
            continue
        message = frame.get("message") if isinstance(frame.get("message"), dict) else {}
        if frame.get("type") == "assistant" and (frame.get("error") or message.get("error")):
            said = " ".join(block.get("text", "") for block in message.get("content") or [] if isinstance(block, dict))
            failure = " ".join(said.split())[:200] or str(frame.get("error") or message.get("error"))
        if frame.get("type") != "result":
            continue
        if not frame.get("is_error") and not failure:
            info(f"Claude Code proof: {model} answered on the plan's login")
            return
        failure = failure or " ".join(str(frame.get("result") or frame.get("subtype") or "").split())[:200]
        info(f"Claude Code proof: the request failed ({failure or 'no reason given'})")
        raise ProofFailed(failure or "the request failed")
    info(f"Claude Code proof: no result (exit {done.returncode}): {(done.stderr or '').strip()[-200:]}")
    raise ProofFailed(failure or f"Claude Code ended without an answer (exit {done.returncode})")
