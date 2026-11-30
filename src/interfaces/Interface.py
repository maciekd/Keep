"""An Interface is one way for people to reach the assistant: HTTP, speech (the spoken side of a
request, which the phone app's voice runs on), voice (the server's own microphones and speakers),
Telegram, the TUI console, the phone app's chat, iMessage. Each is a self-contained unit the
launcher starts only when its `interfaces.<name>.enabled` flag says so — a disabled interface's
module is never even imported, so a server that does not listen through its own microphones
loads no audio library. HTTP and speech have no flag: every server runs them.

Start order (see floxy_ai_server.build): http first (it owns the Quart app the others
register routes on), then console, speech, voice, telegram, app, imessage. `stop()` runs in reverse."""
from abc import ABC, abstractmethod

from common import Platform
from common.logging import error, info, note, trace

# Whether the sockets answer the network or only this Mac: an install starts loopback-only and
# the assistant may open it (`config_set`), read at startup like the enabled flags.
LAN_ACCESS_KEY = "interfaces.lan_access"
LOOPBACK = "127.0.0.1"
ALL_INTERFACES = "0.0.0.0"


def bind_host(config, what: str) -> str:
    """The address `what` (a socket's name, for the log) binds: every interface of the machine
    when `interfaces.lan_access` is on, else the loopback — a server nobody but this Mac reaches."""
    here = "this Mac" if Platform.is_mac() else "this server"
    if bool(config.get(LAN_ACCESS_KEY, False)):
        note(f"{what} answers the whole network ({LAN_ACCESS_KEY} is on): anyone who reaches "
             f"{here}'s address can use the assistant as the owner.")
        return ALL_INTERFACES
    info(f"{what} answers {here} only ({LAN_ACCESS_KEY} is off); phones and a TUI on another "
         f"machine need the key on.")
    return LOOPBACK


SHUTDOWN_HOOKS = "keep_shutdown_hooks"


def on_shutdown(app, hook) -> None:
    """Have *hook* called the moment the server is asked to stop, before the HTTP server waits
    for its connections: what a response that never ends by itself needs to end."""
    app.extensions.setdefault(SHUTDOWN_HOOKS, []).append(hook)


def run_shutdown_hooks(app) -> None:
    hooks = app.extensions.get(SHUTDOWN_HOOKS, [])
    trace(f"Shutdown: {len(hooks)} hook(s) to tell")
    for hook in hooks:
        try:
            hook()
        except Exception as e:
            error(f"Shutdown: a hook failed with {type(e).__name__}: {e}", e)


class Interface(ABC):
    """One way for people to reach the assistant, started by the launcher only when enabled."""

    name: str = ""
    # What `interfaces.<name>.enabled` means when the config does not say. Voice is off: it
    # needs a Mac with microphones and speakers; so is iMessage, which needs an Apple ID of
    # the assistant's own.
    enabled_by_default: bool = True

    @classmethod
    def enabled(cls, config) -> bool:
        """Read `interfaces.<name>.enabled` from the ConfigManager, `enabled_by_default` when unset."""
        return bool(config.get(f'interfaces.{cls.name}.enabled', cls.enabled_by_default))

    @abstractmethod
    def start(self, assistant, app) -> None:
        """Bring the interface up against `assistant`; `app` is the Quart app (None for
        the http interface itself, which creates it)."""

    async def start_async(self) -> None:
        """Hook run on the server event loop just before serving (for interfaces that own
        asyncio tasks, e.g. the voice interface's outpost TCP server)."""

    async def stop_async(self) -> None:
        """Counterpart of start_async, awaited when serve() returns."""

    def stop(self) -> None:
        """Shut down; called from the launcher's atexit hook, in reverse start order."""
