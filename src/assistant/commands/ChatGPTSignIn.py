"""The ChatGPT plan's sign-in as a chat runs it: a code out, the wait on a thread of its own, a note at the end.

`chatgpt_login` (the model's, in the `setup` toolkit) and `//chatgpt_login` (the owner's, which
needs no model — on `cloud_backend: chatgpt_plan` a lost sign-in leaves no model to ask) both
start here. The sign-in itself is `common/ChatGPTLogin`.

Whoever types the code decides whose plan Keep thinks with, and the model may run its command
on the word of a mail it read. So the model's command only signs in an install that is not
signed in; replacing a sign-in that works is the owner's `//chatgpt_login`. The code is read,
never spoken, and goes out in the reply alone — no note carries it into the log.

One sign-in is pending at a time: a second start replaces the first, whose waiter ends without
a word."""
import threading
import time
from typing import Optional

from assistant.SystemNote import system_note
from common import ChatGPTLogin
from common.logging import error, info, trace

NOTE_SOURCE = "ChatGPT"
OWNER_COMMAND = "//chatgpt_login"

_lock = threading.Lock()
_pending: Optional[ChatGPTLogin.DeviceCode] = None


def ask(from_chat: bool) -> str:
    """The model's `chatgpt_login`: a sign-in for an install that has none."""
    if not from_chat:
        info("chatgpt_login: no chat asked — a code cannot be heard, nothing started")
        return f"chatgpt_login gives a code to read: the owner sends {OWNER_COMMAND} in a chat."
    if _signed_in():
        plan = ChatGPTLogin.plan()
        info("chatgpt_login: the install is signed in — replacing the sign-in is the owner's command")
        return ("ChatGPT: signed in" + (f" on the {plan.capitalize()} plan" if plan else "")
                + f". Signing in again is the owner's: {OWNER_COMMAND} in a chat.")
    return start()


def _signed_in() -> bool:
    """Whether there is a sign-in that works: its token is good, or refreshes. A login the
    refresh finds dead is gone by then (`ChatGPTLogin` deletes it)."""
    if not ChatGPTLogin.signed_in():
        return False
    try:
        ChatGPTLogin.access_token()
    except ChatGPTLogin.NotSignedIn:
        return False
    except ChatGPTLogin.LoginError as e:
        trace(f"chatgpt_login: the sign-in could not be checked ({e}) — taken as working")
    return True


def start() -> str:
    """Ask for a device code and wait for it in the background, in the place of whatever
    sign-in was pending. The text names the code and the address."""
    global _pending
    try:
        code = ChatGPTLogin.begin()
    except ChatGPTLogin.LoginError as e:
        info(f"chatgpt_login: {e}")
        return f"chatgpt_login failed: {e}"
    with _lock:
        replaced, _pending = _pending is not None, code
    if replaced:
        info("chatgpt_login: a new code replaces the sign-in that was pending")
    minutes = max(1, int((code.expires_at - time.time()) // 60))
    threading.Thread(target=finish, args=(code, ChatGPTLogin.signed_in()), name="ChatGPTLogin", daemon=True).start()
    return (f"ChatGPT sign-in: {code.instructions}. The code is valid for about {minutes} minutes; "
            "a note follows when Keep is signed in.")


def _superseded(code: ChatGPTLogin.DeviceCode) -> bool:
    with _lock:
        return _pending is not code


def finish(code: ChatGPTLogin.DeviceCode, was_signed_in: bool = False) -> None:
    """Wait for the code to be typed and say how it ended — unless a newer sign-in took this
    one's place, or the install was signed in some other way while this one waited."""
    global _pending
    failure = None
    try:
        if not ChatGPTLogin.wait(code, stop=lambda: _superseded(code)):
            info("chatgpt_login: replaced by a newer sign-in — this wait ends without a note")
            return
    except ChatGPTLogin.LoginError as e:
        failure = str(e)
    except Exception as e:
        error(f"chatgpt_login: the wait failed ({type(e).__name__}: {e})")
        failure = "the wait failed"
    with _lock:
        mine = _pending is code
        if mine:
            _pending = None
    if failure is not None:
        if not mine or (not was_signed_in and ChatGPTLogin.signed_in()):
            info(f"chatgpt_login: this wait ended ({failure}) after another sign-in took its place — no note")
            return
        info(f"chatgpt_login: not signed in — {failure}")
        system_note(NOTE_SOURCE, f"ChatGPT sign-in did not complete: {failure}. Ask for a new code.")
        return
    plan = ChatGPTLogin.plan()
    in_use = _in_use()
    system_note(NOTE_SOURCE, "ChatGPT: signed in" + (f" on the {plan.capitalize()} plan" if plan else "") + ". "
                + ("Requests go through it from now on." if in_use else
                   "Keep thinks with it once cloud_backend is chatgpt_plan and the server has restarted."))
    if in_use:
        _take_requests_again()


def _in_use() -> bool:
    from assistant.llm import cloud_backend   # the llm package is not this module's to load at import
    return cloud_backend() == "chatgpt_plan"


def _take_requests_again() -> None:
    """A refusal remembered from the old login is not the new one's, and the limits are read anew."""
    try:
        from assistant.llm.ChatGPTPlanLLM import ChatGPTPlanLLM
        from assistant.PlanUsage import CHATGPT_PLAN, PlanUsage
        ChatGPTPlanLLM.forget_refusals()
        PlanUsage.shared().refresh(CHATGPT_PLAN)
    except Exception as e:
        error(f"chatgpt_login: the limits could not be read after the sign-in ({type(e).__name__}: {e})")
