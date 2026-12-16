"""Runs a tier on a ChatGPT plan's own limits, through the login `common/ChatGPTLogin` keeps.

The backend of `cloud_backend: chatgpt_plan` (docs/plans/SUBSCRIPTIONS_PLAN.md): the Responses
wire of `OpenAIResponsesLLM` at the address a ChatGPT sign-in opens. Nobody is billed for a
request — it draws on the 5-hour and weekly windows the owner's own ChatGPT use draws on —, so
every answer's `x-codex-*` headers go to `PlanUsage`, a request the plan refuses for a limit
is an `LLMUnavailable` that says which limit and when it resets, and a background request
(photo indexing) is not sent while a window is nearly full."""
import time
from typing import Optional

import httpx

from common import ChatGPTLogin
from common.logging import info, trace
from assistant.PlanUsage import CHATGPT_PLAN, PlanUsage
from .AbstractLLM import LLMUnavailable
from .OpenAIResponsesLLM import OpenAIResponsesLLM, OpenAIStatusError, Outage


class ChatGPTPlanLLM(OpenAIResponsesLLM):
    """Runs a tier on a ChatGPT plan's own limits (see the module docstring)."""

    PLAN = True
    SESSION_HEADERS = True      # without them the address reads nothing from its cache
    UNKNOWN_RESET_SECONDS = 15 * 60
    _outage = Outage()          # the plan's own: an API key's refusals are another account's
    _not_included: dict = {}    # model -> (the reason, until when): the models the plan refused as not its own
    _sent_token: Optional[str] = None   # the token of the request last sent: the one a 401 refused

    def provider(self) -> str:
        return "ChatGPT"

    def api_key_name(self) -> Optional[str]:
        return None

    def missing_api_key(self) -> Optional[str]:
        return None

    NOT_SIGNED_IN = ("Keep is not signed in to ChatGPT. Send //chatgpt_login in a chat to sign in, "
                     "or set cloud_backend to another backend.")

    def initialize(self):
        """Never fails for a missing sign-in: the autonomous check builds its LLM when the
        server starts, and a server that cannot start cannot be signed in. The request says so."""
        if not ChatGPTLogin.signed_in():
            info("ChatGPT plan: no sign-in — requests fail until chatgpt_login")
        super().initialize()

    def _url(self) -> str:
        return f"{ChatGPTLogin.CODEX_BASE}/responses"

    def _headers(self, refresh: bool = False) -> dict:
        """A sign-in that is missing or cannot be used is LLMUnavailable — a normal state of the
        route (`initialize`), so a caller indexing a backlog keeps its item for after the sign-in."""
        try:
            headers = ChatGPTLogin.headers(force_refresh=refresh, refused=self._sent_token if refresh else None)
        except ChatGPTLogin.NotSignedIn as e:
            info(f"ChatGPT plan: {e}")
            raise LLMUnavailable(self.NOT_SIGNED_IN) from e
        except ChatGPTLogin.LoginError as e:
            info(f"ChatGPT plan: the sign-in cannot be used — {e}")
            raise LLMUnavailable(f"The ChatGPT sign-in cannot be used: {e}") from e
        self._sent_token = headers.get("Authorization", "").removeprefix("Bearer ")
        return headers

    def _note_answer(self, response: httpx.Response) -> None:
        if any(name.lower().startswith("x-codex-") for name in response.headers):
            PlanUsage.shared().note_codex_headers(response.headers)

    def _not_included_reason(self) -> Optional[str]:
        """Why this model is refused whatever the windows stand at, None when it is not."""
        reason, until = self._not_included.get(self.model, (None, 0.0))
        return reason if reason and time.time() < until else None

    def _hold(self, background: bool) -> Optional[str]:
        return self._not_included_reason() or (PlanUsage.shared().background_hold() if background else None)

    def unavailable(self) -> Optional[str]:
        return self._not_included_reason() or super().unavailable()

    def _answered(self) -> None:
        self._not_included.pop(self.model, None)

    @classmethod
    def forget_refusals(cls) -> None:
        """A new sign-in: what the old one was refused says nothing about it."""
        cls._outage.clear()
        cls._not_included.clear()

    def _refused(self, e: OpenAIStatusError) -> Optional[LLMUnavailable]:
        """A 429 that is the plan's: a model the plan does not include is refused for that
        model alone and says nothing about the windows; a reached limit is refused for the
        whole route until the reset the answer names, or the full window's, and said in the
        plan's words. Any other 429 is the ordinary slow-down."""
        if e.status_code != 429 or not e.is_("usage_limit_reached", "usage_not_included"):
            return super()._refused(e)
        if e.is_("usage_not_included"):
            reason = f"The ChatGPT plan does not include {self.model}"
            self._not_included[self.model] = (reason, time.time() + self.UNKNOWN_RESET_SECONDS)
            info(f"ChatGPT plan: {reason} — its requests are refused, asked again in "
                 f"{self.UNKNOWN_RESET_SECONDS // 60} minutes")
            return LLMUnavailable(reason)
        detail = e.body.get("error") if isinstance(e.body.get("error"), dict) else {}
        usage = PlanUsage.shared()
        usage.mark_refused(CHATGPT_PLAN)
        until = self._reset(detail)
        reading = usage.reading()
        full = next((w for w in (reading.windows if reading else ()) if w.full and w.resets_at), None)
        if until is None and full is not None:
            until = full.resets_at
        if until is None:
            trace("ChatGPT plan: the refusal names no reset — asking again in a quarter of an hour")
            until = time.time() + self.UNKNOWN_RESET_SECONDS
        reason = usage.refusal() or str(e) or "The ChatGPT plan's limit is reached"
        self._outage.refuse(reason, until)
        return LLMUnavailable(reason)

    @staticmethod
    def _reset(detail: dict) -> Optional[float]:
        """When the limit lifts, from the refusal's own fields."""
        at, after = detail.get("resets_at"), detail.get("resets_in_seconds")
        if isinstance(at, (int, float)) and not isinstance(at, bool) and at > 0:
            return float(at)
        if isinstance(after, (int, float)) and not isinstance(after, bool) and after > 0:
            return time.time() + float(after)
        return None

    def probe(self) -> bool:
        """The usage address, which costs no request: the limit is lifted when no window is
        full any more."""
        usage = PlanUsage.shared()
        usage.refresh(CHATGPT_PLAN)
        reading = usage.reading()
        if reading is None or any(w.full for w in reading.windows):
            trace("ChatGPT plan probe: a window is still full, or the usage could not be read")
            return False
        self._outage.clear()
        return self._not_included_reason() is None
