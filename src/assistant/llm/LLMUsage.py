from dataclasses import dataclass


@dataclass
class LLMUsage:
    """What one completion used, in the provider's own token counts, and what it cost when the
    backend knows its model's price.

    Re-sent requests of one completion (an empty reply, a retry) are summed into it, so it is
    what the call was billed. `cost_usd` is None when the backend has no price for the model.
    With `plan` the call drew on a subscription's limits (a Claude or ChatGPT plan login): the
    figure is then what the same tokens cost at list price, for comparison, and nobody paid it.
    """
    input_tokens: int = 0       # read at the full input price — neither written to nor read from the cache
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0
    output_tokens: int = 0      # thinking included
    batch: bool = False
    cost_usd: float | None = None
    plan: bool = False

    def __add__(self, other: "LLMUsage") -> "LLMUsage":
        cost = None if self.cost_usd is None or other.cost_usd is None else self.cost_usd + other.cost_usd
        return LLMUsage(self.input_tokens + other.input_tokens, self.cache_write_5m + other.cache_write_5m,
                        self.cache_write_1h + other.cache_write_1h, self.cache_read + other.cache_read,
                        self.output_tokens + other.output_tokens, self.batch and other.batch, cost,
                        other.plan if self._empty() else self.plan if other._empty() else self.plan and other.plan)

    def _empty(self) -> bool:
        """No call counted yet: the zero a sum starts from, which says nothing about who paid."""
        return not (self.input_tokens or self.cache_write_5m or self.cache_write_1h or self.cache_read
                    or self.output_tokens or self.cost_usd)

    def describe(self) -> str:
        cache_written = self.cache_write_5m + self.cache_write_1h
        cost = "cost unknown (no price for the model)" if self.cost_usd is None else f"${self.cost_usd:.2f}"
        if self.plan:
            cost = "on the plan" + ("" if self.cost_usd is None else f" (${self.cost_usd:.2f} at list price, not billed)")
        return (f"{self.input_tokens} uncached + {cache_written} cache-written + {self.cache_read} cache-read "
                f"input tokens, {self.output_tokens} output tokens, {cost}"
                + (" at batch (half) price" if self.batch else ""))

    @staticmethod
    def of(llm) -> "LLMUsage | None":
        """The usage of `llm`'s most recent completion, None when the backend reports none."""
        usage = getattr(llm, 'last_usage', None)
        return usage if isinstance(usage, LLMUsage) else None

    @staticmethod
    def describe_call(llm) -> str:
        """Why `llm`'s most recent completion ended and what it used, for a log line."""
        usage = LLMUsage.of(llm)
        return (f"stop_reason={getattr(llm, 'last_stop_reason', None) or 'not reported'}, "
                + (usage.describe() if usage else "no usage reported"))
