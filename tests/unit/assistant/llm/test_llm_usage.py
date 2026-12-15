"""What several completions used together, and the log line of a call."""
from unittest.mock import Mock

import pytest

from assistant.llm.LLMUsage import LLMUsage


class TestSum:
    def test_tokens_and_costs_add_up(self):
        total = (LLMUsage(input_tokens=100, cache_write_5m=10, cache_write_1h=20, cache_read=1000,
                          output_tokens=50, cost_usd=0.25)
                 + LLMUsage(input_tokens=1, cache_write_5m=2, cache_write_1h=3, cache_read=4,
                            output_tokens=5, cost_usd=0.5))
        assert (total.input_tokens, total.cache_write_5m, total.cache_write_1h, total.cache_read,
                total.output_tokens) == (101, 12, 23, 1004, 55)
        assert total.cost_usd == pytest.approx(0.75)

    @pytest.mark.parametrize("costs", [(None, 0.5), (0.5, None)])
    def test_one_call_without_a_price_makes_the_whole_sum_unpriced(self, costs):
        """A sum that counted the unpriced call as free would understate the pass."""
        total = LLMUsage(output_tokens=1, cost_usd=costs[0]) + LLMUsage(output_tokens=2, cost_usd=costs[1])
        assert total.cost_usd is None
        assert total.output_tokens == 3
        assert "$" not in total.describe()

    def test_a_sum_is_at_batch_price_only_when_every_call_was(self):
        batched, live = LLMUsage(batch=True, cost_usd=1.0), LLMUsage(cost_usd=1.0)
        assert (batched + batched).batch
        assert not (batched + live).batch and not (live + batched).batch
        assert "batch" not in (batched + live).describe()

    def test_a_sum_is_on_the_plan_only_when_every_call_was(self):
        """A pass that mixed a plan's calls with billed ones must not read as costing nothing."""
        on_plan, billed = LLMUsage(plan=True, cost_usd=1.0), LLMUsage(cost_usd=1.0)
        assert (on_plan + on_plan).plan
        assert not (on_plan + billed).plan and not (billed + on_plan).plan

    @pytest.mark.parametrize("seed", [LLMUsage(), LLMUsage(cost_usd=0.0), LLMUsage(cost_usd=0.0, batch=True)])
    def test_the_zero_a_sum_starts_from_says_nothing_about_who_paid(self, seed):
        """A pass begins at a usage of nothing (the condenser's `LLMUsage(cost_usd=0.0, batch=…)`):
        added to a plan's calls the pass is still on the plan, added to billed ones it is billed."""
        on_plan, billed = LLMUsage(output_tokens=5, cost_usd=1.0, plan=True), LLMUsage(output_tokens=5, cost_usd=1.0)
        assert (seed + on_plan).plan and (on_plan + seed).plan
        assert (seed + on_plan + on_plan).plan
        assert not (seed + billed).plan and not (billed + seed).plan
        assert not (seed + on_plan + billed).plan

    def test_a_plans_call_that_used_tokens_but_has_no_price_is_no_zero(self):
        """An unpriced model's call counts: mixed with a billed one the sum is not on the plan."""
        unpriced_on_plan = LLMUsage(output_tokens=5, plan=True)
        assert not (unpriced_on_plan + LLMUsage(output_tokens=5, cost_usd=1.0)).plan
        assert (unpriced_on_plan + LLMUsage(output_tokens=7, plan=True)).plan

    def test_a_plans_call_names_its_list_price_as_not_billed(self):
        billed, on_plan = LLMUsage(output_tokens=5, cost_usd=1.25), LLMUsage(output_tokens=5, cost_usd=1.25, plan=True)
        assert "$1.25" in on_plan.describe() and "not billed" in on_plan.describe()
        assert "plan" not in billed.describe()

    def test_a_plans_call_without_a_price_still_says_it_was_on_the_plan(self):
        line = LLMUsage(output_tokens=5, plan=True).describe()
        assert "plan" in line and "$" not in line


class TestDescribeCall:
    def test_a_backend_that_reports_neither_says_so_instead_of_inventing_zeros(self):
        line = LLMUsage.describe_call(Mock(spec=[]))
        assert "0 " not in line and "$" not in line

    def test_a_mocked_backend_is_not_taken_for_one_that_reports_usage(self):
        """`of` is asked of whatever stands in for an LLM, a wrapper's `__getattr__` included:
        only a real usage counts."""
        assert LLMUsage.of(Mock()) is None

    def test_the_line_carries_the_stop_reason_the_cache_tokens_and_the_cost(self):
        llm = Mock(last_stop_reason="max_tokens",
                   last_usage=LLMUsage(input_tokens=12, cache_write_5m=300, cache_write_1h=4000,
                                       cache_read=50000, output_tokens=678, cost_usd=1.239))
        line = LLMUsage.describe_call(llm)
        assert "max_tokens" in line
        assert "4300 cache-written" in line and "50000 cache-read" in line and "678 output" in line
        assert "$1.24" in line
