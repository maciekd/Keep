"""The `wontfix` marker of pytest.ini: a bug the maintainer has decided to leave, run as a
non-strict xfail by the unit conftest so neither the bug nor its disappearance fails the suite."""
from unittest.mock import MagicMock

import pytest

from tests.unit import conftest


def _item_with(marker):
    item = MagicMock()
    item.get_closest_marker.side_effect = lambda name: marker if name == "wontfix" else None
    return item


def _xfail_added_to(item):
    marks = [call.args[0] for call in item.add_marker.call_args_list]
    assert len(marks) == 1 and marks[0].name == "xfail"
    return marks[0]


@pytest.mark.unit
def test_a_wontfix_test_runs_as_an_xfail_that_is_not_strict():
    item = _item_with(pytest.mark.wontfix(reason="harmless, the fix would complicate the normal path").mark)
    conftest.pytest_itemcollected(item)
    xfail = _xfail_added_to(item)
    assert xfail.kwargs["strict"] is False
    assert "harmless" in xfail.kwargs["reason"]   # the verdict travels with the test


@pytest.mark.unit
def test_a_bare_wontfix_still_maps_rather_than_crashing_the_collection():
    item = _item_with(pytest.mark.wontfix.mark)
    conftest.pytest_itemcollected(item)
    assert _xfail_added_to(item).kwargs["strict"] is False


@pytest.mark.unit
def test_an_ordinary_test_is_left_alone():
    item = _item_with(None)
    conftest.pytest_itemcollected(item)
    item.add_marker.assert_not_called()


def _report(skipped, wasxfail=None):
    report = MagicMock(skipped=skipped, passed=not skipped)
    if wasxfail is None:
        del report.wasxfail
    else:
        report.wasxfail = wasxfail
    return report


@pytest.mark.unit
def test_a_wontfix_that_still_shows_its_bug_is_not_counted_as_xfailed():
    category, _, word = conftest.pytest_report_teststatus(_report(True, "wontfix: one lost comment"))
    assert "fail" not in category.lower() and "fail" not in word.lower()


@pytest.mark.unit
@pytest.mark.parametrize("report", [
    _report(False, "wontfix: one lost comment"),     # the bug is gone: an XPASS for the test health audit
    _report(True, "a word ending at the limit is dropped"),   # a pin stays an xfail
    _report(True),                                   # a skip
    _report(False),
], ids=["wontfix passes", "strict xfail", "skip", "pass"])
def test_every_other_outcome_keeps_pytests_own_name(report):
    assert conftest.pytest_report_teststatus(report) is None
