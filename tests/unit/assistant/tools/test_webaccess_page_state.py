"""What a snapshot says of a page beyond its live controls: the disabled ones, marked and
refused by browse_act, and the errors the page's scripts threw."""
import asyncio

import pytest
from unittest.mock import AsyncMock, patch

from assistant.tools import SnapshotFormat
from assistant.tools.WebAccess import WebAccess


def bare_wa():
    wa = WebAccess.__new__(WebAccess)
    wa._tab = object()
    wa._browse_snapshot_frame_ids = []
    return wa


def js_errors(drained):
    effect = drained if isinstance(drained, BaseException) else None
    with patch.object(WebAccess, '_evaluate', new=AsyncMock(
            return_value=None if effect else drained, side_effect=effect)):
        return asyncio.run(bare_wa()._async_take_js_errors())


@pytest.mark.unit
class TestDisabledControls:

    def test_a_disabled_control_is_listed_and_marked(self):
        lines = bare_wa()._render_snapshot_lines([
            {'tag': 'button', 'label': 'Betala nu', 'disabled': True},
            {'tag': 'button', 'label': 'Tillbaka'},
        ])
        assert lines[0].startswith('[0] button "Betala nu"') and SnapshotFormat.DISABLED_MARK in lines[0]
        assert SnapshotFormat.DISABLED_MARK not in lines[1]

    def test_the_mark_survives_a_collapsed_group(self):
        many = WebAccess._SNAPSHOT_GROUP_COLLAPSE_THRESHOLD + 1
        records = [{'tag': 'button', 'label': f'Val {n}', 'region': 'nav', 'disabled': n == 2}
                   for n in range(many)]
        collapsed = bare_wa()._render_snapshot_lines(records)[-1]
        assert collapsed.count(SnapshotFormat.DISABLED_MARK) == 1
        assert f'Val 2{SnapshotFormat.DISABLED_MARK}' in collapsed

    def test_a_marked_line_is_still_an_element_line_to_the_history_compressor(self):
        line = bare_wa()._render_snapshot_lines([{'tag': 'button', 'label': 'Betala nu', 'disabled': True}])[0]
        assert SnapshotFormat.is_element_list_line(line)

    def test_acting_on_a_control_the_page_has_disabled_is_refused_without_a_click(self):
        wa = bare_wa()
        meta = {'tag': 'button', 'type': '', 'role': '', 'contenteditable': None, 'checked': None,
                'disabled': True, 'hint': ''}
        click = AsyncMock(return_value=True)
        with patch.object(WebAccess, '_evaluate', new=AsyncMock(return_value=meta)) as evaluate, \
                patch.object(WebAccess, '_async_trusted_click', new=click):
            error = asyncio.run(wa._async_execute_action(4, None))
        assert 'disabled' in error and '[4]' in error
        click.assert_not_awaited()
        assert evaluate.await_count == 1


@pytest.mark.unit
class TestJsErrors:

    def test_each_distinct_error_is_reported_once_on_the_header_line(self):
        line = js_errors(['TypeError: permission.addEventListener is not a function (a.js:7)'] * 3
                         + ['ReferenceError: odoo is not defined'])
        assert line.startswith(SnapshotFormat.JS_ERRORS_PREFIX) and line.endswith('\n')
        assert line.count('addEventListener') == 1
        assert 'odoo is not defined' in line

    def test_a_noisy_page_is_cut_to_the_first_few_with_the_rest_counted(self):
        line = js_errors([f'Error: tracker {n} failed' for n in range(WebAccess._JS_ERROR_MAX + 4)])
        assert line.count('tracker') == WebAccess._JS_ERROR_MAX
        assert '+4 more' in line

    def test_a_long_message_is_cut(self):
        line = js_errors(['E' * 1000])
        assert len(line) < WebAccess._JS_ERROR_MAX_CHARS + 50

    @pytest.mark.parametrize("drained", [[], None, 'not a list', asyncio.TimeoutError()])
    def test_nothing_thrown_or_an_unreadable_page_adds_no_line(self, drained):
        assert js_errors(drained) == ''
