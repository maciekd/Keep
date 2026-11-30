"""The scripts WebAccess registers on every new document — the stealth patch and the JS error
monitor — and the collector's visibility helpers, run in node over hand-built stand-ins."""
import json
import shutil
import subprocess

import pytest

from assistant.tools.WebAccess import WebAccess

pytestmark = pytest.mark.unit


def run_in_node(script: str) -> dict:
    node = shutil.which('node')
    if not node:
        pytest.skip('node is not installed')
    run = subprocess.run([node, '-e', script], capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


# Chrome's permissions API as the patch meets it: `query` answers with a PermissionStatus, an
# object with a read-only `state` that a page listens on.
STEALTH_HARNESS = r"""
(async () => {
class PermissionStatus {
    constructor(state) { this._state = state; this.heard = []; }
    get state() { return this._state; }
    addEventListener(name) { this.heard.push(name); }
}
let sealed = false;
function query(descriptor) {
    if (!descriptor) return Promise.reject(new TypeError('no descriptor'));
    const status = new PermissionStatus('denied');
    return Promise.resolve(sealed ? Object.freeze(status) : status);
}
globalThis.Notification = { permission: 'default' };
Object.defineProperty(globalThis, 'navigator', { value: { permissions: { query } }, configurable: true });
/*PATCH*/
const out = { name: navigator.permissions.query.name };
const status = await navigator.permissions.query({ name: 'notifications' });
out.is_the_browsers_own = status instanceof PermissionStatus;
status.addEventListener('change', () => {});
out.heard = status.heard;
out.states = {};
for (const permission of ['default', 'granted', 'denied']) {
    Notification.permission = permission;
    out.states[permission] = status.state;
}
Notification.permission = 'granted';
out.other = (await navigator.permissions.query({ name: 'geolocation' })).state;
sealed = true;
out.sealed = (await navigator.permissions.query({ name: 'notifications' })).state;
try { await navigator.permissions.query(); out.bare = 'answered'; } catch (e) { out.bare = e.constructor.name; }
console.log(JSON.stringify(out));
})();
"""


class TestStealthPatch:
    @pytest.fixture(scope='class')
    def page(self):
        return run_in_node(STEALTH_HARNESS.replace('/*PATCH*/', WebAccess._STEALTH_JS))

    def test_the_answer_is_still_the_status_a_page_can_listen_on(self, page):
        """A plain object in its place threw at a shop's startup, and no button of it worked."""
        assert page['is_the_browsers_own'] and page['heard'] == ['change']

    def test_the_state_is_what_the_notification_permission_says(self, page):
        # headless Chrome answers `denied` here while Notification.permission says `default`: the tell
        assert page['states'] == {'default': 'prompt', 'granted': 'granted', 'denied': 'denied'}

    def test_any_other_permission_gets_the_browsers_own_answer(self, page):
        assert page['other'] == 'denied'

    def test_a_status_that_cannot_be_changed_is_handed_back_as_it_is(self, page):
        assert page['sealed'] == 'denied'

    def test_a_query_the_browser_rejects_is_still_rejected(self, page):
        assert page['bare'] == 'TypeError'

    def test_the_patched_function_keeps_its_name(self, page):
        assert page['name'] == 'query'


# A window that keeps its listeners, so the test fires the events a page would.
MONITOR_HARNESS = r"""
const listeners = {};
const window = globalThis.window = { addEventListener: (name, f) => (listeners[name] = listeners[name] || []).push(f) };
function inject() { /*MONITOR*/ }
inject();
inject();
const fire = (name, event) => listeners[name].forEach(f => f(event));
const drain = () => /*DRAIN*/;
const out = { listeners: Object.values(listeners).map(l => l.length) };

fire('error', { target: { tagName: 'IMG' }, message: '' });
out.resource = drain();
fire('error', { target: window, message: 'Uncaught TypeError: x is not a function',
                filename: 'https://shop.example/web/assets/frontend.min.js?v=17', lineno: 12 });
fire('error', { target: window, message: 'Script error.', filename: '', lineno: 0 });
out.thrown = drain();
fire('unhandledrejection', { reason: new Error('status.addEventListener is not a function') });
fire('unhandledrejection', { reason: { message: 'the cart is gone' } });
fire('unhandledrejection', { reason: 'timeout' });
out.rejected = drain();
out.drained = drain();
fire('error', { target: window, message: 'y'.repeat(5000) });
out.long = drain()[0].length;
for (let i = 0; i < 500; i++) fire('error', { target: window, message: 'error ' + i });
out.flood = drain();
out.visible = Object.keys(window);
console.log(JSON.stringify(out));
"""


class TestJsErrorMonitor:
    @pytest.fixture(scope='class')
    def page(self):
        return run_in_node(MONITOR_HARNESS.replace('/*MONITOR*/', WebAccess._JS_ERROR_MONITOR_JS)
                           .replace('/*DRAIN*/', WebAccess._JS_ERROR_DRAIN_JS))

    def test_a_second_injection_into_the_same_page_listens_no_second_time(self, page):
        assert page['listeners'] == [1, 1]

    def test_a_picture_that_failed_to_load_is_no_js_error(self, page):
        assert page['resource'] == []

    def test_an_exception_names_its_script_and_line_without_the_address(self, page):
        first, cross_origin = page['thrown']
        assert first.startswith('Uncaught TypeError: x is not a function')
        assert 'frontend.min.js:12' in first and 'shop.example' not in first and 'v=17' not in first
        assert cross_origin == 'Script error.'

    def test_a_rejection_is_told_by_its_first_line(self, page):
        error, bare_object, text = page['rejected']
        assert 'status.addEventListener is not a function' in error and '\n' not in error
        assert 'the cart is gone' in bare_object
        assert 'timeout' in text

    def test_a_snapshot_takes_what_was_thrown_since_the_last_one(self, page):
        assert page['drained'] == []

    def test_a_page_that_throws_without_end_is_kept_bounded(self, page):
        assert page['long'] < 5000
        assert 0 < len(page['flood']) < 500 and page['flood'][0] == 'error 0'

    def test_the_page_does_not_find_the_list_among_the_windows_own_keys(self, page):
        assert page['visible'] == ['addEventListener']


# The helpers stand at the top of the collector, between its first function and the shared
# iframe helper; elements here are a computed style, a box and the attributes the helpers read.
SHOWN_HARNESS = r"""
const win = { scrollX: 0, scrollY: 0, getComputedStyle: el => el.cs };
const doc = { documentElement: { scrollWidth: 1000, clientWidth: 1000, scrollHeight: 3000, clientHeight: 800 },
              labels: {}, querySelector: sel => doc.labels[sel] || null };
globalThis.CSS = { escape: s => s };
function mk(tag, o) {
    o = o || {};
    const [left, top, width, height] = o.rect || [100, 100, 120, 40];
    const attrs = o.attrs || {};
    return { tagName: tag.toUpperCase(), ownerDocument: doc, disabled: !!o.disabled, id: attrs.id || '',
             className: o.cls || '', getAttribute: name => name in attrs ? attrs[name] : null,
             cs: Object.assign({ display: 'block', visibility: 'visible', opacity: '1', pointerEvents: 'auto' }, o.cs || {}),
             getBoundingClientRect: () => ({ left, top, width, height }),
             closest: sel => sel === 'label' ? (o.label || null) : null };
}
const NONE = { pointerEvents: 'none' };
const verdict = el => ({ shown: isShown(el, win), interactive: isInteractive(el, win), disabled: isDisabled(el) });
const out = {
    plain: verdict(mk('button')),
    disabled: verdict(mk('button', { disabled: true, cs: NONE })),
    aria: verdict(mk('a', { attrs: { 'aria-disabled': 'true' }, cs: NONE })),
    classes: Object.fromEntries(['btn disabled', 'btn is-disabled', 'btn-disabled', 'btn_disabled', 'undisabled', 'btn']
        .map(cls => [cls, isDisabled(mk('a', { cls }))])),
    inert: verdict(mk('button', { cs: NONE })),
    invisible: verdict(mk('button', { disabled: true, cs: { display: 'none' } })),
};
const label = mk('label');
const parked = { rect: [-9999, 0, 1, 1] };
out.choice = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'radio' }, label }, parked)), win) === label;
out.disabled_choice = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'radio' }, label, disabled: true }, parked)), win) === label;
const waiting = mk('label', { cls: 'option disabled', cs: NONE });
out.disabled_label = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'checkbox' }, label: waiting }, parked)), win) === waiting;
doc.labels['label[for="swish"]'] = label;
out.label_for = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'radio', id: 'swish' } }, parked)), win) === label;
out.text_field = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'text' }, label }, parked)), win);
out.hidden_label = hiddenChoiceHost(mk('input', Object.assign({ attrs: { type: 'radio' }, label: mk('label', { cs: { display: 'none' } }) }, parked)), win);
console.log(JSON.stringify(out));
"""


class TestCollectorVisibility:
    """A control the page has disabled is listed (and marked), so it has to count as shown."""

    @pytest.fixture(scope='class')
    def page(self):
        collector = WebAccess._BROWSE_COLLECT_JS
        helpers = collector[collector.index('function isDisabled('):collector.index(WebAccess._IFRAME_HIDDEN_BY_JS)]
        return run_in_node(helpers + SHOWN_HARNESS)

    def test_an_ordinary_button_is_shown_and_can_be_acted_on(self, page):
        assert page['plain'] == {'shown': True, 'interactive': True, 'disabled': False}

    @pytest.mark.parametrize('how', ['disabled', 'aria'])
    def test_a_disabled_control_styled_out_of_the_pointers_reach_is_still_shown(self, page, how):
        assert page[how] == {'shown': True, 'interactive': False, 'disabled': True}

    def test_an_enabled_element_the_pointer_cannot_reach_is_not_shown(self, page):
        assert page['inert'] == {'shown': False, 'interactive': False, 'disabled': False}

    def test_a_disabled_control_the_page_does_not_draw_is_not_shown(self, page):
        assert page['invisible']['shown'] is False

    def test_the_class_says_disabled_as_a_word_of_its_own_only(self, page):
        assert page['classes'] == {'btn disabled': True, 'btn is-disabled': True, 'btn-disabled': True,
                                   'btn_disabled': True, 'undisabled': False, 'btn': False}

    def test_a_parked_choice_is_listed_through_its_label_enabled_or_not(self, page):
        assert page['choice'] and page['label_for']
        # the payment method that waits for an address: listed as disabled, not missing
        assert page['disabled_choice'] and page['disabled_label']

    def test_only_a_choice_with_a_label_the_page_draws_has_a_host(self, page):
        assert page['text_field'] is None and page['hidden_label'] is None
