"""A text fetch never navigates the tab a browse session has a page on: while a session is
open it reads in a tab of its own, which the session's target bookkeeping never sees."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from assistant.tools.WebAccess import WebAccess

PAGE = "<html><body><main><p>Väggfäste för The Frame, 32 tum.</p></main></body></html>"


def run(coro):
    return asyncio.run(coro)


def page_tab(tid, html=PAGE):
    tab = Mock()
    tab.target = SimpleNamespace(target_id=tid, type_='page', url='about:blank')
    tab.get = AsyncMock()
    tab.send = AsyncMock()
    tab.get_content = AsyncMock(return_value=html)
    return tab


class FakeBrowser:
    """A browser whose createTarget opens the tab handed in and whose closeTarget drops it."""

    def __init__(self, base, own=None, close_fails=False):
        self.targets = [base]
        self.own = own
        self.close_fails = close_fails
        self.closed = []
        self.connection = SimpleNamespace(send=self._send)

    async def _send(self, command):
        method = command.gi_frame.f_code.co_name
        command.close()
        if method == 'create_target':
            if self.own is None:
                raise RuntimeError("no more targets")
            self.targets.append(self.own)
            return self.own.target.target_id
        if method == 'close_target':
            if self.close_fails:
                raise RuntimeError("target is stuck")
            self.closed.append(self.own.target.target_id)
            self.targets.remove(self.own)
            return True
        if method == 'get_targets':
            return [t.target for t in self.targets]
        raise AssertionError(method)

    async def update_targets(self):
        pass


def make_wa(browser, base, session_url="https://kommun.example/bestall"):
    wa = WebAccess.__new__(WebAccess)
    wa._BLANK_REGRAB_WAIT_S = 0.001
    wa._browser = browser
    wa._tab = base
    wa._browse_session_url = session_url
    wa._browse_pdf_text = None
    wa._dialog_notes = []
    wa._fetch_local = threading.local()
    return wa


def fetch_patches(labels=(), iframe_text=''):
    quiet = AsyncMock()
    return (
        patch.object(WebAccess, '_async_ensure_browser', new=AsyncMock(return_value=True)),
        patch.object(WebAccess, '_async_wait_for_page_ready', new=quiet),
        patch.object(WebAccess, '_async_settle_cookie_banner', new=quiet),
        patch.object(WebAccess, '_async_scroll_to_load_content', new=quiet),
        patch.object(WebAccess, '_async_tab_labels', new=AsyncMock(return_value=list(labels))),
        patch.object(WebAccess, '_async_extract_iframe_texts', new=AsyncMock(return_value=iframe_text)),
    )


def fetch(wa, url="https://forum.example/r/keep", **extras):
    p = fetch_patches(**extras)
    with p[0], p[1], p[2], p[3], p[4], p[5]:
        return run(wa._async_fetch_beside_session(url))


@pytest.mark.unit
class TestAFetchWhileASessionIsOpen:
    def test_the_sessions_tab_is_not_navigated_and_the_fetch_reads_its_own(self):
        base, own = page_tab('BASE', "<html>the order form</html>"), page_tab('OWN')
        wa = make_wa(FakeBrowser(base, own), base)
        html, extras = fetch(wa)
        assert html == PAGE
        base.get.assert_not_awaited()
        own.get.assert_awaited_once_with("https://forum.example/r/keep")
        assert wa._tab is base

    def test_its_tab_is_closed_again(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        browser = FakeBrowser(base, own)
        wa = make_wa(browser, base)
        fetch(wa)
        assert browser.closed == ['OWN']
        assert not wa._fetch_tab_ids

    def test_the_pages_extras_are_read_on_its_tab_before_it_closes(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        wa = make_wa(FakeBrowser(base, own), base)
        html, extras = fetch(wa, labels=["Fakta", "Recensioner"], iframe_text="Ur en ram")
        assert extras == (["Fakta", "Recensioner"], "Ur en ram")

    def test_the_extras_are_asked_of_the_fetchs_tab(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        wa = make_wa(FakeBrowser(base, own), base)
        p = fetch_patches(labels=["Fakta", "Recensioner"])
        with p[0], p[1], p[2], p[3], p[4] as labels, p[5] as iframes:
            run(wa._async_fetch_beside_session("https://forum.example/r/keep"))
        labels.assert_awaited_once_with(own)
        assert iframes.await_args.args[0] is own

    def test_without_a_tab_of_its_own_there_is_no_chrome_fetch(self):
        base = page_tab('BASE')
        wa = make_wa(FakeBrowser(base, own=None), base)
        assert fetch(wa) == (None, None)
        base.get.assert_not_awaited()

    def test_a_fetch_that_fails_still_closes_its_tab(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        own.get_content = AsyncMock(side_effect=RuntimeError("renderer gone"))
        browser = FakeBrowser(base, own)
        wa = make_wa(browser, base)
        with patch.object(WebAccess, '_async_browser_alive', new=AsyncMock(return_value=True)):
            html, extras = fetch(wa)
        assert html is None
        assert browser.closed == ['OWN']
        base.get.assert_not_awaited()

    def test_a_cancelled_fetch_still_closes_its_tab(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        browser = FakeBrowser(base, own)
        wa = make_wa(browser, base)

        async def cancelled_mid_load():
            started = asyncio.Event()

            async def hang(url):
                started.set()
                await asyncio.Event().wait()
            own.get = hang
            task = asyncio.ensure_future(wa._async_fetch_beside_session("https://forum.example/r/keep"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            for _ in range(5):
                await asyncio.sleep(0)

        p = fetch_patches()
        with p[0], p[1], p[2], p[3], p[4], p[5]:
            run(cancelled_mid_load())
        assert browser.closed == ['OWN']


@pytest.mark.unit
class TestAFetchWithNoSession:
    @pytest.mark.parametrize("session", [
        dict(session_url=None),
        dict(session_url="https://docs.example/taxa.pdf", pdf="the PDF's text"),
    ], ids=["no session", "a PDF session, which has no page on the tab"])
    def test_reads_on_the_shared_tab_and_leaves_the_extras_to_the_caller(self, session):
        base, own = page_tab('BASE'), page_tab('OWN')
        browser = FakeBrowser(base, own)
        wa = make_wa(browser, base, session_url=session['session_url'])
        wa._browse_pdf_text = session.get('pdf')
        html, extras = fetch(wa)
        assert html == PAGE and extras is None
        base.get.assert_awaited_once()
        assert browser.targets == [base]


@pytest.mark.unit
class TestTheSessionNeverSeesAFetchsTab:
    def test_a_tab_that_could_not_be_closed_is_no_page_target_of_the_sessions(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        wa = make_wa(FakeBrowser(base, own, close_fails=True), base)
        fetch(wa)
        live = run(wa._async_live_page_targets())
        assert set(live) == {'BASE'}

    def test_so_the_popup_sync_does_not_adopt_it(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        own.target.url = "https://forum.example/r/keep"
        wa = make_wa(FakeBrowser(base, own, close_fails=True), base)
        wa._popup_parents = []
        wa._known_page_targets = {'BASE'}
        wa._pending_popup_targets = {}
        wa._pending_target_notes = []
        fetch(wa)
        run(wa._async_sync_popup_targets())
        assert wa._tab is base
        assert wa._pending_target_notes == []

    def test_a_dialog_of_the_fetchs_page_is_answered_and_is_no_note_of_the_sessions(self):
        base, own = page_tab('BASE'), page_tab('OWN')
        wa = make_wa(FakeBrowser(base, own, close_fails=True), base)
        fetch(wa)
        event = SimpleNamespace(type_='alert', message='Prenumerera!', default_prompt=None)
        run(wa._on_javascript_dialog(event, own))
        assert wa._dialog_notes == []
        run(wa._on_javascript_dialog(event, base))
        assert len(wa._dialog_notes) == 1


@pytest.mark.unit
class TestFetchWebpageTakesTheExtrasOfItsOwnThread:
    def _wa(self, result):
        wa = WebAccess.__new__(WebAccess)
        wa._browser = None
        wa._tab = None
        wa._fetch_local = threading.local()
        wa._loop_thread = Mock()

        def submit(coro, timeout=None):
            coro.close()
            return result
        wa._loop_thread.submit = Mock(side_effect=submit)
        return wa

    def test_extras_read_beside_a_session_end_the_text_without_asking_the_shared_tab(self):
        wa = self._wa((PAGE, (["Fakta", "Recensioner"], "Ur en ram, text nog för att räknas")))
        text = wa.fetch_webpage("https://shop.example/tv")
        assert "Väggfäste" in text and "Recensioner" in text and "Ur en ram" in text
        assert wa._loop_thread.submit.call_count == 1

    def test_the_extras_of_one_fetch_are_not_the_next_ones(self):
        wa = self._wa((PAGE, (["Fakta", "Recensioner"], "")))
        wa.fetch_webpage("https://shop.example/tv")
        assert wa._take_fetch_extras() is None

    def test_a_fetch_that_failed_leaves_no_extras_of_the_one_before(self):
        wa = self._wa((PAGE, (["Fakta", "Recensioner"], "")))
        wa._fetch_via_chrome("https://shop.example/tv")
        wa._loop_thread.submit = Mock(side_effect=RuntimeError("loop is gone"))
        assert wa._fetch_via_chrome("https://shop.example/other") is None
        assert wa._take_fetch_extras() is None
