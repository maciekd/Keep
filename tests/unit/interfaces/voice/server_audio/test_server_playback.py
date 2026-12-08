import time
from types import SimpleNamespace
from unittest.mock import Mock, patch, MagicMock

import pytest

from common.RequestKilledException import RequestKilledException
from interfaces.voice.server_audio.ServerPlayback import ServerPlayback
from tests.unit.waiting import FAILURE_BOUND

MOD = "interfaces.voice.server_audio.ServerPlayback"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _new_playback() -> ServerPlayback:
    """A ServerPlayback with an injected outpost server / speech analyzer and a kill flag
    the test flips via `pb.state.killed = True` (the handler owns that flag in prod)."""
    state = SimpleNamespace(killed=False)
    pb = ServerPlayback(outpost_server=Mock(loop=None), speech_analyzer=Mock(),
                        is_killed=lambda: state.killed)
    pb.state = state
    return pb


@pytest.fixture
def playback():
    return _new_playback()


@pytest.fixture(autouse=True)
def wedge_check_timer():
    """The wedge check's timer, held: a worker mock that stays alive is handed to it, and ten
    seconds later the real one would run the stall forensics on this machine's audio."""
    with patch(f"{MOD}.threading.Timer") as timer:
        yield timer


@pytest.fixture
def mock_tui_console():
    """A Mock observer subscribed to the hub (the conftest fixture clears it afterwards)."""
    from assistant.AssistantEvents import observers
    observer = Mock()
    observers().subscribe(observer)
    return observer


@pytest.fixture(autouse=True)
def _reset_mute_class_state():
    """The mute generation counters live on the class, so a test that claims a mute would
    otherwise leak nonzero state into the next test in the same worker. Reset before and
    after each test so every test starts from 'no reply has ever muted'."""
    ServerPlayback._mute_generation = 0
    ServerPlayback._active_mute_generation = 0
    yield
    ServerPlayback._mute_generation = 0
    ServerPlayback._active_mute_generation = 0


def _live_outposts(pb: ServerPlayback):
    pb.outpost_server.loop = MagicMock()
    pb.outpost_server.loop.is_closed.return_value = False


# ---------------------------------------------------------------------------
# TestStop
# ---------------------------------------------------------------------------

class TestStop:
    def test_stop_skips_close_when_worker_wedged(self, playback):
        """kill() path: closing a stream the wedged worker still owns would block on the
        same CoreAudio hang — it must be skipped, leaving cleanup to the daemon worker."""
        wedged = Mock()
        wedged.is_alive.return_value = True  # still alive even after the join timeout
        playback.audio_thread = wedged

        with patch.object(playback, "_close_audio_stream") as mock_close, \
             patch.object(playback, "_watch_abandoned") as watch, \
             patch(f"{MOD}.error"):
            playback.stop()

        wedged.join.assert_called_once_with(timeout=1.0)
        mock_close.assert_not_called()
        assert playback.audio_thread is None
        watch.assert_called_once_with(wedged)

    def test_a_worker_that_exits_in_time_is_not_watched(self, playback):
        exiting = Mock()
        exiting.is_alive.side_effect = [True, False]
        playback.audio_thread = exiting
        with patch.object(playback, "_watch_abandoned") as watch:
            playback.stop()
        watch.assert_not_called()

    def test_a_second_stop_leaves_the_stream_to_the_worker_it_abandoned(self, playback):
        """kill() and then the handler's teardown: the second call found no thread and closed
        the stream the wedged worker was still in."""
        wedged = Mock()
        wedged.is_alive.return_value = True
        playback.audio_thread = wedged
        stream = playback.audio_stream = Mock()

        with patch.object(playback, "_watch_abandoned") as watch, patch(f"{MOD}.error"):
            playback.stop()
            playback.stop()

        stream.stop.assert_not_called()
        stream.close.assert_not_called()
        watch.assert_called_once_with(wedged)

    def test_a_stop_after_the_abandoned_worker_has_exited_closes_what_is_left(self, playback):
        gone = Mock()
        gone.is_alive.return_value = True
        playback.audio_thread = gone
        stream = playback.audio_stream = Mock()
        with patch.object(playback, "_watch_abandoned"), patch(f"{MOD}.error"):
            playback.stop()
        gone.is_alive.return_value = False

        playback.stop()

        stream.close.assert_called_once()
        assert playback.audio_stream is None


class TestAbandonedWorker:
    """2026-11-26: a worker stuck in stream.stop() was abandoned with an error line at 18:31;
    the next reply over the speakers, at 21:00, stalled unheard before the recovery ran."""

    @staticmethod
    def _watch(playback, thread):
        """The timer `_watch_abandoned` starts, held instead of run."""
        with patch(f"{MOD}.threading.Timer") as timer:
            playback._watch_abandoned(thread)
        (delay, check), kwargs = timer.call_args
        timer.return_value.start.assert_called_once()
        return delay, lambda: check(*kwargs["args"])

    def test_a_worker_still_alive_at_the_check_gets_the_stall_forensics(self, playback):
        stuck = Mock()
        stuck.is_alive.return_value = True
        _, fire = self._watch(playback, stuck)
        with patch.object(ServerPlayback, "_capture_playback_stall_forensics") as forensics, patch(f"{MOD}.error"):
            forensics.assert_not_called()
            fire()
        forensics.assert_called_once()

    def test_a_worker_that_has_exited_by_the_check_was_only_slow(self, playback):
        """A barge-in's worker: recovering on it restarted the server (99284f2, reverted)."""
        slow = Mock()
        slow.is_alive.return_value = False
        _, fire = self._watch(playback, slow)
        with patch.object(ServerPlayback, "_capture_playback_stall_forensics") as forensics:
            fire()
        forensics.assert_not_called()

    def test_a_worker_still_playing_its_backlog_is_looked_at_again_not_recovered(self, playback):
        """A stop() that was no kill queues its end marker behind the audio already queued:
        the worker plays on past the check, and the recovery would restart the server mid-speech."""
        playing = Mock()
        playing.is_alive.return_value = True
        _, fire = self._watch(playback, playing)
        playback._chunks_played += 3
        with patch.object(ServerPlayback, "_capture_playback_stall_forensics") as forensics:
            _, fire_again = self._watch_from(playback, fire)
            forensics.assert_not_called()
            with patch(f"{MOD}.error"):
                fire_again()
        forensics.assert_called_once()

    @staticmethod
    def _watch_from(playback, fire):
        """The timer a fired check starts in its turn, held instead of run."""
        with patch(f"{MOD}.threading.Timer") as timer:
            fire()
        (delay, check), kwargs = timer.call_args
        return delay, lambda: check(*kwargs["args"])

    def test_the_check_waits_out_the_audio_the_worker_is_still_writing(self, playback):
        """A blocking write lasts as long as its chunk sounds: until then the worker is busy."""
        playback.audio_stream = Mock()
        idle, _ = self._watch(playback, Mock())
        with patch(f"{MOD}.time.time", return_value=1000.0):
            playback._write(b"\x00\x00" * playback.sample_rate * 20)
            writing, _ = self._watch(playback, Mock())
        assert idle == ServerPlayback.PLAYBACK_STALL_TIMEOUT
        assert writing == idle + 20


# ---------------------------------------------------------------------------
# TestCloseAudioStream
# ---------------------------------------------------------------------------

class TestCloseAudioStream:
    def test_active_stream_stop_and_close(self, playback):
        mock_stream = Mock()
        mock_stream.active = True
        playback.audio_stream = mock_stream

        playback._close_audio_stream()

        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()
        assert playback.audio_stream is None

    def test_idempotent(self, playback):
        mock_stream = Mock()
        mock_stream.active = True
        playback.audio_stream = mock_stream

        playback._close_audio_stream()
        playback._close_audio_stream()  # second call should not raise

        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()


# ---------------------------------------------------------------------------
# TestAudioPlaybackWorker
# ---------------------------------------------------------------------------

class TestAudioPlaybackWorker:
    """audio_stream.start() moved BEFORE the first-chunk wait, keeping CoreAudio's
    ~44ms start cost off the time-to-first-sound path. The stream is therefore
    live even when no audio ever arrives — the sentinel path must still stop and
    close it, or every request killed before TTS leaks a running stream."""

    @pytest.fixture
    def mock_sd(self):
        with patch(f"{MOD}.sd") as m:
            m.query_devices.return_value = {"name": "Test Device",
                                            "default_low_output_latency": 0.01}
            m.OutputStream.return_value = Mock(active=True)
            yield m

    def _run(self, playback):
        playback.sample_rate = 16000
        playback.channels = 1
        playback.audio_playback_worker()

    def test_stream_started_before_waiting_for_first_chunk(
            self, playback, mock_sd, mock_tui_console):
        stream = mock_sd.OutputStream.return_value
        real_queue = playback.audio_queue
        real_queue.put(None)
        started_at_wait = []

        def recording_get(timeout=None):
            started_at_wait.append(stream.start.called)
            return real_queue.get(timeout=timeout)

        playback.audio_queue = Mock(get=recording_get)

        self._run(playback)

        assert started_at_wait[0] is True, "stream must start before the first-chunk wait"

    def test_sentinel_before_any_chunk_closes_the_started_stream(
            self, playback, mock_sd, mock_tui_console):
        stream = mock_sd.OutputStream.return_value
        playback.audio_queue.put(None)     # request killed before any TTS chunk

        self._run(playback)

        stream.start.assert_called_once()
        stream.write.assert_not_called()
        stream.stop.assert_called_once()
        stream.close.assert_called_once()
        assert playback.audio_stream is None

    def test_a_round_that_never_speaks_closes_the_stream_without_an_error(
            self, playback, mock_sd, mock_tui_console):
        """A round of commands alone starts the worker at its first token and sends no audio."""
        stream = mock_sd.OutputStream.return_value

        with patch(f"{MOD}.FIRST_CHUNK_WAIT", 0.01), patch(f"{MOD}.error") as error:
            self._run(playback)

        error.assert_not_called()
        stream.write.assert_not_called()
        stream.close.assert_called_once()
        assert playback.audio_stream is None

    def test_plays_chunks_then_closes_on_sentinel(
            self, playback, mock_sd, mock_tui_console):
        stream = mock_sd.OutputStream.return_value
        playback.audio_queue.put(b"\x00\x01" * 320)
        playback.audio_queue.put(b"\x00\x01" * 320)
        playback.audio_queue.put(None)

        self._run(playback)

        assert stream.write.call_count == 2
        assert playback._chunks_played == 2
        stream.stop.assert_called_once()
        stream.close.assert_called_once()
        assert playback.audio_stream is None

    def test_first_chunk_reports_speaker_output_started(
            self, playback, mock_sd, mock_tui_console):
        """The on_speaker_output_started measurement point stays at the first write."""
        playback.audio_queue.put(b"\x00\x01" * 320)
        playback.audio_queue.put(None)

        self._run(playback)

        mock_tui_console.on_speaker_output_started.assert_called_once_with(0.05)


# ---------------------------------------------------------------------------
# TestEnsureStarted
# ---------------------------------------------------------------------------

class TestEnsureStarted:
    def test_creates_daemon_thread(self, playback):
        with patch.object(playback, 'audio_playback_worker'):
            playback.ensure_started()
            assert playback.audio_thread is not None
            assert playback.audio_thread.daemon is True
            # Clean up
            playback.audio_queue.put(None)
            playback.audio_thread.join(timeout=FAILURE_BOUND)

    def test_thread_alive_no_new_thread(self, playback):
        mock_thread = Mock()
        mock_thread.is_alive.return_value = True
        playback.audio_thread = mock_thread
        playback.ensure_started()
        assert playback.audio_thread is mock_thread  # unchanged


# ---------------------------------------------------------------------------
# TestEnqueue
# ---------------------------------------------------------------------------

class TestEnqueue:
    def test_queues_chunk(self, playback):
        with patch(f"{MOD}.PlaySound"), \
             patch(f"{MOD}.DynamicServerVolumeController") as mock_dvc:
            mock_dvc.get_instance.return_value = Mock()
            playback.enqueue(b"audio_data")
            assert playback.audio_queue.get_nowait() == b"audio_data"

    def test_updates_play_timestamp(self, playback):
        with patch(f"{MOD}.PlaySound") as mock_ps, \
             patch(f"{MOD}.DynamicServerVolumeController") as mock_dvc:
            mock_dvc.get_instance.return_value = Mock()
            before = time.time()
            playback.enqueue(b"data")
            assert mock_ps.last_time_sound_played_on_server >= before

    def test_pauses_volume_controller(self, playback):
        with patch(f"{MOD}.PlaySound"), \
             patch(f"{MOD}.DynamicServerVolumeController") as mock_dvc:
            mock_vc = Mock()
            mock_dvc.get_instance.return_value = mock_vc
            playback.enqueue(b"data")
            mock_vc.pause.assert_called_once()

# ---------------------------------------------------------------------------
# TestFinishReply
# ---------------------------------------------------------------------------

class TestFinishReply:
    def _running(self, playback):
        mock_thread = Mock()
        mock_thread.is_alive.return_value = True
        playback.audio_thread = mock_thread
        return mock_thread

    def test_no_audio_thread_returns_immediately(self, playback):
        playback.audio_thread = None
        playback.finish_reply("Hello")
        playback.speech_analyzer.clean.assert_not_called()

    def test_waits_for_queue_and_joins(self, playback):
        mock_thread = self._running(playback)

        with patch(f"{MOD}.time.sleep"):
            playback.finish_reply("Hello")

        mock_thread.join.assert_called_once_with(timeout=2.0)

    def test_a_worker_that_never_exits_is_handed_to_the_wedge_check(self, playback):
        """2026-12-04: the worker hung closing its stream after a reply, and nothing looked
        until the next request killed the handler 32 minutes later."""
        wedged = self._running(playback)

        with patch(f"{MOD}.time.sleep"), patch(f"{MOD}.error"), \
             patch.object(playback, "_watch_abandoned") as watch:
            playback.finish_reply("Hello")
            playback.stop()

        watch.assert_called_once_with(wedged)
        playback.speech_analyzer.clean.assert_called_once()

    def test_a_worker_that_exits_after_the_reply_is_not_watched(self, playback):
        exiting = Mock()
        exiting.is_alive.side_effect = [True, False]
        playback.audio_thread = exiting

        with patch(f"{MOD}.time.sleep"), patch.object(playback, "_watch_abandoned") as watch, \
             patch.object(playback, "_wait_for_playback_to_drain", return_value=True):
            playback.finish_reply("Hello")

        watch.assert_not_called()
        assert playback.audio_thread is exiting

    def test_a_worker_stuck_in_its_last_write_keeps_its_stream_through_a_later_stop(self, playback):
        """The queue is empty once the worker has taken the last chunk, so a write that never
        returns gets here too — with the stream still the worker's. The kill of a superseding
        request must not block on it."""
        self._running(playback)
        stream = playback.audio_stream = Mock()

        with patch(f"{MOD}.time.sleep"), patch(f"{MOD}.error"), patch.object(playback, "_watch_abandoned"):
            playback.finish_reply("Hello")
            playback.stop()

        stream.stop.assert_not_called()
        stream.close.assert_not_called()
        assert playback.audio_stream is stream

    def test_calls_speech_analyzer_clean(self, playback):
        self._running(playback)

        with patch(f"{MOD}.time.sleep"):
            playback.finish_reply("Hello")

        playback.speech_analyzer.clean.assert_called_once()

    def test_question_broadcasts_listen(self, playback):
        self._running(playback)
        # Production reality (post-ea772691): finish_reply only broadcasts the unmute if
        # THIS reply muted and still owns the current mute. A spoken question implies audio
        # played, which implies the reply muted at the first sound chunk — mirror that here.
        playback._outposts_muted = True
        playback._claim_outpost_mute()
        _live_outposts(playback)

        mock_future = MagicMock()
        with patch(f"{MOD}.time.sleep"), \
             patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future):
            playback.finish_reply("How are you?")

        playback.outpost_server.broadcast_command.assert_called_with("listen")

    def test_skips_unmute_when_superseded_by_newer_request(self, playback):
        """Barge-in regression (ea772691): if a newer request claimed the mute while we were
        playing audio, the end-of-reply unmute must NOT broadcast 'listen'/'wakeword' — that
        would reopen the mics in the middle of the newer reply (mic captures Floxy's own voice).
        Generation mismatch wins; we just clear our own _outposts_muted flag and bail."""
        self._running(playback)
        playback._outposts_muted = True
        _live_outposts(playback)
        playback._claim_outpost_mute()  # reply A claims...
        newer = _new_playback()
        newer._claim_outpost_mute()  # ...newer barge-in supersedes

        with patch(f"{MOD}.time.sleep"), \
             patch(f"{MOD}.note"):
            playback.finish_reply("Sure thing.")

        playback.outpost_server.broadcast_command.assert_not_called()
        assert playback._outposts_muted is False

    def test_no_audio_reply_defers_reset_while_other_reply_speaking(self, playback):
        """Barge-in safety: a no-audio reply still wants to reset the outpost state, but if
        ANOTHER reply currently holds the mute and is speaking, broadcasting 'wakeword' would
        reopen the mics mid-reply (mic captures Floxy's own voice). When a live mute is held
        by someone else, the no-audio path must defer the reset and stay quiet."""
        self._running(playback)
        _live_outposts(playback)
        # Another request is currently muted (claimed and not yet released) — it's speaking now.
        other = _new_playback()
        other._claim_outpost_mute()

        with patch(f"{MOD}.time.sleep"), \
             patch(f"{MOD}.note") as mock_note:
            playback.finish_reply("")

        playback.outpost_server.broadcast_command.assert_not_called()
        mock_note.assert_not_called()

    def test_no_audio_reply_resets_outpost_state_when_mute_idle(self, playback):
        """A false-accept regression: a wake word opened a follow-up
        listen window, then the reply produced NO audio. The old code returned without any
        broadcast, leaving the window to the outpost's local timers — which room chatter kept
        re-arming, so a stray phrase was forwarded with no wake word. Now, when no other reply
        holds the mute, a no-audio reply must broadcast 'wakeword' to close the window itself."""
        self._running(playback)
        _live_outposts(playback)

        mock_future = MagicMock()
        with patch(f"{MOD}.time.sleep"), \
             patch(f"{MOD}.note") as mock_note, \
             patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future):
            playback.finish_reply("")  # no '?', so reset is 'wakeword'

        playback.outpost_server.broadcast_command.assert_called_once_with("wakeword")
        mock_note.assert_not_called()

    def test_no_audio_question_reply_keeps_window_open_with_listen(self, playback):
        """A no-audio reply that is itself a question should reopen the follow-up window
        ('listen'), not close it — mirroring the audio question path."""
        self._running(playback)
        _live_outposts(playback)

        mock_future = MagicMock()
        with patch(f"{MOD}.time.sleep"), \
             patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future):
            playback.finish_reply("Which room?")

        playback.outpost_server.broadcast_command.assert_called_once_with("listen")


# ---------------------------------------------------------------------------
# TestPlaybackStallFailsafe
# ---------------------------------------------------------------------------

class TestPlaybackStallFailsafe:
    """Wedge regression: sd.OutputStream() creation hung inside CoreAudio, the
    worker never consumed a chunk, and the previously unbounded drain loop wedged the whole
    request — reply never played, HTTP response never completed, outposts stayed muted
    until their own 90s failsafe. The drain wait must be bounded."""

    def test_stalled_worker_bails_without_unmute(self, playback):
        """Zero consumption progress with chunks queued → bail past the stall timeout:
        no broadcast from the normal path (mute left set for the finally failsafe), no
        join on the wedged thread, and a None queued so the worker can exit if it ever
        unwedges."""
        playback._outposts_muted = True
        wedged = Mock()
        wedged.is_alive.return_value = True
        playback.audio_thread = wedged
        playback.audio_queue.put(b"chunk")
        _live_outposts(playback)

        # A timeout already behind the first check: the drain loop polls every 0.1 s, and a
        # positive one would cost the test a whole poll before the stall is seen.
        with patch.object(ServerPlayback, "PLAYBACK_STALL_TIMEOUT", -1.0), \
             patch.object(ServerPlayback, "_capture_playback_stall_forensics"):
            playback.finish_reply("Hello")

        playback.outpost_server.broadcast_command.assert_not_called()
        assert playback._outposts_muted is True
        wedged.join.assert_not_called()
        assert playback.audio_queue.get_nowait() == b"chunk"
        assert playback.audio_queue.get_nowait() is None

    def test_dead_worker_bails(self, playback):
        """A worker that died with audio still queued must not be waited on forever."""
        dead = Mock()
        dead.is_alive.side_effect = [True, False]  # alive at the outer guard, dead in the drain
        playback.audio_thread = dead
        playback.audio_queue.put(b"chunk")

        playback.finish_reply("Hello")

        dead.join.assert_not_called()

    def test_progress_resets_stall_clock(self, playback):
        """A worker that IS consuming never trips the stall bail; the drain finishes
        normally and the end-of-reply path joins the thread."""
        alive = Mock()
        alive.is_alive.return_value = True
        playback.audio_thread = alive
        for _ in range(3):
            playback.audio_queue.put(b"c")

        def consume(_):
            playback.audio_queue.get_nowait()
            playback._chunks_played += 1

        with patch(f"{MOD}.time.sleep", side_effect=consume):
            playback.finish_reply("Hello")

        alive.join.assert_called_once_with(timeout=2.0)

    def test_killed_during_drain_raises(self, playback):
        alive = Mock()
        alive.is_alive.return_value = True
        playback.audio_thread = alive
        playback.audio_queue.put(b"c")

        def kill(_):
            playback.state.killed = True

        with patch(f"{MOD}.time.sleep", side_effect=kill):
            with pytest.raises(RequestKilledException):
                playback.finish_reply("Hello")


# ---------------------------------------------------------------------------
# TestRestoreOutpostsIfMuted
# ---------------------------------------------------------------------------

class TestRestoreOutpostsIfMuted:
    """The 'stop' broadcast that mutes outposts must always be paired with an unmute,
    even when the reply is killed/errored before the normal end-of-reply unmute —
    otherwise the muted mics can never produce the query that would unmute them."""

    def test_broadcasts_wakeword_when_left_muted(self, playback):
        playback._claim_outpost_mute()  # this reply owns the current mute
        playback._outposts_muted = True
        _live_outposts(playback)
        mock_future = MagicMock()
        with patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future):
            playback.restore_outposts_if_muted()

        playback.outpost_server.broadcast_command.assert_called_with("wakeword")
        assert playback._outposts_muted is False

    def test_noop_when_not_muted(self, playback):
        playback._outposts_muted = False
        playback.restore_outposts_if_muted()
        playback.outpost_server.broadcast_command.assert_not_called()

    def test_skips_unmute_when_superseded_by_newer_request(self, playback):
        """Barge-in regression: a killed/superseded reply's finally must NOT unmute,
        or it opens the mic while the newer request is still speaking (mic captures
        Floxy's own voice). It still clears its own flag and leaves the mute to the owner."""
        playback._claim_outpost_mute()  # reply A mutes and owns it...
        playback._outposts_muted = True
        newer = _new_playback()
        newer._claim_outpost_mute()  # ...then a newer (barge-in) request takes over the mute

        with patch(f"{MOD}.note"):
            playback.restore_outposts_if_muted()

        playback.outpost_server.broadcast_command.assert_not_called()
        assert playback._outposts_muted is False

    def test_flag_cleared_even_if_broadcast_raises(self, playback):
        playback._claim_outpost_mute()  # owns the mute, so the failsafe unmute is attempted
        playback._outposts_muted = True
        with patch.object(ServerPlayback, "_broadcast_outpost_command", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                playback.restore_outposts_if_muted()
        assert playback._outposts_muted is False


# ---------------------------------------------------------------------------
# TestEnsureOutpostsMuted
# ---------------------------------------------------------------------------

class TestEnsureOutpostsMuted:
    """The 'stop' mute must fire before the FIRST server sound of a reply — the thinking
    filler OR the first response chunk — so the mic never transcribes Floxy's own voice.
    It must be idempotent so the two callers don't double-broadcast within one reply."""

    def test_claims_and_broadcasts_stop_when_unmuted(self, playback):
        playback._outposts_muted = False
        with patch.object(ServerPlayback, "_broadcast_outpost_command") as mock_bc:
            playback.ensure_outposts_muted()
        mock_bc.assert_called_once_with("stop")
        assert playback._outposts_muted is True
        assert playback._mute_generation == ServerPlayback._mute_generation

    def test_idempotent_second_call_is_noop(self, playback):
        playback._outposts_muted = False
        with patch.object(ServerPlayback, "_broadcast_outpost_command") as mock_bc:
            playback.ensure_outposts_muted()
            playback.ensure_outposts_muted()  # a later chunk must not re-broadcast
        mock_bc.assert_called_once_with("stop")

    def test_broadcast_uses_injected_outpost_server(self, playback):
        _live_outposts(playback)
        mock_future = MagicMock()
        with patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future) as mock_rcts:
            playback.ensure_outposts_muted()
        mock_rcts.assert_called_once()
        playback.outpost_server.broadcast_command.assert_called_once_with("stop")

    def test_broadcast_without_loop_is_logged_not_raised(self, playback):
        playback.outpost_server.loop = None
        with patch(f"{MOD}.error") as mock_error:
            playback.ensure_outposts_muted()
        mock_error.assert_called_once()
        assert playback._outposts_muted is True

    def test_a_broadcast_from_the_loops_own_thread_does_not_wait_for_the_loop(self, playback):
        """A request's generator finalised on the event loop unmutes from the loop's thread:
        waiting for the broadcast there is the loop waiting for itself — the server frozen
        for the whole timeout. The call returns before the broadcast has run, and it runs."""
        import asyncio
        sent = []

        async def broadcast(command):
            sent.append(command)

        async def on_the_loop():
            playback.outpost_server.loop = asyncio.get_running_loop()
            playback.outpost_server.broadcast_command = broadcast
            playback._broadcast_outpost_command("wakeword")
            sent_at_return = list(sent)
            for _ in range(3):
                await asyncio.sleep(0)
            return sent_at_return

        assert asyncio.run(on_the_loop()) == []
        assert sent == ["wakeword"]

    def test_a_broadcast_that_fails_on_the_loops_own_thread_is_still_reported(self, playback):
        """Nobody waits for it there, so the failure has only the log to reach."""
        import asyncio

        async def broadcast(command):
            raise ConnectionResetError("the outpost hung up")

        async def on_the_loop():
            playback.outpost_server.loop = asyncio.get_running_loop()
            playback.outpost_server.broadcast_command = broadcast
            playback._broadcast_outpost_command("wakeword")
            reported_at_return = mock_error.call_count
            for _ in range(3):
                await asyncio.sleep(0)
            return reported_at_return

        with patch(f"{MOD}.error") as mock_error:
            assert asyncio.run(on_the_loop()) == 0
        (reported,), _ = mock_error.call_args
        assert mock_error.call_count == 1
        assert "wakeword" in reported and "ConnectionResetError" in reported and "the outpost hung up" in reported

    def test_a_broadcast_from_a_worker_thread_still_waits_for_it(self, playback):
        _live_outposts(playback)
        mock_future = MagicMock()
        with patch(f"{MOD}.asyncio.run_coroutine_threadsafe", return_value=mock_future):
            playback._broadcast_outpost_command("stop")
        mock_future.result.assert_called_once()
