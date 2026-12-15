"""The Dashboard on a server that is not a Mac: no GPU or temperature monitor is built, their
tiles and the ones of the server's own audio are not drawn, and the rest of the board still is."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from assistant.integration.IntegrationMonitor import IntegrationMonitor
from common import Machine, Platform
from interfaces.console.framework.TUIScreen import TUIScreen
from interfaces.console.tabs import DashboardTab as module

MAC_TILES = ("GPU Usage", "GPU Memory", "CPU Temp", "Mic noise floor")
MAC_ROWS = ("Processed photos", "Volume", "Background noise")
WIDTH, HEIGHT = 200, 70


def _console():
    numbers = dict.fromkeys(
        ("current_noise_db", "db_size_gb", "fd_count", "photos_indexed", "photos_total", "process_memory_gb",
         "system_available_memory_gb", "system_used_memory_gb", "target_server_volume", "voice_cache_size_gb"), 0)
    timings = dict.fromkeys(
        ("time_to_first_sound_chunk", "time_to_first_token", "time_to_first_word", "time_to_silence_detect",
         "time_to_speaker", "time_to_user_reply"), -1)
    prompt_manager = Mock()
    prompt_manager.get_section_stats.return_value = []
    return SimpleNamespace(**numbers, **timings, system_cpu_percent=37.0, process_cpu_percent=12.0,
                           system_total_memory_gb=32.0, voice_cache_max_gb=1.0, outpost_latencies={},
                           llm_from_cache=False, voice_from_cache=False, stt_trigger="", prompt_manager=prompt_manager)


@pytest.fixture
def board(monkeypatch):
    """`build(system)` → (the tab, the monitors it built by name); `text(tab)` → the drawn screen."""
    monkeypatch.setattr(IntegrationMonitor, "_instance", IntegrationMonitor())
    built = []
    for name in ("GpuMonitor", "TempMonitor", "AnthropicCostMonitor", "MemoryLogMonitor", "CacheHitLogMonitor"):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **k: built.append(_name) or Mock())

    def build(system):
        monkeypatch.setattr(Platform, "current", lambda: system)
        del built[:]
        return module.DashboardTab(_console()), list(built)

    def text(tab):
        screen = TUIScreen(WIDTH, HEIGHT)
        tab.on_activate()
        tab.draw(screen, 0)
        tab.on_deactivate()
        return "\n".join("".join(c.char for c in line) for line in screen.next_frame)

    return SimpleNamespace(build=build, text=text)


@pytest.mark.unit
def test_on_linux_neither_monitor_is_built_and_their_tiles_are_gone_while_the_cpu_stays(board):
    tab, built = board.build(Platform.LINUX)
    assert "GpuMonitor" not in built and "TempMonitor" not in built
    drawn = board.text(tab)
    for title in MAC_TILES + MAC_ROWS:
        assert title not in drawn
    for title in ("CPU Usage", "Utilization", "Feeds", "Total CPU"):
        assert title in drawn
    assert "Loading GPU data" not in drawn and "37%" in drawn


@pytest.mark.unit
def test_on_linux_the_tiles_that_are_left_fill_the_row(board):
    """Two summary tiles share the width three had: the last one ends at the right margin."""
    tab, _ = board.build(Platform.LINUX)
    lines = board.text(tab).splitlines()
    title_row = next(line for line in lines if "Utilization" in line)
    assert title_row.index("Feeds") > WIDTH // 3, "the Feeds tile still sits in a third of its own"


@pytest.mark.unit
def test_on_a_mac_the_board_is_the_full_one(board):
    tab, built = board.build(Platform.MAC)
    assert {"GpuMonitor", "TempMonitor"} <= set(built)
    drawn = board.text(tab)
    for title in MAC_TILES + MAC_ROWS:
        assert title in drawn


@pytest.mark.unit
def test_on_a_mac_the_header_waits_for_the_gpu_monitor_and_then_names_the_chip(board):
    tab, _ = board.build(Platform.MAC)
    assert "Loading GPU data" in board.text(tab)
    tab.machine = Machine.Facts("Apple M4 Max", gpu_cores=32, cpu_cores=14, memory_gb=36)
    drawn = board.text(tab)
    assert "Loading GPU data" not in drawn
    assert all(fact in drawn for fact in ("Apple M4 Max", "32-core GPU", "14-core CPU", "36GB"))


@pytest.mark.unit
def test_on_linux_the_header_goes_by_the_system_and_names_no_gpu(board, monkeypatch):
    monkeypatch.setattr(Machine, "facts", lambda gpu=None: Machine.Facts("", 0, cpu_cores=8, memory_gb=16))
    tab, _ = board.build(Platform.LINUX)
    header = next(line for line in board.text(tab).splitlines() if "8-core CPU" in line)
    assert Platform.label() in header and "16GB" in header and "GPU" not in header


@pytest.mark.unit
@pytest.mark.parametrize("system", [Platform.MAC, Platform.LINUX])
def test_on_a_subscription_the_plans_limits_stand_where_the_api_cost_stands_on_a_key(board, monkeypatch, system):
    """The frame reads the plan box itself (`Dashboard.plan`), on either system's bottom row."""
    from assistant.PlanUsage import CLAUDE_PLAN, PlanUsage
    tab, _ = board.build(system)
    assert "Anthropic API Cost" in board.text(tab)

    usage = PlanUsage(route=lambda: CLAUDE_PLAN, fetchers={})
    usage.note_claude_usage({"subscription_type": "pro", "rate_limits": {
        "five_hour": {"utilization": 62, "resets_at": "2026-12-14T19:20:00+00:00"},
        "seven_day": {"utilization": 31, "resets_at": "2026-12-20T23:00:00+00:00"}}})
    monkeypatch.setattr(PlanUsage, "_shared", usage)
    drawn = board.text(tab)
    assert "Claude Pro" in drawn and "62%" in drawn and "Week" in drawn
    assert "Anthropic API Cost" not in drawn
