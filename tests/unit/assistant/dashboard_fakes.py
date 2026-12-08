"""A fictional system for the dashboards' tests: a machine, feeds, integrations and a prompt, as
`assistant.Dashboard` reads them."""
from types import SimpleNamespace

from assistant import Dashboard
from common import Machine
from assistant.integration.Integration import Integration, IntegrationState
from assistant.integration.IntegrationMonitor import IntegrationMonitor, MacOnlyIntegration


def status(state="live", **extra) -> dict:
    """A feed runner's status."""
    base = {"state": state, "paused": False, "items": "items", "stored": 23436, "remaining": None,
            "total": None, "progress": None, "eta_seconds": None, "last_error": None}
    base.update(extra)
    return base


class StubFeeds:
    """The feeds registry: `feeds` is name -> status, a None status a feed that is gone again."""

    def __init__(self, feeds: dict):
        self.feeds = feeds

    def names(self):
        return list(self.feeds)

    def status(self, name):
        return self.feeds.get(name)


class NamedIntegration(Integration):
    def __init__(self, name: str, state: IntegrationState):
        super().__init__()
        self._name = name
        self._state = state

    @property
    def name(self):
        return self._name

    @property
    def config_keys(self):
        return []

    def check_health(self):
        return True


class OvenIntegration(NamedIntegration):
    """Bakes."""
    name = property(lambda self: "Oven")


def needs_mac() -> Integration:
    """The stand-in of an integration that needs macOS, on a server that is not a Mac."""
    return MacOnlyIntegration(OvenIntegration)


def prompt_manager(stats, prompt="x"):
    """A prompt manager with these section stats — (key, bytes, last update) — and this prompt text."""
    return SimpleNamespace(get_section_stats=lambda: list(stats), prompt=prompt)


GB = 1024 ** 3


def reading(model="Apple M4 Max", gpu_cores=32, cpu_cores=14, memory_gb=36, cpu=12.4, gpu=42, gpu_memory=9 * GB,
            gpu_memory_share=0.25, cpu_temperature=None) -> Machine.Reading:
    """What `Machine.read` hands back: a Mac by default, with no temperature read; `model=""` and
    `gpu=None` for a machine with no GPU to read."""
    return Machine.Reading(Machine.Facts(model, gpu_cores if model else 0, cpu_cores, memory_gb), cpu, gpu,
                           gpu_memory if gpu is not None else 0, gpu_memory_share if gpu is not None else 0.0,
                           cpu_temperature)


def install(monkeypatch, feeds: dict = None, integrations=(), machine: Machine.Reading = None):
    """Make these the system's feeds and integrations — (name, state) pairs or built integrations —
    and this its machine, so no test reads the one it runs on."""
    machine = machine or reading()
    monkeypatch.setattr(Machine, "read", lambda: machine)
    monkeypatch.setattr(Dashboard.Feeds, "get_instance", classmethod(lambda cls: StubFeeds(feeds or {})))
    monitor = IntegrationMonitor()
    for entry in integrations:
        monitor.register(entry if isinstance(entry, Integration) else NamedIntegration(entry[0], IntegrationState(entry[1])))
    monkeypatch.setattr(IntegrationMonitor, "_instance", monitor)
    return monitor
