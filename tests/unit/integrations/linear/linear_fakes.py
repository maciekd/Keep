"""A fictional Linear workspace and a fake of its API for the Linear tests: two teams that share
a state name under different ids, a project of each team and one of both, people two of whom
share a first name, and a `run` that answers each document by its operation name and keeps
what it was sent."""
import re

MARCUS = {"id": "user-marcus", "name": "Marcus Example", "displayName": "marcus", "email": "m@mlab.test"}
ALICE = {"id": "user-alice", "name": "Alice Ek", "displayName": "alice", "email": "alice@example.com"}
ALICIA = {"id": "user-alicia", "name": "Alice Berg", "displayName": "aberg", "email": "berg@example.com"}
CAROL = {"id": "user-carol", "name": "Carol Lind", "displayName": "carol", "email": "carol@example.com"}


def state(team: str, name: str, kind: str, position: float) -> dict:
    return {"id": f"{team}-{name.lower().replace(' ', '-')}", "name": name, "type": kind, "position": position}


def team(key: str, name: str, *states: dict) -> dict:
    return {"id": f"team-{key.lower()}", "key": key, "name": name, "states": {"nodes": list(states)}}


# The states come back in no order: Linear hands them out as stored.
ENG = team("ENG", "Engineering",
           state("eng", "Done", "completed", 0), state("eng", "In Review", "started", 1), state("eng", "Backlog", "backlog", 0),
           state("eng", "In Progress", "started", 0), state("eng", "Todo", "unstarted", 0), state("eng", "Canceled", "canceled", 0))
OPS = team("OPS", "Operations",
           state("ops", "Todo", "unstarted", 0), state("ops", "Doing", "started", 0), state("ops", "Done", "completed", 0))


def project(name: str, *teams: dict) -> dict:
    return {"id": f"project-{name.lower()}", "name": name, "teams": {"nodes": [{"id": t["id"]} for t in teams]}}


WEB = project("Web", ENG)
MIGRATION = project("Migration", ENG, OPS)
RUNBOOKS = project("Runbooks", OPS)


def workspace(*teams: dict) -> dict:
    return {"viewer": {**MARCUS, "organization": {"name": "Mlab"}}, "teams": {"nodes": list(teams or (ENG, OPS))}}


def issue(identifier: str, title: str, state_name: str = "Todo", kind: str = "unstarted", priority: int = 0, **extra) -> dict:
    labels = {0: "No priority", 1: "Urgent", 2: "High", 3: "Medium", 4: "Low"}
    return {"identifier": identifier, "title": title, "priority": priority, "priorityLabel": labels[priority],
            "dueDate": None, "updatedAt": "2026-12-08T12:00:00.000Z", "state": {"name": state_name, "type": kind},
            "assignee": None, "team": {"key": identifier.split("-")[0]}, **extra}


class FakeLinear:
    """Stands in for `LinearClient.run`: `answers` maps an operation name to its data (or to a
    function of the variables, or to an exception to raise); `calls` is what was sent, in order."""

    def __init__(self, **answers):
        self.answers = {"Workspace": workspace(), "Projects": {"projects": {"nodes": [WEB, RUNBOOKS, MIGRATION]}},
                        "People": {"users": {"nodes": [MARCUS, ALICE, ALICIA, CAROL]}}, **answers}
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, document: str, variables=None) -> dict:
        name = re.search(r"\b(?:query|mutation)\s+(\w+)", document).group(1)
        self.calls.append((name, variables or {}))
        answer = self.answers[name]
        if isinstance(answer, Exception):
            raise answer
        return answer(variables or {}) if callable(answer) else answer

    def sent(self, name: str) -> list[dict]:
        return [variables for operation, variables in self.calls if operation == name]


class FakeStorage:
    """Stands in for Linear's file storage — `LinearClient.upload` and `.asset`: `assets` maps
    an address to its bytes and content type, `puts` and `fetched` are what was asked, in order.
    An address it does not hold fails as a file Linear does not have; `refuses` fails every PUT."""

    def __init__(self, assets: dict = None, refuses: bool = False):
        self.assets = dict(assets or {})
        self.refuses = refuses
        self.puts: list[tuple[str, bytes, str, dict]] = []
        self.fetched: list[str] = []

    def upload(self, url: str, data: bytes, content_type: str, headers=None) -> None:
        from integrations.linear.LinearClient import LinearError
        self.puts.append((url, data, content_type, dict(headers or {})))
        if self.refuses:
            raise LinearError("Linear's file storage refused the upload (HTTP 403)")

    def asset(self, url: str, limit: int) -> tuple[bytes, str]:
        from integrations.linear.LinearClient import LinearError, is_asset
        if not is_asset(url):
            raise AssertionError(f"asked for an address outside Linear's storage: {url}")
        self.fetched.append(url)
        if url not in self.assets:
            raise LinearError("Linear's file storage answered HTTP 404")
        return self.assets[url]
