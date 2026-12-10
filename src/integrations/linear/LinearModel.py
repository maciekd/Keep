"""What Linear's answers mean to the assistant: the workspace's teams, states and people, a name resolved to one of them, and an issue as text.

Everything here is a pure function of an answer already fetched — `LinearIntegration` holds the
documents and the calls. An issue stays the dict GraphQL handed back (the fields the documents
ask for); only the workspace, which names are resolved against, is parsed into dataclasses.

A name the user said loosely is matched without case: the whole name first, then the one entry
holding it. Anything short of one match raises `UnknownName` with the real names, so the LLM's
next call is right."""
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable, Optional, Sequence

from integrations.linear.LinearClient import LinearError

# A workflow state's type, in the order a team's workflow runs.
STATE_TYPES = ("triage", "backlog", "unstarted", "started", "completed", "canceled", "duplicate")
CLOSED_TYPES = ("completed", "canceled", "duplicate")
PRIORITIES = {"none": 0, "urgent": 1, "high": 2, "medium": 3, "normal": 3, "low": 4}
ME = "me"
ANYONE = ("", "anyone", "all", "everyone")
NOBODY = ("nobody", "unassigned", "none", "no one")
CLEAR = ("none", "clear", "no")
DESCRIPTION_LIMIT = 4000
COMMENT_LIMIT = 1000
_IDENTIFIER_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*-\d+)\b")
# In a link the id stands after /issue/ — the workspace's name in front of it may read as one too.
_LINKED_RE = re.compile(r"/issue/([A-Za-z][A-Za-z0-9]*-\d+)\b")


class UnknownName(LinearError):
    """A team, state or person the workspace does not have under that name — or has several of."""


@dataclass(frozen=True)
class State:
    id: str
    name: str
    type: str
    position: float = 0.0


@dataclass(frozen=True)
class Team:
    id: str
    key: str
    name: str
    states: tuple[State, ...] = ()


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    display_name: str = ""
    email: str = ""

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n in (self.name, self.display_name, self.email) if n)


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    team_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Workspace:
    name: str
    viewer: Person
    teams: tuple[Team, ...]
    projects: tuple[Project, ...] = ()


def fold(text: str) -> str:
    return " ".join(str(text or "").casefold().split())


def nodes(connection) -> list[dict]:
    nodes = connection.get("nodes") if isinstance(connection, dict) else None
    return [n for n in nodes or [] if isinstance(n, dict)]


def _workflow_order(state: State) -> tuple[int, float]:
    rank = STATE_TYPES.index(state.type) if state.type in STATE_TYPES else len(STATE_TYPES)
    return rank, state.position


def parse_person(node: dict) -> Person:
    return Person(node.get("id", ""), node.get("name") or node.get("displayName") or "",
                  node.get("displayName") or "", node.get("email") or "")


def parse_workspace(data: dict) -> Workspace:
    """The viewer, the teams — each team's states in workflow order — and the projects of a workspace answer."""
    viewer = data.get("viewer")
    if not isinstance(viewer, dict) or not viewer.get("id"):
        raise LinearError("Linear answered without the account the API key belongs to")
    teams = []
    for node in nodes(data.get("teams")):
        states = sorted((State(s.get("id", ""), s.get("name", ""), s.get("type", ""), float(s.get("position") or 0))
                         for s in nodes(node.get("states"))), key=_workflow_order)
        teams.append(Team(node.get("id", ""), node.get("key", ""), node.get("name", ""), tuple(states)))
    projects = [Project(node.get("id", ""), node.get("name", ""), tuple(t.get("id", "") for t in nodes(node.get("teams"))))
                for node in nodes(data.get("projects"))]
    organization = viewer.get("organization") if isinstance(viewer.get("organization"), dict) else {}
    return Workspace(organization.get("name") or "", parse_person(viewer), tuple(sorted(teams, key=lambda t: t.key)),
                     tuple(sorted(projects, key=lambda p: fold(p.name))))


def _match(asked: str, entries: Sequence, names) -> list:
    """The entries one of whose names is `asked`, any case; none such, the ones a name of which holds it."""
    key = fold(asked)
    exact = [e for e in entries if any(fold(n) == key for n in names(e))]
    return exact or [e for e in entries if any(key in fold(n) for n in names(e))]


def resolve_team(workspace: Workspace, asked: str, default: str = "") -> Team:
    """The team `asked` names by key or name; with nothing asked, the configured default or the only team."""
    listing = ", ".join(f"{t.key} ({t.name})" for t in workspace.teams) or "none"
    wanted = str(asked or "").strip() or str(default or "").strip()
    if not wanted:
        if len(workspace.teams) == 1:
            return workspace.teams[0]
        raise UnknownName(f"Name the team: {listing} — or set linear.default_team")
    found = _match(wanted, workspace.teams, lambda t: (t.key, t.name))
    if len(found) != 1:
        raise UnknownName(f"{'No' if not found else 'More than one'} Linear team matches {wanted!r}. The teams: {listing}")
    return found[0]


def resolve_project(workspace: Workspace, asked: str) -> Project:
    found = _match(asked, workspace.projects, lambda p: (p.name,))
    if len(found) != 1:
        raise UnknownName(f"{'No' if not found else 'More than one'} open Linear project matches {asked!r}. "
                          f"The projects: {', '.join(p.name for p in workspace.projects) or 'none'}")
    return found[0]


def team_keys(workspace: Workspace, project: Project) -> str:
    return ", ".join(t.key for t in workspace.teams if t.id in project.team_ids) or "none the API key sees"


def team_of_new_issue(workspace: Workspace, asked: str, default: str = "", project: Optional[Project] = None) -> Team:
    """The team a new issue goes to. A project has its own teams and an issue of it must be in
    one of them: with no team asked, the default when the project has it, else the project's
    only team."""
    if project is None:
        return resolve_team(workspace, asked, default)
    if str(asked or "").strip():
        team = resolve_team(workspace, asked)
        if team.id not in project.team_ids:
            raise UnknownName(f"The project {project.name} is not one of {team.key}'s: its teams are {team_keys(workspace, project)}")
        return team
    of_project = [t for t in workspace.teams if t.id in project.team_ids]
    try:
        usual = resolve_team(workspace, "", default)
    except UnknownName:
        usual = None
    if usual in of_project:
        return usual
    if len(of_project) == 1:
        return of_project[0]
    raise UnknownName(f"Name the team: the project {project.name} is in {team_keys(workspace, project)}")


def resolve_state(team: Team, asked: str) -> State:
    found = _match(asked, team.states, lambda s: (s.name,))
    if len(found) != 1:
        raise UnknownName(f"{'No' if not found else 'More than one'} state of {team.key} matches {asked!r}. "
                          f"Its states: {', '.join(s.name for s in team.states) or 'none'}")
    return found[0]


def resolve_person(people: Iterable[Person], asked: str) -> Person:
    people = list(people)
    # A display name is a handle and often a first name: "Alice" must not pick the Alice whose
    # handle it is over the other one, so only the full name and the address match as a whole.
    found = _match(asked, people, lambda p: (p.name, p.email)) or _match(asked, people, lambda p: p.names)
    if not found:
        raise UnknownName(f"Nobody in the Linear workspace matches {asked!r}. "
                          f"Its people: {', '.join(p.name for p in people) or 'none'}")
    if len(found) > 1:
        raise UnknownName(f"{asked!r} matches more than one person in Linear: {', '.join(p.name for p in found)}")
    return found[0]


def state_filter(workspace: Workspace, asked: str, team: Optional[Team] = None) -> dict:
    """The `IssueFilter.state` for what the user asked: a state's name, a state type, or — with
    nothing asked — everything still open."""
    wanted = fold(asked)
    if not wanted:
        return {"type": {"nin": list(CLOSED_TYPES)}}
    names = {fold(s.name): s.name for t in ([team] if team else workspace.teams) for s in t.states}
    if wanted in names:
        return {"name": {"eqIgnoreCase": names[wanted]}}
    if wanted in STATE_TYPES:
        return {"type": {"eq": wanted}}
    raise UnknownName(f"No Linear state or state type is {asked!r}. The states: {', '.join(sorted(set(names.values())))}; "
                      f"the types: {', '.join(STATE_TYPES)}")


def parse_priority(asked: str) -> int:
    wanted = fold(asked)
    if wanted in PRIORITIES:
        return PRIORITIES[wanted]
    if wanted in ("0", "1", "2", "3", "4"):
        return int(wanted)
    raise LinearError(f"Not a Linear priority: {asked!r} — urgent, high, medium, low or none")


def parse_due(asked: str) -> Optional[str]:
    """The due date as Linear takes it; None for the word that clears it."""
    wanted = str(asked or "").strip()
    if fold(wanted) in CLEAR:
        return None
    try:
        return date.fromisoformat(wanted).isoformat()
    except ValueError:
        raise LinearError(f"Not a date: {asked!r} — a due date is YYYY-MM-DD")


def identifier(text: str) -> str:
    """The issue identifier in what the LLM passed — `eng-12`, or the issue's link — as Linear writes it."""
    text = str(text or "")
    match = _LINKED_RE.search(text) or _IDENTIFIER_RE.search(text)
    if not match:
        raise LinearError(f"Not a Linear issue id: {text!r} — an id is a team key and a number, like ENG-123")
    return match.group(1).upper()


def _day(stamp: Optional[str], clock: bool = False) -> str:
    """A UTC timestamp of Linear's as the server's local day, with the time when asked."""
    try:
        local = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone()
    except ValueError:
        return str(stamp or "")
    return local.strftime("%Y-%m-%d %H:%M" if clock else "%Y-%m-%d")


def _name(node, fallback: str = "") -> str:
    return (node.get("name") or node.get("displayName") or fallback) if isinstance(node, dict) else fallback


def _capped(text: str, limit: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else f"{text[:limit].rstrip()}… [cut, {len(text) - limit} more characters]"


def ranked(issues: Iterable[dict]) -> list[dict]:
    """Most urgent first — no priority last —, then what is being worked on, then the latest change."""
    def state_rank(issue):
        kind = (issue.get("state") or {}).get("type", "")
        order = ("started", "unstarted", "triage", "backlog")
        return order.index(kind) if kind in order else len(order)
    by_change = sorted(issues, key=lambda i: str(i.get("updatedAt") or ""), reverse=True)
    return sorted(by_change, key=lambda i: (int(i.get("priority") or 0) or 5, state_rank(i)))


def issue_line(issue: dict, show_assignee: bool = True) -> str:
    head = f"{issue.get('identifier', '?')} [{_name(issue.get('state'), '?')}]"
    if issue.get("priority"):
        head += f" {issue.get('priorityLabel') or ''}".rstrip()
    notes = [f"project {_name(issue['project'])}"] if issue.get("project") else []
    if issue.get("dueDate"):
        notes.append(f"due {issue['dueDate']}")
    if show_assignee:
        notes.append(_name(issue.get("assignee"), "unassigned"))
    return f"{head} — {issue.get('title', '')}" + (f" ({', '.join(notes)})" if notes else "")


def render_issues(heading: str, issues: Sequence[dict], more: bool = False, show_assignee: bool = True) -> str:
    lines = [f"{heading}: {len(issues)}" + (" (the first ones — narrow it down for the rest)" if more else "")]
    lines += [issue_line(i, show_assignee) for i in issues]
    return "\n".join(lines)


def render_issue(issue: dict) -> str:
    """One issue whole: its fields, relatives, description and comments, oldest comment first."""
    team = issue.get("team") or {}
    facts = [f"State: {_name(issue.get('state'), '?')}", f"Priority: {issue.get('priorityLabel') or 'none'}",
             f"Assignee: {_name(issue.get('assignee'), 'nobody')}", f"Team: {team.get('name', '?')} ({team.get('key', '?')})"]
    if issue.get("project"):
        facts.append(f"Project: {_name(issue['project'])}")
    labels = [_name(label) for label in nodes(issue.get("labels"))]
    if labels:
        facts.append(f"Labels: {', '.join(labels)}")
    if issue.get("dueDate"):
        facts.append(f"Due: {issue['dueDate']}")
    lines = [f"{issue.get('identifier', '?')} — {issue.get('title', '')}", " · ".join(facts),
             f"Created {_day(issue.get('createdAt'))} by {_name(issue.get('creator'), 'someone')}, "
             f"updated {_day(issue.get('updatedAt'))} · {issue.get('url', '')}"]
    if issue.get("parent"):
        lines.append(f"Parent: {issue['parent'].get('identifier', '?')} — {issue['parent'].get('title', '')}")
    children = nodes(issue.get("children"))
    if children:
        lines.append("Sub-issues: " + "; ".join(f"{c.get('identifier', '?')} [{_name(c.get('state'), '?')}] {c.get('title', '')}"
                                                for c in children))
    lines += ["--- Description", _capped(issue.get("description"), DESCRIPTION_LIMIT) or "(none)"]
    comments = sorted(nodes(issue.get("comments")), key=lambda c: str(c.get("createdAt") or ""))
    if comments:
        more = (issue.get("comments") or {}).get("pageInfo", {}).get("hasNextPage")
        lines.append(f"--- Comments: {'the latest ' if more else ''}{len(comments)}, oldest first")
        for comment in comments:
            author = _name(comment.get("user")) or _name(comment.get("externalUser"), "someone")
            lines.append(f"{author}, {_day(comment.get('createdAt'), clock=True)}: {_capped(comment.get('body'), COMMENT_LIMIT)}")
    return "\n".join(lines)


def render_workspace(workspace: Workspace, default_team: str = "") -> str:
    """The prompt data the toolkit carries: whose account it is, and the names a call can use."""
    viewer = workspace.viewer
    account = viewer.name + (f" ({viewer.email})" if viewer.email else "")
    lines = [f"Account: {account}" + (f", workspace {workspace.name}" if workspace.name else "")]
    if not workspace.teams:
        return "\n".join(lines + ["The account is in no team."])
    lines.append("Teams — key, name: states in workflow order")
    lines += [f"{t.key}, {t.name}: {', '.join(s.name for s in t.states)}" for t in workspace.teams]
    if workspace.projects:
        lines.append("Open projects, each with its teams: "
                     + "; ".join(f"{p.name} ({team_keys(workspace, p)})" for p in workspace.projects))
    try:
        lines.append(f"A new issue goes to {resolve_team(workspace, '', default_team).key} unless a team is named.")
    except UnknownName:
        lines.append("A new issue needs its team named.")
    return "\n".join(lines)
