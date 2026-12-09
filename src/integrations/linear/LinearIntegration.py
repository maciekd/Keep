"""Linear, the issue tracker, through its GraphQL API with the user's personal API key.

Every command is one or two documents sent on demand; nothing is polled but the workspace —
the account, the teams with each team's states, and the open projects — which the names in a call
are resolved against.
It is kept for `WORKSPACE_TTL` and fetched again when a name is not in it, so a team or a state
added in Linear a minute ago is found without a restart.

What the documents rest on, read from Linear's schema (introspection is open, no key needed):
`issue(id:)` and `commentCreate`'s `issueId` take the identifier (`ENG-123`) as well as the UUID;
`issueUpdate(id:)` documents only "the identifier", so an update reads the issue first — which
it needs anyway for the team whose states a state name is one of — and writes to its UUID.
`issues` orders by creation or update time only: the list is fetched by latest change and
ranked by priority here. `searchIssues` matches by text and by meaning, comments included.

Files travel through the file shelf (`LinearFiles`): a description or a comment that links a
shelf id has the file uploaded and Linear's address put in its place, and an issue read has
its pictures shelved and named by id. `issueUpdate` is given no text here, so it carries none."""
import time
from typing import Callable, List, Optional, TypeVar

from assistant.FileShelf import FILE_MAX_BYTES
from assistant.integration.Integration import Integration
from common.ConfigManager import config
from common.logging import info, trace
from integrations.linear import LinearFiles as files
from integrations.linear import LinearModel as model
from integrations.linear.LinearClient import LinearClient, LinearError
from integrations.linear.LinearModel import Person, UnknownName, Workspace

T = TypeVar("T")

WORKSPACE_TTL = 600
LIST_LIMIT = 50
SEARCH_LIMIT = 20
COMMENTS_SHOWN = 10

_LINE_FIELDS = ("identifier title priority priorityLabel dueDate updatedAt state { name type } assignee { name } "
                "team { key } project { name }")

WORKSPACE = """query Workspace {
  viewer { id name displayName email organization { name } }
  teams(first: 50) { nodes { id key name states { nodes { id name type position } } } }
}"""
# A query of its own: with the teams' states in the same document the two connections would
# multiply towards Linear's complexity limit.
PROJECTS = """query Projects {
  projects(first: 100, filter: { status: { type: { nin: ["completed", "canceled"] } } }) {
    nodes { id name teams(first: 20) { nodes { id } } }
  }
}"""
PEOPLE = "query People { users(first: 250) { nodes { id name displayName email } } }"
ISSUES = f"""query Issues($filter: IssueFilter, $first: Int!) {{
  issues(filter: $filter, first: $first, orderBy: updatedAt) {{ nodes {{ {_LINE_FIELDS} }} pageInfo {{ hasNextPage }} }}
}}"""
SEARCH = f"""query Search($term: String!, $first: Int!) {{
  searchIssues(term: $term, first: $first, includeComments: true) {{ nodes {{ {_LINE_FIELDS} }} pageInfo {{ hasNextPage }} }}
}}"""
ISSUE = f"""query Issue($id: String!, $comments: Int!) {{
  issue(id: $id) {{
    {_LINE_FIELDS} description url createdAt
    team {{ key name }} creator {{ name }} parent {{ identifier title }}
    labels(first: 20) {{ nodes {{ name }} }}
    children(first: 50) {{ nodes {{ identifier title state {{ name }} }} }}
    comments(first: $comments) {{ nodes {{ body createdAt user {{ name }} externalUser {{ name }} }} pageInfo {{ hasNextPage }} }}
  }}
}}"""
ISSUE_TEAM = "query IssueTeam($id: String!) { issue(id: $id) { id identifier team { id key } } }"
_WRITTEN = "identifier title url priority priorityLabel dueDate state { name } assignee { name } team { key name } project { name }"
CREATE = f"mutation CreateIssue($input: IssueCreateInput!) {{ issueCreate(input: $input) {{ success issue {{ {_WRITTEN} }} }} }}"
UPDATE = (f"mutation UpdateIssue($id: String!, $input: IssueUpdateInput!) "
          f"{{ issueUpdate(id: $id, input: $input) {{ success issue {{ {_WRITTEN} }} }} }}")
COMMENT = "mutation Comment($input: CommentCreateInput!) { commentCreate(input: $input) { success comment { url } } }"


class LinearIntegration(Integration):
    """Linear, the issue tracker: the issues of the user's workspace.

    Says what is on the user's plate, finds and reads an issue with its comments, and files,
    updates and comments on issues from a chat or by voice — in the user's own name.

    One personal API key (`linear.api_key`), so everything it reads and writes is what that
    person may. No feed and no webhook: a change in Linear is seen when somebody asks."""
    category = "Everyday"

    @property
    def name(self) -> str:
        return "Linear"

    @property
    def config_keys(self) -> List[str]:
        return ["linear.api_key"]

    def __init__(self):
        super().__init__()
        self._workspace: Optional[Workspace] = None
        self._workspace_at = 0.0

    @staticmethod
    def _client() -> LinearClient:
        return LinearClient(config.get("linear.api_key", ""))

    def _run(self, document: str, variables: Optional[dict] = None) -> dict:
        return self._client().run(document, variables)

    @staticmethod
    def _default_team() -> str:
        return str(config.get("linear.default_team", "") or "").strip()

    def _is_fresh(self) -> bool:
        return self._workspace is not None and time.monotonic() - self._workspace_at < WORKSPACE_TTL

    def workspace(self, fresh: bool = False) -> Workspace:
        """The account, the teams with their states and the open projects, asked again after `WORKSPACE_TTL` or when `fresh`."""
        if fresh or not self._is_fresh():
            self._workspace = model.parse_workspace({**self._run(WORKSPACE), **self._run(PROJECTS)})
            self._workspace_at = time.monotonic()
            info(f"Linear: workspace read — {self._workspace.viewer.name}, {len(self._workspace.teams)} team(s), "
                 f"{len(self._workspace.projects)} open project(s)")
        return self._workspace

    def _lookup(self, find: Callable[[Workspace], T]) -> T:
        """`find` over the workspace as kept, and once more over a fresh one when the name it
        looks for is not there: a team or a state added since the last read."""
        kept = self._is_fresh()
        try:
            return find(self.workspace())
        except UnknownName as e:
            if not kept:
                raise
            trace(f"Linear: {e} — reading the workspace again before giving up")
            return find(self.workspace(fresh=True))

    def people(self) -> list[Person]:
        return [model.parse_person(node) for node in model.nodes(self._run(PEOPLE).get("users"))]

    def check_health(self) -> bool:
        self.workspace(fresh=True)
        return True

    def summary(self) -> str:
        return model.render_workspace(self.workspace(), self._default_team())

    # --- reading -------------------------------------------------------------------------------

    def issues(self, assignee: str = model.ME, team: str = "", state: str = "", project: str = "") -> str:
        who = model.fold(assignee)
        mine = who == model.ME
        def find_team(workspace: Workspace):
            return model.resolve_team(workspace, team) if team.strip() else None
        found_team = self._lookup(find_team)
        issue_filter: dict = {"state": self._lookup(lambda w: model.state_filter(w, state, find_team(w)))}
        if found_team:
            issue_filter["team"] = {"id": {"eq": found_team.id}}
        found_project = self._lookup(lambda w: model.resolve_project(w, project)) if project.strip() else None
        if found_project:
            issue_filter["project"] = {"id": {"eq": found_project.id}}
        if mine:
            issue_filter["assignee"] = {"isMe": {"eq": True}}
            whose = f"assigned to {self.workspace().viewer.name}"
        elif who in model.NOBODY:
            issue_filter["assignee"] = {"null": True}
            whose = "assigned to nobody"
        elif who in model.ANYONE:
            whose = "of anyone"
        else:
            person = model.resolve_person(self.people(), assignee)
            issue_filter["assignee"] = {"id": {"eq": person.id}}
            whose = f"assigned to {person.name}"
        connection = self._run(ISSUES, {"filter": issue_filter, "first": LIST_LIMIT}).get("issues") or {}
        found_issues = model.ranked(model.nodes(connection))
        what = f"{state.strip()} issues" if state.strip() else "Open issues"
        heading = (f"{what} {whose}" + (f" in {found_team.key}" if found_team else "")
                   + (f" in the project {found_project.name}" if found_project else ""))
        if not found_issues:
            info(f"Linear: no issues — {heading}")
            return f"{heading}: none."
        trace(f"Linear: {len(found_issues)} issue(s) — {heading}")
        return model.render_issues(heading, found_issues, bool((connection.get("pageInfo") or {}).get("hasNextPage")),
                                   show_assignee=not mine)

    def search(self, words: str) -> str:
        connection = self._run(SEARCH, {"term": words, "first": SEARCH_LIMIT}).get("searchIssues") or {}
        found = model.nodes(connection)
        if not found:
            info(f"Linear: nothing matches {words!r}")
            return f'No Linear issue matches "{words}".'
        trace(f"Linear: {len(found)} issue(s) match {words!r}")
        return model.render_issues(f'Linear issues matching "{words}", best match first', found,
                                   bool((connection.get("pageInfo") or {}).get("hasNextPage")))

    def issue(self, issue_id: str) -> str:
        wanted = model.identifier(issue_id)
        found = self._run(ISSUE, {"id": wanted, "comments": COMMENTS_SHOWN}).get("issue")
        if not isinstance(found, dict):
            raise LinearError(f"Linear has no issue {wanted}")
        trace(f"Linear: read {wanted}")
        client = self._client()
        found = files.shelved(found, lambda url: client.asset(url, FILE_MAX_BYTES),
                              model.DESCRIPTION_LIMIT, model.COMMENT_LIMIT)
        return model.render_issue(found)

    # --- writing -------------------------------------------------------------------------------

    def _assignee_id(self, asked: str) -> Optional[str]:
        """The UUID of whom `asked` names — the account's own for "me", None for nobody."""
        who = model.fold(asked)
        if who == model.ME:
            return self.workspace().viewer.id
        if who in model.NOBODY:
            return None
        return model.resolve_person(self.people(), asked).id

    @staticmethod
    def _written(payload, action: str) -> dict:
        issue = payload.get("issue") if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or not payload.get("success") or not isinstance(issue, dict):
            raise LinearError(f"Linear did not {action} the issue")
        return issue

    def create(self, title: str, description: str = "", team: str = "", priority: str = "", assignee: str = "",
               due: str = "", project: str = "") -> str:
        if not title.strip():
            raise LinearError("An issue needs a title")
        attached = files.attached(description)
        found_project = self._lookup(lambda w: model.resolve_project(w, project)) if project.strip() else None

        def find_team(workspace: Workspace):
            # The project as this workspace has it: a fresh read may know more of its teams.
            current = next((p for p in workspace.projects if found_project and p.id == found_project.id), found_project)
            return model.team_of_new_issue(workspace, team, self._default_team(), current)
        found = self._lookup(find_team)
        fields: dict = {"teamId": found.id, "title": title.strip()}
        if found_project:
            fields["projectId"] = found_project.id
        if description.strip():
            fields["description"] = description.strip()
        if priority.strip():
            fields["priority"] = model.parse_priority(priority)
        if assignee.strip() and model.fold(assignee) not in model.NOBODY:
            fields["assigneeId"] = self._assignee_id(assignee)
        if due.strip() and (due_date := model.parse_due(due)):
            fields["dueDate"] = due_date
        if attached:
            fields["description"] = files.uploaded(fields["description"], attached, self._client())
        issue = self._written(self._run(CREATE, {"input": fields}).get("issueCreate"), "create")
        info(f"Linear: created {issue.get('identifier')} in {found.key}")
        return f"Created {model.issue_line(issue)} in {found.name}: {issue.get('url', '')}"

    def update(self, issue_id: str, state: str = "", assignee: str = "", priority: str = "", title: str = "",
               due: str = "", project: str = "") -> str:
        wanted = model.identifier(issue_id)
        if not any(value.strip() for value in (state, assignee, priority, title, due, project)):
            raise LinearError(f"Nothing to change on {wanted}: give a state, an assignee, a priority, a title, "
                              f"a due date or a project")
        current = self._run(ISSUE_TEAM, {"id": wanted}).get("issue")
        if not isinstance(current, dict) or not current.get("id"):
            raise LinearError(f"Linear has no issue {wanted}")
        fields: dict = {}
        team_id = (current.get("team") or {}).get("id")
        if state.strip():

            def find_state(workspace: Workspace):
                team = next((t for t in workspace.teams if t.id == team_id), None)
                if team is None:
                    raise UnknownName(f"{wanted} is in a team the API key does not see")
                return model.resolve_state(team, state)
            fields["stateId"] = self._lookup(find_state).id
        if assignee.strip():
            fields["assigneeId"] = self._assignee_id(assignee)
        if priority.strip():
            fields["priority"] = model.parse_priority(priority)
        if title.strip():
            fields["title"] = title.strip()
        if due.strip():
            fields["dueDate"] = model.parse_due(due)
        if model.fold(project) in model.CLEAR:
            fields["projectId"] = None
        elif project.strip():
            def find_project(workspace: Workspace):
                found = model.resolve_project(workspace, project)
                if team_id not in found.team_ids:
                    raise UnknownName(f"The project {found.name} does not have the team {wanted} is in: "
                                      f"its teams are {model.team_keys(workspace, found)}")
                return found
            fields["projectId"] = self._lookup(find_project).id
        issue = self._written(self._run(UPDATE, {"id": current["id"], "input": fields}).get("issueUpdate"), "update")
        info(f"Linear: updated {wanted} ({', '.join(sorted(fields))})")
        return f"Updated: {model.issue_line(issue)}: {issue.get('url', '')}"

    def comment(self, issue_id: str, text: str) -> str:
        wanted = model.identifier(issue_id)
        if not text.strip():
            raise LinearError("A comment needs its text")
        body = files.uploaded(text.strip(), files.attached(text), self._client())
        payload = self._run(COMMENT, {"input": {"issueId": wanted, "body": body}}).get("commentCreate")
        if not isinstance(payload, dict) or not payload.get("success"):
            raise LinearError(f"Linear did not add the comment to {wanted}")
        info(f"Linear: commented on {wanted}")
        return f"Comment added to {wanted}: {(payload.get('comment') or {}).get('url', '')}"
