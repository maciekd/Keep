from unittest.mock import patch

import pytest

from integrations.linear import LinearIntegration as module
from integrations.linear.LinearClient import LinearClient, LinearError
from integrations.linear.LinearIntegration import LinearIntegration
from integrations.linear.LinearModel import UnknownName
from tests.unit.integrations.linear.linear_fakes import ENG, OPS, FakeLinear, FakeStorage, issue, team, state, workspace

WRITTEN = {"identifier": "ENG-45", "title": "Login redirect loops", "url": "https://linear.example/ENG-45", "priority": 2,
           "priorityLabel": "High", "dueDate": None, "state": {"name": "Backlog"}, "assignee": None,
           "team": {"key": "ENG", "name": "Engineering"}}


def linear(api: FakeLinear, default_team: str = "", storage: FakeStorage = None) -> LinearIntegration:
    """An integration of its own (never the singleton) over the fake API and the fake file
    storage; the patches last for the test."""
    values = {"linear.api_key": "lin_api_fictional0000", "linear.default_team": default_team}
    storage = storage or FakeStorage()
    patch.object(module.config, "get", side_effect=lambda key, default=None: values.get(key, default)).start()
    patch.object(LinearClient, "run", side_effect=api).start()
    patch.object(LinearClient, "upload", side_effect=storage.upload).start()
    patch.object(LinearClient, "asset", side_effect=storage.asset).start()
    return LinearIntegration()


@pytest.fixture(autouse=True)
def _stop_patches():
    yield
    patch.stopall()


def listing(*issues, more=False):
    return {"issues": {"nodes": list(issues), "pageInfo": {"hasNextPage": more}}}


class TestWorkspace:
    def test_the_workspace_is_read_once_for_several_calls(self):
        api = FakeLinear(Issues=listing())
        integration = linear(api)
        integration.issues()
        integration.issues(team="ENG")
        assert len(api.sent("Workspace")) == 1

    def test_a_team_added_since_the_last_read_is_found_by_reading_again(self):
        api = FakeLinear(Issues=listing())
        integration = linear(api)
        integration.workspace()
        api.answers["Workspace"] = workspace(ENG, OPS, team("WEB", "Web", state("web", "Todo", "unstarted", 0)))
        integration.issues(team="WEB")
        assert len(api.sent("Workspace")) == 2
        assert api.sent("Issues")[0]["filter"]["team"] == {"id": {"eq": "team-web"}}

    def test_a_team_that_does_not_exist_costs_one_more_read_and_is_refused(self):
        api = FakeLinear()
        integration = linear(api)
        integration.workspace()
        with pytest.raises(UnknownName):
            integration.issues(team="Marketing")
        assert len(api.sent("Workspace")) == 2 and not api.sent("Issues")

    def test_the_health_check_asks_linear_every_time(self):
        api = FakeLinear()
        integration = linear(api)
        assert integration.check_health() and integration.check_health()
        assert len(api.sent("Workspace")) == 2

    def test_a_refused_key_fails_the_health_check(self):
        integration = linear(FakeLinear(Workspace=LinearError("Linear refused the API key")))
        with pytest.raises(LinearError):
            integration.check_health()


class TestIssues:
    def test_by_default_the_users_own_open_issues_are_asked_for(self):
        api = FakeLinear(Issues=listing(issue("ENG-1", "Low thing", priority=4), issue("ENG-2", "Urgent thing", priority=1)))
        text = linear(api).issues()
        asked = api.sent("Issues")[0]["filter"]
        assert asked["assignee"] == {"isMe": {"eq": True}} and "team" not in asked
        assert "completed" in asked["state"]["type"]["nin"]
        assert text.index("Urgent thing") < text.index("Low thing")
        assert "Marcus Example" in text.splitlines()[0]

    def test_a_named_person_is_asked_for_by_their_id(self):
        api = FakeLinear(Issues=listing(issue("ENG-1", "Thing", assignee={"name": "Carol Lind"})))
        text = linear(api).issues("carol", "eng", "In Progress")
        asked = api.sent("Issues")[0]["filter"]
        assert asked["assignee"] == {"id": {"eq": "user-carol"}} and asked["team"] == {"id": {"eq": "team-eng"}}
        assert asked["state"] == {"name": {"eqIgnoreCase": "In Progress"}}
        assert "Carol Lind" in text

    @pytest.mark.parametrize("who, expected", [("nobody", {"null": True}), ("anyone", None)])
    def test_nobody_and_anyone_are_not_looked_up_as_people(self, who, expected):
        api = FakeLinear(Issues=listing())
        linear(api).issues(who)
        assert api.sent("Issues")[0]["filter"].get("assignee") == expected and not api.sent("People")

    def test_a_project_is_asked_for_by_its_id_and_named_in_the_heading(self):
        api = FakeLinear(Issues=listing(issue("ENG-1", "Thing")))
        text = linear(api).issues("anyone", project="migr")
        assert api.sent("Issues")[0]["filter"]["project"] == {"id": {"eq": "project-migration"}}
        assert "Migration" in text.splitlines()[0]

    def test_an_unknown_project_asks_for_no_issues(self):
        api = FakeLinear()
        with pytest.raises(UnknownName, match="Runbooks"):
            linear(api).issues(project="Billing")
        assert not api.sent("Issues")

    def test_an_empty_list_says_none_rather_than_nothing(self):
        assert "none" in linear(FakeLinear(Issues=listing())).issues().lower()

    def test_a_search_passes_the_words_and_keeps_linears_order(self):
        found = {"searchIssues": {"nodes": [issue("ENG-9", "Best match"), issue("ENG-2", "Urgent but weaker", priority=1)],
                                  "pageInfo": {"hasNextPage": False}}}
        api = FakeLinear(Search=found)
        text = linear(api).search("login redirect")
        assert api.sent("Search")[0]["term"] == "login redirect"
        assert text.index("Best match") < text.index("Urgent but weaker")

    def test_a_search_without_a_match_says_so(self):
        api = FakeLinear(Search={"searchIssues": {"nodes": [], "pageInfo": {"hasNextPage": False}}})
        assert "login redirect" in linear(api).search("login redirect")

    def test_an_issue_is_asked_for_by_its_identifier(self):
        api = FakeLinear(Issue={"issue": issue("ENG-7", "Login redirect loops", description="After the session expires.")})
        text = linear(api).issue("https://linear.app/mlab/issue/eng-7/login-redirect-loops")
        assert api.sent("Issue")[0]["id"] == "ENG-7" and "After the session expires." in text

    def test_an_issue_linear_does_not_hand_back_is_an_error(self):
        with pytest.raises(LinearError, match="ENG-7"):
            linear(FakeLinear(Issue={"issue": None})).issue("ENG-7")


class TestCreate:
    def created(self, **changes):
        return {"issueCreate": {"success": True, "issue": {**WRITTEN, **changes}}}

    def test_a_bare_title_goes_to_the_default_team_with_nothing_else_set(self):
        api = FakeLinear(CreateIssue=self.created())
        text = linear(api, default_team="eng").create("  Login redirect loops ")
        assert api.sent("CreateIssue")[0]["input"] == {"teamId": "team-eng", "title": "Login redirect loops"}
        assert "ENG-45" in text and "https://linear.example/ENG-45" in text

    def test_the_words_become_linears_values(self):
        api = FakeLinear(CreateIssue=self.created())
        linear(api).create("Rotate the keys", "Before **Friday**.", "Operations", "high", "me", "2026-12-18")
        assert api.sent("CreateIssue")[0]["input"] == {
            "teamId": "team-ops", "title": "Rotate the keys", "description": "Before **Friday**.", "priority": 2,
            "assigneeId": "user-marcus", "dueDate": "2026-12-18"}

    def test_a_project_of_one_team_names_the_team_by_itself(self):
        api = FakeLinear(CreateIssue=self.created())
        linear(api).create("Write the failover steps", project="runbooks")
        assert api.sent("CreateIssue")[0]["input"] == {
            "teamId": "team-ops", "title": "Write the failover steps", "projectId": "project-runbooks"}

    def test_a_project_of_one_team_outranks_a_default_team_it_does_not_have(self):
        api = FakeLinear(CreateIssue=self.created())
        linear(api, default_team="ENG").create("Write the failover steps", project="Runbooks")
        assert api.sent("CreateIssue")[0]["input"]["teamId"] == "team-ops"

    def test_a_project_of_several_teams_takes_the_default_team_when_it_has_it(self):
        api = FakeLinear(CreateIssue=self.created())
        linear(api, default_team="OPS").create("Move the database", project="Migration")
        assert api.sent("CreateIssue")[0]["input"]["teamId"] == "team-ops"

    def test_a_project_of_several_teams_and_no_default_needs_the_team_named(self):
        api = FakeLinear(CreateIssue=self.created())
        with pytest.raises(UnknownName) as raised:
            linear(api).create("Move the database", project="Migration")
        assert "ENG" in str(raised.value) and "OPS" in str(raised.value) and not api.sent("CreateIssue")

    def test_a_named_team_the_project_does_not_have_files_nothing(self):
        api = FakeLinear(CreateIssue=self.created())
        with pytest.raises(UnknownName, match="Web"):
            linear(api).create("Fix the footer", team="OPS", project="Web")
        assert not api.sent("CreateIssue")

    def test_without_a_team_or_a_default_nothing_is_filed(self):
        api = FakeLinear(CreateIssue=self.created())
        with pytest.raises(UnknownName):
            linear(api).create("Login redirect loops")
        assert not api.sent("CreateIssue")

    def test_a_bad_priority_is_refused_before_anything_is_filed(self):
        api = FakeLinear(CreateIssue=self.created())
        with pytest.raises(LinearError):
            linear(api, default_team="ENG").create("Login redirect loops", priority="asap")
        assert not api.sent("CreateIssue")

    def test_a_create_linear_did_not_confirm_is_an_error(self):
        api = FakeLinear(CreateIssue={"issueCreate": {"success": False, "issue": None}})
        with pytest.raises(LinearError):
            linear(api, default_team="ENG").create("Login redirect loops")


    def test_a_named_team_of_a_project_with_several_outranks_the_default(self):
        api = FakeLinear(CreateIssue=self.created())
        linear(api, default_team="ENG").create("Move the runbooks", team="operations", project="migration")
        assert api.sent("CreateIssue")[0]["input"] == {"teamId": "team-ops", "title": "Move the runbooks",
                                                       "projectId": "project-migration"}


class TestUpdate:
    def api(self, team_id="team-ops"):
        return FakeLinear(IssueTeam={"issue": {"id": "uuid-7", "identifier": "OPS-7", "team": {"id": team_id, "key": "OPS"}}},
                          UpdateIssue={"issueUpdate": {"success": True, "issue": {**WRITTEN, "identifier": "OPS-7"}}})

    def test_a_state_is_one_of_the_issues_own_team_and_the_write_goes_to_the_uuid(self):
        """Both teams have a "Done"; the id sent must be Operations'."""
        api = self.api()
        text = linear(api).update("ops-7", "done")
        assert api.sent("IssueTeam")[0]["id"] == "OPS-7"
        assert api.sent("UpdateIssue")[0] == {"id": "uuid-7", "input": {"stateId": "ops-done"}}
        assert "OPS-7" in text

    def test_only_what_is_given_is_sent(self):
        api = self.api()
        linear(api).update("OPS-7", priority="urgent", title="Rotate the keys now")
        assert api.sent("UpdateIssue")[0]["input"] == {"priority": 1, "title": "Rotate the keys now"}

    def test_nobody_unassigns_and_none_clears_the_due_date(self):
        api = self.api()
        linear(api).update("OPS-7", assignee="nobody", due="none")
        assert api.sent("UpdateIssue")[0]["input"] == {"assigneeId": None, "dueDate": None}

    def test_a_person_is_assigned_by_id(self):
        api = self.api()
        linear(api).update("OPS-7", assignee="Carol")
        assert api.sent("UpdateIssue")[0]["input"] == {"assigneeId": "user-carol"}

    def test_a_project_of_the_issues_team_is_set_by_id(self):
        api = self.api()
        linear(api).update("OPS-7", project="migration")
        assert api.sent("UpdateIssue")[0]["input"] == {"projectId": "project-migration"}

    def test_none_takes_the_issue_out_of_its_project(self):
        api = self.api()
        linear(api).update("OPS-7", project="none")
        assert api.sent("UpdateIssue")[0]["input"] == {"projectId": None}

    def test_a_project_without_the_issues_team_writes_nothing(self):
        api = self.api()
        with pytest.raises(UnknownName, match="ENG"):
            linear(api).update("OPS-7", project="Web")
        assert not api.sent("UpdateIssue")

    def test_a_state_the_team_does_not_have_writes_nothing(self):
        api = self.api()
        with pytest.raises(UnknownName, match="Doing"):
            linear(api).update("OPS-7", "In Review")
        assert not api.sent("UpdateIssue")

    def test_nothing_to_change_asks_linear_nothing(self):
        api = self.api()
        with pytest.raises(LinearError):
            linear(api).update("OPS-7")
        assert not api.calls

    def test_an_unknown_issue_writes_nothing(self):
        api = FakeLinear(IssueTeam={"issue": None})
        with pytest.raises(LinearError, match="OPS-7"):
            linear(api).update("OPS-7", "Done")
        assert not api.sent("UpdateIssue")


    def test_a_state_for_an_issue_in_a_team_the_key_does_not_see_writes_nothing(self):
        """The issue can be read (it is shared with the user) while its team is none of theirs:
        there is no workflow to find the state in, and no other team's state may be sent."""
        api = self.api(team_id="team-design")
        with pytest.raises(UnknownName, match="OPS-7"):
            linear(api).update("OPS-7", "Done")
        assert not api.sent("UpdateIssue")


class TestComment:
    def test_the_comment_goes_to_the_issue_by_its_identifier(self):
        api = FakeLinear(Comment={"commentCreate": {"success": True, "comment": {"url": "https://linear.example/ENG-7#c1"}}})
        text = linear(api).comment("eng-7", " Fixed in the last build. ")
        assert api.sent("Comment")[0]["input"] == {"issueId": "ENG-7", "body": "Fixed in the last build."}
        assert "https://linear.example/ENG-7#c1" in text

    def test_a_comment_linear_did_not_confirm_is_an_error_not_a_success(self):
        api = FakeLinear(Comment={"commentCreate": {"success": False, "comment": None}})
        with pytest.raises(LinearError, match="ENG-7"):
            linear(api).comment("ENG-7", "Fixed in the last build.")

    def test_an_empty_comment_is_not_posted(self):
        api = FakeLinear()
        with pytest.raises(LinearError):
            linear(api).comment("ENG-7", "  ")
        assert not api.calls


def test_the_summary_is_the_workspace_with_the_configured_default():
    text = linear(FakeLinear(), default_team="OPS").summary()
    assert "Engineering" in text and "OPS" in text.splitlines()[-1]
    projects = next(line for line in text.splitlines() if "Runbooks" in line)
    assert "Web (ENG)" in projects and "Migration (ENG, OPS)" in projects
