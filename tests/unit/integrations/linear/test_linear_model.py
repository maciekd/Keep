import pytest

from integrations.linear import LinearModel as model
from integrations.linear.LinearClient import LinearError
from integrations.linear.LinearModel import UnknownName
from tests.unit.integrations.linear.linear_fakes import ALICE, ALICIA, CAROL, ENG, MARCUS, OPS, issue, workspace

WORKSPACE = model.parse_workspace(workspace())
ENGINEERING = next(t for t in WORKSPACE.teams if t.key == "ENG")
PEOPLE = [model.parse_person(p) for p in (MARCUS, ALICE, ALICIA, CAROL)]


class TestWorkspace:
    def test_a_teams_states_are_put_in_workflow_order(self):
        assert [s.name for s in ENGINEERING.states] == ["Backlog", "Todo", "In Progress", "In Review", "Done", "Canceled"]

    def test_an_answer_without_the_account_is_an_error(self):
        with pytest.raises(LinearError):
            model.parse_workspace({"viewer": None, "teams": {"nodes": []}})


class TestTeam:
    @pytest.mark.parametrize("asked", ["ENG", "eng", "Engineering", " engineering ", "engin"])
    def test_a_team_is_found_by_key_or_name_in_any_case(self, asked):
        assert model.resolve_team(WORKSPACE, asked).key == "ENG"

    def test_nothing_asked_takes_the_configured_default(self):
        assert model.resolve_team(WORKSPACE, "", "ops").key == "OPS"

    def test_the_named_team_outranks_the_default(self):
        assert model.resolve_team(WORKSPACE, "ENG", "OPS").key == "ENG"

    def test_nothing_asked_and_one_team_needs_no_default(self):
        alone = model.parse_workspace(workspace(OPS))
        assert model.resolve_team(alone, "").key == "OPS"

    def test_nothing_asked_among_several_teams_lists_them(self):
        with pytest.raises(UnknownName) as raised:
            model.resolve_team(WORKSPACE, "")
        assert "ENG" in str(raised.value) and "OPS" in str(raised.value)

    def test_an_unknown_team_lists_the_real_ones(self):
        with pytest.raises(UnknownName) as raised:
            model.resolve_team(WORKSPACE, "Marketing")
        assert "Engineering" in str(raised.value) and "Operations" in str(raised.value)


class TestState:
    def test_a_part_of_the_name_is_enough_when_one_state_holds_it(self):
        assert model.resolve_state(ENGINEERING, "progress").name == "In Progress"

    def test_the_whole_name_outranks_a_state_that_merely_holds_it(self):
        team = model.parse_workspace(workspace({**ENG, "states": {"nodes": [
            {"id": "s1", "name": "Review", "type": "started", "position": 0},
            {"id": "s2", "name": "In Review", "type": "started", "position": 1}]}})).teams[0]
        assert model.resolve_state(team, "review").id == "s1"

    def test_a_word_two_states_hold_is_refused_with_the_states(self):
        with pytest.raises(UnknownName) as raised:
            model.resolve_state(ENGINEERING, "in")
        assert "In Progress" in str(raised.value) and "In Review" in str(raised.value)

    def test_a_state_of_another_team_is_unknown_here(self):
        with pytest.raises(UnknownName, match="Backlog"):
            model.resolve_state(ENGINEERING, "Doing")


class TestStateFilter:
    def test_nothing_asked_leaves_out_what_is_closed(self):
        assert set(model.state_filter(WORKSPACE, "")["type"]["nin"]) >= {"completed", "canceled"}

    def test_a_state_name_is_asked_for_as_linear_spells_it(self):
        assert model.state_filter(WORKSPACE, "in progress") == {"name": {"eqIgnoreCase": "In Progress"}}

    def test_a_state_type_lists_every_state_of_that_type(self):
        assert model.state_filter(WORKSPACE, "Completed") == {"type": {"eq": "completed"}}

    def test_a_state_only_another_team_has_is_unknown_within_the_named_team(self):
        with pytest.raises(UnknownName):
            model.state_filter(WORKSPACE, "Doing", ENGINEERING)
        assert model.state_filter(WORKSPACE, "Doing") == {"name": {"eqIgnoreCase": "Doing"}}


class TestPerson:
    @pytest.mark.parametrize("asked, expected", [("Carol", "user-carol"), ("carol lind", "user-carol"),
                                                 ("berg@example.com", "user-alicia"), ("aberg", "user-alicia")])
    def test_a_person_is_found_by_any_of_their_names(self, asked, expected):
        assert model.resolve_person(PEOPLE, asked).id == expected

    def test_a_first_name_two_people_share_names_both(self):
        with pytest.raises(UnknownName) as raised:
            model.resolve_person(PEOPLE, "Alice")
        assert "Alice Ek" in str(raised.value) and "Alice Berg" in str(raised.value)

    def test_a_stranger_is_refused_with_the_people_there_are(self):
        with pytest.raises(UnknownName, match="Carol Lind"):
            model.resolve_person(PEOPLE, "Dave")


class TestValues:
    @pytest.mark.parametrize("asked, number", [("urgent", 1), ("High", 2), ("normal", 3), ("medium", 3), ("low", 4),
                                               ("none", 0), ("2", 2)])
    def test_a_priority_word_becomes_linears_number(self, asked, number):
        assert model.parse_priority(asked) == number

    def test_an_unknown_priority_is_refused(self):
        with pytest.raises(LinearError):
            model.parse_priority("asap")

    def test_the_clearing_word_is_no_date(self):
        assert model.parse_due("none") is None and model.parse_due("2026-12-20") == "2026-12-20"

    def test_a_date_written_another_way_is_refused(self):
        with pytest.raises(LinearError):
            model.parse_due("20/12/2026")

    @pytest.mark.parametrize("given", ["eng-12", " ENG-12 ", "https://linear.app/mlab/issue/ENG-12/login-redirect-loops"])
    def test_an_issue_id_is_read_out_of_what_was_passed(self, given):
        assert model.identifier(given) == "ENG-12"

    def test_words_are_no_issue_id(self):
        with pytest.raises(LinearError):
            model.identifier("the login bug")


class TestRendering:
    def test_urgent_comes_first_and_no_priority_last(self):
        issues = [issue("ENG-1", "a"), issue("ENG-2", "b", priority=4), issue("ENG-3", "c", priority=1), issue("ENG-4", "d", priority=2)]
        assert [i["identifier"] for i in model.ranked(issues)] == ["ENG-3", "ENG-4", "ENG-2", "ENG-1"]

    def test_within_a_priority_work_in_progress_leads_then_the_latest_change(self):
        issues = [issue("ENG-1", "a", "Backlog", "backlog", 2),
                  issue("ENG-2", "b", "Todo", "unstarted", 2, updatedAt="2026-12-01T12:00:00.000Z"),
                  issue("ENG-3", "c", "Todo", "unstarted", 2, updatedAt="2026-12-07T12:00:00.000Z"),
                  issue("ENG-4", "d", "In Progress", "started", 2)]
        assert [i["identifier"] for i in model.ranked(issues)] == ["ENG-4", "ENG-3", "ENG-2", "ENG-1"]

    def test_a_line_says_state_priority_and_due_date(self):
        line = model.issue_line(issue("ENG-7", "Login redirect loops", "In Progress", "started", 2, dueDate="2026-12-15",
                                      project={"name": "Web"}))
        assert all(part in line for part in ("ENG-7", "In Progress", "High", "Login redirect loops", "2026-12-15", "unassigned", "Web"))

    def test_the_users_own_list_does_not_repeat_their_name_on_every_line(self):
        mine = issue("ENG-7", "Login redirect loops", assignee={"name": "Marcus Example"})
        assert "Marcus" not in model.issue_line(mine, show_assignee=False)
        assert "Marcus Example" in model.issue_line(mine)

    def test_a_cut_list_says_there_is_more(self):
        whole = model.render_issues("Open issues", [issue("ENG-1", "a")])
        cut = model.render_issues("Open issues", [issue("ENG-1", "a")], more=True)
        assert len(cut.splitlines()[0]) > len(whole.splitlines()[0])

    def test_an_issue_is_shown_whole_with_its_comments_oldest_first(self):
        text = model.render_issue(issue(
            "ENG-7", "Login redirect loops", "In Progress", "started", 2, description="Happens after the session expires.",
            url="https://linear.example/ENG-7", createdAt="2026-12-01T12:00:00.000Z", creator={"name": "Alice Ek"},
            team={"key": "ENG", "name": "Engineering"}, project={"name": "Web"}, parent={"identifier": "ENG-3", "title": "Login"},
            labels={"nodes": [{"name": "bug"}]}, children={"nodes": [{"identifier": "ENG-9", "title": "Add a test", "state": {"name": "Todo"}}]},
            comments={"nodes": [{"body": "Second thought", "createdAt": "2026-12-03T12:00:00.000Z", "user": {"name": "Carol Lind"}},
                                {"body": "First thought", "createdAt": "2026-12-02T12:00:00.000Z", "user": None,
                                 "externalUser": {"name": "Dave (Slack)"}}]}))
        for part in ("Engineering", "Web", "bug", "ENG-3", "ENG-9", "Alice Ek", "Happens after the session expires.",
                     "https://linear.example/ENG-7", "Carol Lind", "Dave (Slack)"):
            assert part in text
        assert text.index("First thought") < text.index("Second thought")

    def test_a_long_description_is_cut_and_says_so(self):
        text = model.render_issue(issue("ENG-7", "Long", description="x" * (model.DESCRIPTION_LIMIT + 250)))
        assert "x" * (model.DESCRIPTION_LIMIT + 1) not in text and "250" in text

    def test_the_workspace_names_what_a_call_can_use(self):
        text = model.render_workspace(WORKSPACE, "OPS")
        assert "Marcus Example" in text and "Mlab" in text
        assert any(line.startswith("ENG") and "In Progress" in line for line in text.splitlines())
        assert "OPS" in text.splitlines()[-1]

    def test_several_teams_without_a_default_say_a_team_must_be_named(self):
        assert model.render_workspace(WORKSPACE).splitlines()[-1] != model.render_workspace(WORKSPACE, "OPS").splitlines()[-1]
        assert "ENG" not in model.render_workspace(WORKSPACE).splitlines()[-1]


class TestAnIssuesLink:
    @pytest.mark.xfail(strict=True, reason="LinearModel.identifier takes the first key-and-number in the text: in a "
                                           "link whose workspace name ends in a number (linear.app/studio-54/issue/"
                                           "ENG-12/…) that is the workspace, read as the issue STUDIO-54")
    def test_a_workspace_named_with_a_number_is_not_the_issue(self):
        assert model.identifier("https://linear.app/studio-54/issue/ENG-12/login-redirect-loops") == "ENG-12"

    def test_a_number_in_the_titles_part_of_the_link_is_not_the_issue(self):
        assert model.identifier("https://linear.app/mlab/issue/ENG-12/move-to-python-3") == "ENG-12"
