from unittest.mock import ANY, Mock, patch

import pytest

from integrations.linear.LinearClient import LinearError
from integrations.linear.LinearIntegration import LinearIntegration
from tests.unit.waiting import FAILURE_BOUND


@pytest.fixture
def linear():
    with patch.object(LinearIntegration, "get_instance", return_value=Mock(spec=LinearIntegration)) as get_instance:
        yield get_instance.return_value


def reply(commands_instance) -> str:
    return commands_instance.command_processor.set_command_reply.call_args.args[0]


def ran(commands_instance, command: str, params: list[str]) -> str:
    result = commands_instance.run(command, params)
    commands_instance.wait_for_background(timeout=FAILURE_BOUND)
    return result


class TestReads:
    def test_the_list_is_the_users_own_when_nobody_is_named(self, commands_instance, linear):
        linear.issues.return_value = "Open issues assigned to Marcus Example: none."
        ran(commands_instance, "linear_issues", [])
        linear.issues.assert_called_once_with("me", "", "", "")
        commands_instance.command_processor.set_command_reply.assert_called_once_with(
            "Open issues assigned to Marcus Example: none.", contains_error=False, parts=ANY)

    def test_the_filters_arrive_unquoted_and_in_order(self, commands_instance, linear):
        ran(commands_instance, "linear_issues", ['"anyone"', '"ENG"', '"In Progress"', '"Web"'])
        linear.issues.assert_called_once_with("anyone", "ENG", "In Progress", "Web")

    def test_search_words_split_at_a_comma_are_one_search(self, commands_instance, linear):
        ran(commands_instance, "search_linear", ["login", "redirect"])
        linear.search.assert_called_once_with("login redirect")

    def test_an_empty_search_asks_linear_nothing(self, commands_instance, linear):
        assert "failed" in ran(commands_instance, "search_linear", [""])
        linear.search.assert_not_called()

    def test_an_issue_is_read_by_the_id_given(self, commands_instance, linear):
        ran(commands_instance, "read_linear_issue", ['"ENG-7"'])
        linear.issue.assert_called_once_with("ENG-7")

    def test_a_failure_reaches_the_llm_as_text_naming_the_command(self, commands_instance, linear):
        linear.issue.side_effect = LinearError("Linear has no issue ENG-7")
        ran(commands_instance, "read_linear_issue", ["ENG-7"])
        assert "read_linear_issue failed" in reply(commands_instance) and "no issue ENG-7" in reply(commands_instance)


class TestWrites:
    def test_a_title_alone_files_an_issue_with_the_rest_left_empty(self, commands_instance, linear):
        linear.create.return_value = "Created ENG-45"
        ran(commands_instance, "create_linear_issue", ['"Login redirect loops"'])
        linear.create.assert_called_once_with("Login redirect loops", "", "", "", "", "", "")
        assert reply(commands_instance) == "Created ENG-45"

    def test_every_field_of_a_new_issue_keeps_its_place(self, commands_instance, linear):
        ran(commands_instance, "create_linear_issue",
            ["Rotate the keys", "Before Friday.", "OPS", "high", "me", "2026-12-18", "Runbooks"])
        linear.create.assert_called_once_with("Rotate the keys", "Before Friday.", "OPS", "high", "me", "2026-12-18", "Runbooks")

    def test_an_issue_without_a_title_is_not_filed(self, commands_instance, linear):
        assert "failed" in ran(commands_instance, "create_linear_issue", [""])
        linear.create.assert_not_called()

    def test_an_update_skips_the_fields_left_empty(self, commands_instance, linear):
        ran(commands_instance, "update_linear_issue", ["ENG-7", "", "", "urgent"])
        linear.update.assert_called_once_with("ENG-7", "", "", "urgent", "", "", "")

    def test_the_project_is_the_last_field_of_an_update(self, commands_instance, linear):
        ran(commands_instance, "update_linear_issue", ["ENG-7", "", "", "", "", "", "Web"])
        linear.update.assert_called_once_with("ENG-7", "", "", "", "", "", "Web")

    def test_a_comment_split_at_its_commas_is_posted_whole(self, commands_instance, linear):
        ran(commands_instance, "comment_linear_issue", ["ENG-7", "Fixed", " tested", " shipped"])
        linear.comment.assert_called_once_with("ENG-7", "Fixed, tested, shipped")

    def test_a_comment_without_text_is_not_posted(self, commands_instance, linear):
        assert "failed" in ran(commands_instance, "comment_linear_issue", ["ENG-7"])
        linear.comment.assert_not_called()

    def test_a_refused_write_reaches_the_llm_as_text(self, commands_instance, linear):
        linear.update.side_effect = LinearError("No state of ENG matches 'Shipped'. Its states: Todo, Done")
        ran(commands_instance, "update_linear_issue", ["ENG-7", "Shipped"])
        assert "update_linear_issue failed" in reply(commands_instance) and "Todo, Done" in reply(commands_instance)


class TestDescriptions:
    def test_a_new_issue_is_described_by_its_whole_title(self, commands_instance):
        text = commands_instance.describe("create_linear_issue", ["Fix login, then redirect", "Details"])
        assert "Fix login, then redirect" in text and "Details" not in text

    def test_a_write_names_the_issue_it_touches(self, commands_instance):
        assert "ENG-7" in commands_instance.describe("update_linear_issue", ["ENG-7", "Done"])
        assert "ENG-7" in commands_instance.describe("comment_linear_issue", ["ENG-7", "Fixed, tested"])
