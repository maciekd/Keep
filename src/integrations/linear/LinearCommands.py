"""The Linear commands: the issue list, a search, one issue read whole, and the three that write — file, update, comment."""
from assistant.commands.CommandSet import CommandSet
from common.logging import info
from integrations.linear.LinearClient import LinearError
from integrations.linear.LinearIntegration import LinearIntegration


def _argument(args: tuple, index: int) -> str:
    """The index-th argument without the quotes the LLM may have left on it; "" when absent."""
    return args[index].strip().strip("\"'`").strip() if index < len(args) else ""


class LinearCommands(CommandSet):
    """Lists, searches and reads the user's Linear issues, and files, updates and comments on them."""
    MULTI_PARAM_COMMANDS = frozenset({"linear_issues", "search_linear", "create_linear_issue", "update_linear_issue",
                                      "comment_linear_issue"})

    def _background(self, command: str, operation: str, *args: str):
        def run(*values):
            try:
                return getattr(LinearIntegration.get_instance(), operation)(*values)
            except LinearError as e:
                info(f"{command}: {e}")
                return f"{command} failed: {e}"
        self.background_command(run, args)

    def cmd_linear_issues(self, *args: str):
        self._background("linear_issues", "issues", _argument(args, 0) or "me", *(_argument(args, i) for i in range(1, 4)))

    def cmd_search_linear(self, *args: str):
        # Words the LLM left unquoted arrive split at their commas.
        words = " ".join(filter(None, (_argument(args, i) for i in range(len(args)))))
        if not words:
            return 'search_linear failed: give the words to search for, e.g. search_linear("login redirect")'
        self._background("search_linear", "search", words)

    def cmd_read_linear_issue(self, parameter_string: str):
        issue_id = self.commands.first_argument(parameter_string or "")
        if not issue_id:
            return 'read_linear_issue failed: give the issue\'s id, e.g. read_linear_issue("ENG-123")'
        self._background("read_linear_issue", "issue", issue_id)

    def cmd_create_linear_issue(self, *args: str):
        if not _argument(args, 0):
            return 'create_linear_issue failed: give the title, e.g. create_linear_issue("Login redirect loops")'
        self._background("create_linear_issue", "create", *(_argument(args, i) for i in range(7)))

    def cmd_update_linear_issue(self, *args: str):
        if not _argument(args, 0):
            return 'update_linear_issue failed: give the issue\'s id, e.g. update_linear_issue("ENG-123", "Done")'
        self._background("update_linear_issue", "update", *(_argument(args, i) for i in range(7)))

    def cmd_comment_linear_issue(self, *args: str):
        # A comment the LLM left unquoted arrives split at its commas: everything after the id is the text.
        issue_id, text = _argument(args, 0), ", ".join(a.strip() for a in args[1:]).strip().strip("\"'`").strip()
        if not issue_id or not text:
            return 'comment_linear_issue failed: give the issue\'s id and the text, e.g. comment_linear_issue("ENG-123", "Fixed in the last build")'
        self._background("comment_linear_issue", "comment", issue_id, text)

    def describe_linear_issues(self, p):
        return "Checking the Linear issues"

    def describe_search_linear(self, p):
        return f"Searching Linear for {p.strip()}"

    def describe_read_linear_issue(self, p):
        return f"Reading {self.commands.first_argument(p)} in Linear"

    def describe_create_linear_issue(self, p, params=None):
        return f"Filing “{_argument(tuple(params), 0) if params else self.commands.first_argument(p)}” in Linear"

    def describe_update_linear_issue(self, p):
        return f"Updating {self.commands.first_argument(p)} in Linear"

    def describe_comment_linear_issue(self, p):
        return f"Commenting on {self.commands.first_argument(p)} in Linear"
