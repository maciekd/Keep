"""common/ClaudeCli over a faked `claude` binary: no process is started."""
import json
import os
import subprocess
from unittest.mock import patch

import pytest

from common import ClaudeCli


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def cli_at():
    with patch.object(ClaudeCli, "path", return_value="/opt/bin/claude"):
        yield


class TestPath:
    def test_the_path_wins(self):
        with patch.object(ClaudeCli.shutil, "which", return_value="/usr/bin/claude"):
            assert ClaudeCli.path() == "/usr/bin/claude"

    def test_an_install_place_is_found_when_the_path_is_short(self):
        homebrew = "/opt/homebrew/bin/claude"
        with patch.object(ClaudeCli.shutil, "which", return_value=None), \
                patch.object(ClaudeCli.os.path, "isfile", side_effect=lambda place: place == homebrew), \
                patch.object(ClaudeCli.os, "access", return_value=True):
            assert ClaudeCli.path() == homebrew

    def test_a_file_that_cannot_be_run_is_no_cli(self):
        with patch.object(ClaudeCli.shutil, "which", return_value=None), \
                patch.object(ClaudeCli.os.path, "isfile", return_value=True), \
                patch.object(ClaudeCli.os, "access", return_value=False):
            assert ClaudeCli.path() is None


class TestPlanEnv:
    SERVER = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-test-key", "ANTHROPIC_BASE_URL": "http://relay.example",
              "CLAUDECODE": "1", "CLAUDE_CODE_ENTRYPOINT": "cli", "CLAUDE_CONFIG_DIR": "/home/marcus/.claude",
              "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test"}

    def test_a_key_and_a_parent_sessions_switches_never_reach_the_child(self):
        with patch.dict(os.environ, self.SERVER, clear=True):
            env = ClaudeCli.plan_env()
        assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_BASE_URL" not in env and "CLAUDECODE" not in env
        assert env["PATH"] == "/usr/bin"

    def test_where_the_login_is_stays(self):
        with patch.dict(os.environ, self.SERVER, clear=True):
            env = ClaudeCli.plan_env()
        assert env["CLAUDE_CONFIG_DIR"] == "/home/marcus/.claude"
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test"

    def test_the_child_names_keep_as_its_caller_whatever_the_server_was_started_from(self):
        with patch.dict(os.environ, self.SERVER, clear=True):
            assert ClaudeCli.plan_env()["CLAUDE_CODE_ENTRYPOINT"] == ClaudeCli.ENTRYPOINT

    def test_only_the_usage_probe_may_make_the_calls_a_completion_has_no_use_for(self):
        with patch.dict(os.environ, self.SERVER, clear=True):
            assert ClaudeCli.plan_env()[ClaudeCli.NONESSENTIAL_OFF] == "1"
            assert ClaudeCli.NONESSENTIAL_OFF not in ClaudeCli.plan_env(nonessential_traffic=True)

    def test_what_a_caller_adds_wins(self):
        with patch.dict(os.environ, self.SERVER, clear=True):
            assert ClaudeCli.plan_env({"ANTHROPIC_BASE_URL": "http://127.0.0.1:9"})["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9"


class TestAuthStatus:
    LOGGED_IN = json.dumps({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                            "email": "m@mlab.test", "subscriptionType": "pro"})

    def test_a_plan_login(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=completed(self.LOGGED_IN)) as run:
            status = ClaudeCli.auth_status()
        assert status.logged_in and status.on_plan
        assert (status.plan, status.account) == ("pro", "m@mlab.test")
        assert run.call_args[0][0] == ["/opt/bin/claude", "auth", "status", "--json"]   # a contract with the CLI

    def test_a_login_without_a_subscription_is_no_plan(self, cli_at):
        console = json.dumps({"loggedIn": True, "authMethod": "console", "apiProvider": "firstParty"})
        with patch.object(ClaudeCli.subprocess, "run", return_value=completed(console)):
            status = ClaudeCli.auth_status()
        assert status.logged_in and not status.on_plan
        assert status.account == "console"

    def test_logged_out(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=completed(json.dumps({"loggedIn": False}), returncode=1)):
            status = ClaudeCli.auth_status()
        assert not status.logged_in and not status.problem and status.path == "/opt/bin/claude"

    def test_no_cli(self):
        with patch.object(ClaudeCli, "path", return_value=None), patch.object(ClaudeCli.subprocess, "run") as run:
            status = ClaudeCli.auth_status()
        assert status.path is None and not status.logged_in
        run.assert_not_called()

    def test_an_answer_that_is_no_json_is_a_problem_and_no_verdict_on_the_login(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=completed("", "error: unknown command 'auth'", 1)):
            status = ClaudeCli.auth_status()
        assert not status.logged_in
        assert "exit 1" in status.problem and "unknown command" in status.problem

    def test_a_timeout_is_a_problem(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="claude", timeout=30)):
            assert "timed out" in ClaudeCli.auth_status().problem

    def test_the_callers_binary_and_environment_are_the_ones_used(self):
        with patch.object(ClaudeCli.subprocess, "run", return_value=completed(self.LOGGED_IN)) as run:
            ClaudeCli.auth_status(env={"PATH": "/usr/bin"}, binary="/srv/claude")
        assert run.call_args[0][0][0] == "/srv/claude"
        assert run.call_args[1]["env"] == {"PATH": "/usr/bin"}


class TestUsage:
    ANSWER = {"subscription_type": "pro",
              "rate_limits": {"five_hour": {"utilization": 62, "resets_at": "2026-12-14T14:20:00+00:00"}}}

    @staticmethod
    def stream(*frames):
        return completed("\n".join(["a banner line", *[json.dumps(frame) for frame in frames]]))

    def test_the_answer_is_the_control_responses_inner_dict(self, cli_at):
        frames = ({"type": "system", "subtype": "init"},
                  {"type": "control_response", "response": {"subtype": "success", "request_id": "keep-usage",
                                                            "response": self.ANSWER}})
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(*frames)):
            assert ClaudeCli.usage() == self.ANSWER

    def test_the_request_is_claude_codes_get_usage_control_request_on_stdin(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream()) as run:
            ClaudeCli.usage()
        request = json.loads(run.call_args[1]["input"])
        assert request["type"] == "control_request" and request["request"]["subtype"] == "get_usage"
        assert ClaudeCli.NONESSENTIAL_OFF not in run.call_args[1]["env"]     # the switch would leave it unanswered

    def test_a_refused_request_is_no_answer(self, cli_at):
        refused = {"type": "control_response", "response": {"subtype": "error", "error": "Not logged in"}}
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(refused)):
            assert ClaudeCli.usage() is None

    def test_a_stream_without_the_response_is_no_answer(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream({"type": "system", "subtype": "init"})):
            assert ClaudeCli.usage() is None

    def test_a_cli_that_does_not_answer_in_time_is_no_answer(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="claude", timeout=60)):
            assert ClaudeCli.usage() is None

    def test_no_cli_asks_nothing(self):
        with patch.object(ClaudeCli, "path", return_value=None), patch.object(ClaudeCli.subprocess, "run") as run:
            assert ClaudeCli.usage() is None
        run.assert_not_called()


class TestProve:
    """The one-call proof the installer asks before it writes `cloud_backend: claude_plan`."""

    @staticmethod
    def stream(*frames, returncode=0, stderr=""):
        return completed("\n".join(json.dumps(frame) for frame in frames), stderr, returncode)

    ANSWERED = ({"type": "system", "subtype": "init"},
                {"type": "assistant", "message": {"content": [{"type": "text", "text": "OK"}]}},
                {"type": "result", "subtype": "success", "is_error": False, "result": "OK"})

    def test_an_answered_request_is_the_proof(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(*self.ANSWERED)) as run:
            ClaudeCli.prove()
        command, sent = run.call_args[0][0], run.call_args[1]
        assert command[0] == "/opt/bin/claude" and command[command.index("--model") + 1] == ClaudeCli.PROOF_MODEL
        assert json.loads(sent["input"])["type"] == "user"

    def test_it_runs_on_the_login_and_never_on_a_key(self, cli_at):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-env-47L"}), \
                patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(*self.ANSWERED)) as run:
            ClaudeCli.prove()
        assert "ANTHROPIC_API_KEY" not in run.call_args[1]["env"]

    def test_a_refused_request_fails_with_what_claude_code_said(self, cli_at):
        frames = ({"type": "assistant", "error": "rate_limit",
                   "message": {"content": [{"type": "text", "text": "You've hit your session limit"}]}},
                  {"type": "result", "subtype": "success", "is_error": True, "result": "You've hit your session limit"})
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(*frames)):
            with pytest.raises(ClaudeCli.ProofFailed, match="session limit"):
                ClaudeCli.prove()

    def test_a_result_marked_as_an_error_fails_without_an_error_frame(self, cli_at):
        frames = ({"type": "result", "subtype": "error_during_execution", "is_error": True},)
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(*frames)):
            with pytest.raises(ClaudeCli.ProofFailed, match="error_during_execution"):
                ClaudeCli.prove()

    def test_a_cli_that_ends_without_a_result_fails(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", return_value=self.stream(returncode=1, stderr="Not logged in")):
            with pytest.raises(ClaudeCli.ProofFailed):
                ClaudeCli.prove()

    def test_no_answer_in_time_fails(self, cli_at):
        with patch.object(ClaudeCli.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="claude", timeout=120)):
            with pytest.raises(ClaudeCli.ProofFailed):
                ClaudeCli.prove()

    def test_no_cli_asks_nothing(self):
        with patch.object(ClaudeCli, "path", return_value=None), patch.object(ClaudeCli.subprocess, "run") as run:
            with pytest.raises(ClaudeCli.ProofFailed):
                ClaudeCli.prove()
        run.assert_not_called()
