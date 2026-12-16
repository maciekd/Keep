"""release.sh's last step: the version on GitHub's Releases page, with its tag's note.

The step runs after the push, which no unit test lets the script reach (test_release_sh.py says
why), so `github_release` is lifted out of the script and run in a repository that holds the
tags, with `gh` a function that keeps what it was asked and what it was fed."""
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from .git_sandbox import History, empty_repo, spawn

RELEASE_SH = Path(__file__).resolve().parents[2] / 'scripts' / 'release.sh'
BASH = shutil.which('bash')
NOTE = 'Spoken replies start sooner.\n\n- Charlotte can ask for the garage door\n- A mail shows its sender'


class Published:
    """Three releases — one of an earlier day, two of today — and `github_release` run for the
    newest. `create` and `delete` are the exit statuses gh answers those two calls with."""

    def __init__(self, tmp: Path, create: int = 0, delete: int = 0):
        repo = empty_repo(tmp / 'Keep')
        history = History()
        for n in (1, 2, 3):
            history.commit(datetime(2026, 9, n, 12, tzinfo=timezone.utc), f'feat: edit {n}', {'readme.md': f'edit {n}\n'})
        history.tag('v2026.09.1', 1, 'Release v2026.09.1\n\nAn older note.', when=datetime(2026, 9, 1, 13, tzinfo=timezone.utc))
        history.tag('v2026.09.2', 2, 'Release v2026.09.2\n\nThe morning note.', when=datetime.now(timezone.utc))
        history.tag('v2026.09.3', 3, f'Release v2026.09.3\n\n{NOTE}', when=datetime.now(timezone.utc))
        history.write(repo)

        function = re.search(r'^github_release\(\) \{.*?^\}\n', RELEASE_SH.read_text(), re.S | re.M).group(0)
        calls, fed = tmp / 'calls', tmp / 'fed'
        script = tmp / 'publish.sh'
        script.write_text('set -euo pipefail\n'
                          f'cd "{repo}"\n'
                          'today=$(date +%Y-%m-%d)\n'
                          'gh() {\n'
                          f'  printf "%s\\n" "$*" >> "{calls}"\n'
                          f'  if [ "$2" = create ]; then cat > "{fed}"; return {create}; fi\n'
                          f'  return {delete}\n'
                          '}\n'
                          f'{function}github_release v2026.09.3\n'
                          'echo "the release went on"\n')
        self.result = spawn([BASH, str(script)])
        self.calls = calls.read_text().splitlines() if calls.exists() else []
        self.note = fed.read_text() if fed.exists() else None

    def called(self, verb: str) -> list[str]:
        """The tags gh was asked to `create` or `delete` a release of."""
        return [call.split()[2] for call in self.calls if call.split()[1] == verb]


@pytest.mark.unit
class TestTheReleasesPage:
    def test_the_page_gets_the_tags_note_without_the_line_that_names_the_release(self, tmp_path):
        published = Published(tmp_path)
        assert published.result.returncode == 0, published.result.stderr
        assert published.called('create') == ['v2026.09.3']
        assert published.note.strip() == NOTE

    def test_the_earlier_release_of_today_leaves_the_page_and_no_other(self, tmp_path):
        """The note covers the whole day; the release of an earlier day has a note of its own,
        and the one just published is not taken off again."""
        published = Published(tmp_path)
        assert published.called('delete') == ['v2026.09.2']
        assert 'v2026.09.2' in published.result.stdout

    def test_a_refusal_by_github_leaves_the_release_done_and_says_how_to_publish_it(self, tmp_path):
        published = Published(tmp_path, create=1)
        assert published.result.returncode == 0, published.result.stderr
        assert 'the release went on' in published.result.stdout
        assert published.called('delete') == [], "the morning's release stays while the day's note is not up"
        assert 'gh release create v2026.09.3' in published.result.stderr

    def test_an_earlier_release_that_was_never_on_the_page_is_no_failure_and_is_not_reported_gone(self, tmp_path):
        published = Published(tmp_path, delete=1)
        assert published.result.returncode == 0, published.result.stderr
        assert 'the release went on' in published.result.stdout
        assert 'v2026.09.2' not in published.result.stdout
