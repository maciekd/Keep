"""SignedRelease on real throwaway repositories: a bare origin whose `release` tip carries a
tag signed (or not) by a throwaway ed25519 key, and an install's clone one release behind. The
install trusts the keys in its own res/release_signers — the maintainer's — and nothing a
fetched release brings, so a push to `release` signed by anyone else never moves it.

Nothing is signed while the tests run: the history is the same commits every time, so the two
keys' lines and the tags they signed are kept in `data/signed_release/` (`sign_again` makes
them anew) — a `git tag -s` and its `ssh-keygen` per test is more than the budget has."""
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from common import SignedRelease as module
from common.SignedRelease import SignedRelease

from ..git_sandbox import History, check_out, empty_repo, git, git_dir, signing_key, spawn, write_tag

SIGNERS = 'res/release_signers'
DATA = Path(__file__).parents[1] / 'data' / 'signed_release'
TAG = 'v2026.10.2'
PUSHED_AT = datetime(2026, 10, 2, 12, tzinfo=timezone.utc)


def signer(name: str) -> str:
    """The line `res/release_signers` lists a throwaway key with."""
    return (DATA / f'{name}.pub').read_text()


class Install:
    """Commit 1 is the release the install runs, commit 2 the one pushed to origin's `release`
    since — or, when `current`, the one the install runs already; `tag` puts the v-tag on
    commit 2 in origin."""

    def __init__(self, tmp_path: Path, next_signers: str | None = None, on: str = 'release',
                 current: bool = False):
        maintainer = signer('maintainer')
        self.listed = next_signers is not None
        history = History()
        history.commit(datetime(2026, 10, 1, 12, tzinfo=timezone.utc), 'feat: one',
                       {'readme.md': 'Keep 1\n', SIGNERS: maintainer})
        history.branch('release', 1)
        self.origin = empty_repo(tmp_path / 'origin.git', bare=True)
        self.clone = empty_repo(tmp_path / 'install', origin=self.origin)
        if not current:
            self.running = history.write(self.clone)[0]
        history.commit(PUSHED_AT, 'feat: two',
                       {'readme.md': 'Keep 2\n', SIGNERS: next_signers or maintainer})
        history.branch('release', 2)
        self.pushed = history.write(self.origin)[1]
        if current:
            self.running = history.write(self.clone)[1]
        (self.clone / '.git' / 'HEAD').write_text(f'ref: refs/heads/{on}\n')
        check_out(self.clone, self.running)

    def signed_tag(self, key: str) -> Path:
        """The file of the tag the named key signed on this history's tip."""
        return DATA / (f'{key}_listed.tag' if self.listed else f'{key}.tag')

    def tag(self, key: str | None):
        """The release tag on origin's tip: the one the named throwaway key signed, or plain annotated."""
        if key is None:
            text = (f'object {self.pushed}\ntype commit\ntag {TAG}\n'
                    f'tagger Marcus <m@mlab.test> {int(PUSHED_AT.timestamp())} +0000\n\nRelease {TAG}\n')
        else:
            text = self.signed_tag(key).read_text()
            assert text.split()[1] == self.pushed, 'the history changed: run sign_again() of this module'
        write_tag(self.origin, TAG, text)

    def head(self) -> str:
        """The commit the checked-out branch is at, read off its ref file: nothing here packs
        refs or detaches HEAD, and a git process to ask costs what the budget does not have."""
        return (self.clone / '.git' / 'refs' / 'heads' / self.branch()).read_text().strip()

    def branch(self) -> str:
        return (self.clone / '.git' / 'HEAD').read_text().strip().removeprefix('ref: refs/heads/')


def _spawned(command: list, cwd: Path, timeout: int, **_) -> subprocess.CompletedProcess:
    """The module's `subprocess.run`, through the sandbox's `spawn`: the same git in the same
    directory (`-C` for the `cwd`), but posix_spawned — a `cwd` makes Python fork the worker
    instead, and forking one with the tree imported costs more than the git it starts."""
    return spawn([command[0], '-C', str(cwd), *command[1:]], timeout=timeout)


@pytest.fixture
def install(tmp_path, monkeypatch):
    """The install's clone is the repository SignedRelease works on, its git the sandbox's (no
    user or system config, the cast's identity)."""
    def make(**kwargs) -> Install:
        made = Install(tmp_path, **kwargs)
        monkeypatch.setattr(module, 'REPO_DIR', made.clone)
        monkeypatch.setattr(module, 'SIGNERS_FILE', made.clone / SIGNERS)
        return made
    monkeypatch.setattr(module, 'subprocess', SimpleNamespace(run=_spawned))
    return make


class TestVerifiedRelease:
    def test_a_tip_signed_by_a_listed_key_fast_forwards_the_install(self, install):
        repo = install()
        repo.tag('maintainer')
        failure, output = SignedRelease.update('release')
        assert failure == ''
        assert repo.head() == repo.pushed
        assert TAG in output

    def test_an_install_already_at_the_signed_tip_reports_it_is_up_to_date(self, install):
        repo = install(current=True)
        repo.tag('maintainer')
        assert SignedRelease.update('release') == ('', 'Already up to date.'), \
            "pull_and_restart reads this phrase to tell 'no new changes'"

    def test_an_install_on_master_is_switched_to_release_and_brought_to_the_signed_tip(self, install):
        repo = install(on='master')
        repo.tag('maintainer')
        failure, _ = SignedRelease.update('master')
        assert failure == ''
        assert repo.branch() == 'release'
        assert repo.head() == repo.pushed


class TestRefusedRelease:
    def test_an_unsigned_tip_is_refused_and_the_install_stays_where_it_is(self, install):
        repo = install()
        repo.tag(None)
        failure, _ = SignedRelease.update('release')
        assert failure
        assert repo.head() == repo.running

    def test_a_tip_with_no_version_tag_at_all_is_refused(self, install):
        repo = install()
        failure, _ = SignedRelease.update('release')
        assert failure
        assert repo.head() == repo.running

    def test_a_tip_signed_by_a_key_the_install_does_not_list_is_refused(self, install):
        repo = install()
        repo.tag('stranger')
        failure, _ = SignedRelease.update('release')
        assert failure
        assert repo.head() == repo.running

    def test_a_release_that_lists_its_own_signing_key_is_still_refused(self, install):
        """The signers file that counts is the running code's: a release cannot vouch for itself."""
        repo = install(next_signers=signer('stranger'))
        repo.tag('stranger')
        failure, _ = SignedRelease.update('release')
        assert failure
        assert repo.head() == repo.running
        assert (repo.clone / SIGNERS).read_text() == signer('maintainer')

    def test_a_refused_release_never_switches_an_install_off_its_branch(self, install):
        repo = install(on='master')
        repo.tag('stranger')
        failure, _ = SignedRelease.update('master')
        assert failure
        assert repo.branch() == 'master'

    def test_without_a_signers_file_nothing_is_fetched_or_moved(self, install, monkeypatch):
        repo = install()
        repo.tag('maintainer')
        monkeypatch.setattr(module, 'SIGNERS_FILE', repo.clone / 'res' / 'missing')
        failure, _ = SignedRelease.update('release')
        assert failure
        assert repo.head() == repo.running
        assert git(repo.clone, 'rev-parse', '--verify', '-q', 'origin/release', check=False) == ''


class TestFetchAlone:
    """`fetch` is what a PR trial takes the night's release in through: verified, and nothing moved."""

    def test_a_verified_release_is_named_with_its_tag_and_the_checkout_stays_where_it_is(self, install):
        repo = install(on='master')
        repo.tag('maintainer')
        failure, commit, tag = SignedRelease.fetch()
        assert (failure, commit, tag) == ('', repo.pushed, TAG)
        assert repo.head() == repo.running and repo.branch() == 'master'

    @pytest.mark.parametrize('signer', [None, 'stranger'], ids=['unsigned', 'signed by a stranger'])
    def test_a_release_that_does_not_verify_names_no_commit_to_merge(self, install, signer):
        repo = install()
        repo.tag(signer)
        failure, commit, tag = SignedRelease.fetch()
        assert failure and (commit, tag) == ('', '')
        assert repo.head() == repo.running


def sign_again():
    """Two new throwaway keys and the tags they sign, into `data/signed_release/` — after a change
    to the history `Install` writes: `PYTHONPATH=src python -c "from tests.unit.common.test_signed_release import
    sign_again; sign_again()"` in the root. The private keys are left in the temp folder and
    never kept."""
    import tempfile
    DATA.mkdir(exist_ok=True)
    signing_key.cache_clear()
    for name in ('maintainer', 'stranger'):
        (DATA / f'{name}.pub').write_text(signing_key(name)[1])
    for name, kwargs in (('maintainer', {}), ('stranger', {}), ('stranger', {'next_signers': signer('stranger')})):
        repo = Install(Path(tempfile.mkdtemp(prefix='keep-sign-again-')), **kwargs)
        git(repo.origin, '-c', 'gpg.format=ssh', '-c', f'user.signingkey={signing_key(name)[0]}',
            'tag', '-s', TAG, '-m', f'Release {TAG}', repo.pushed)
        loose = git_dir(repo.origin) / 'refs' / 'tags' / TAG
        repo.signed_tag(name).write_text(git(repo.origin, 'cat-file', 'tag', loose.read_text().strip()) + '\n')
