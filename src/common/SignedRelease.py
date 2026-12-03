"""Moves an install to the newest release only when that release's tag is signed by a key in `res/release_signers`.

GitHub is only the delivery route: anyone holding a token that can push `release` (a stolen
login, a collaborator's machine, an agent running as the maintainer) can put a commit there,
but only the maintainer's signing key can sign the tag release.sh puts on it. The tip of
`origin/release` must carry a `v*` tag whose signature `git verify-tag` accepts against the
signers file of the code that is running now — read from the working tree before anything
is checked out, so a release cannot bring the key it is checked with. A tip without such a
tag is refused and the checkout stays where it is.

The signing key changes by rotation: one release adds the new key's line to the signers file,
signed with a key listed already, and a later one may drop the old line. An install that was
off while that happened finds a tip signed with a key its file does not list; it then follows
the releases it missed, oldest first (`_verified_through_missed`), so trust still only ever
moves along signatures a trusted key made. Which algorithms a key may be of is the file's to
say (its header) — the code verifies whatever `ssh-keygen` does, so a post-quantum key
(ML-DSA) is one more line there once OpenSSH and git can sign with one.

Only the `release` branch is verified: the development machine follows master, and a PR
trial runs a branch whose author was checked when it started — the release a trial takes in
overnight is verified here like any other (`fetch`)."""
import subprocess
import tempfile
from pathlib import Path

from common.Paths import REPO_DIR, RES_DIR
from common.logging import info, error, trace

SIGNERS_FILE = RES_DIR / "release_signers"
RELEASE_BRANCH = "release"
REMOTE_REF = f"origin/{RELEASE_BRANCH}"
GIT_TIMEOUT = 120


def _git(*args: str, timeout: int = GIT_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, timeout=timeout)


class SignedRelease:

    @staticmethod
    def fetch() -> tuple[str, str, str]:
        """Fetch `release` and verify the tag on its tip, moving nothing. Returns (failure,
        commit, tag): *failure* is "" when *commit* is the newest release and *tag* its
        verified tag."""
        if not SIGNERS_FILE.exists():
            error(f"SignedRelease: {SIGNERS_FILE} is missing, no release can be verified")
            return f"No release can be verified: {SIGNERS_FILE.name} is missing.", "", ""
        signers = str(SIGNERS_FILE.resolve())

        fetch = _git("fetch", "--force", "--tags", "origin", RELEASE_BRANCH)
        if fetch.returncode != 0:
            error(f"SignedRelease: git fetch failed: {fetch.stderr.strip()}")
            return f"Git fetch failed: {fetch.stderr.strip()}", "", ""

        commit = _git("rev-parse", f"{REMOTE_REF}^{{commit}}").stdout.strip()
        if not commit:
            error(f"SignedRelease: {REMOTE_REF} cannot be resolved after the fetch")
            return f"{REMOTE_REF} cannot be resolved.", "", ""
        tag = SignedRelease._verified_tag(commit, signers)
        if not tag:
            return (f"The newest release ({commit[:8]}) carries no tag signed by a key in "
                    f"{SIGNERS_FILE.name} — not updating, the checkout stays where it is."), "", ""
        return "", commit, tag

    @staticmethod
    def update(current_branch: str) -> tuple[str, str]:
        """Fetch `release`, verify the tag on its tip, check the branch out when the checkout is
        on another one and fast-forward it to the verified commit. Returns (failure, output) as
        a pull does: *failure* is "" when the checkout is at the verified release, *output* says
        "Already up to date." when nothing moved."""
        failure, commit, tag = SignedRelease.fetch()
        if failure:
            return failure, ""

        if current_branch != RELEASE_BRANCH:
            info(f"SignedRelease: on {current_branch}, switching to {RELEASE_BRANCH}")
            checkout = _git("checkout", RELEASE_BRANCH)
            if checkout.returncode != 0:
                error(f"SignedRelease: git checkout {RELEASE_BRANCH} failed: {checkout.stderr.strip()}")
                return (f"Could not switch to {RELEASE_BRANCH}: {checkout.stderr.strip()} — "
                        f"still on {current_branch}."), ""

        head = _git("rev-parse", "HEAD").stdout.strip()
        if head == commit:
            info(f"SignedRelease: already at {tag} ({commit[:8]})")
            return "", "Already up to date."
        merge = _git("merge", "--ff-only", commit)
        if merge.returncode != 0:
            error(f"SignedRelease: fast-forward to {tag} failed: {merge.stderr.strip()}")
            return f"Could not move to {tag}: {merge.stderr.strip()}", ""
        info(f"SignedRelease: moved {head[:8]} → {commit[:8]}, {tag} with a verified signature")
        return "", f"Updated {head[:8]}..{commit[:8]} to {tag} (signature verified)."

    @staticmethod
    def _verified_tag(commit: str, signers: str) -> str:
        """The `v*` tag on *commit* whose signature verifies against *signers* — or against the
        signers the releases this install missed hand on; "" when none does."""
        tags = _git("tag", "--points-at", commit, "--list", "v*").stdout.split()
        if not tags:
            error(f"SignedRelease: the tip of {REMOTE_REF} ({commit[:8]}) carries no v* tag")
            return ""
        for tag in tags:
            failure = SignedRelease._verify(tag, signers)
            if not failure:
                return tag
            error(f"SignedRelease: {tag} on {commit[:8]} failed verification: {failure}")
        return SignedRelease._verified_through_missed(commit, tags)

    @staticmethod
    def _verify(tag: str, signers: str) -> str:
        """Why *tag* does not verify against *signers*; "" when it does."""
        result = _git("-c", f"gpg.ssh.allowedSignersFile={signers}", "verify-tag", tag)
        if result.returncode == 0:
            trace(f"SignedRelease: {tag} verified — {result.stderr.strip()}")
            return ""
        return result.stderr.strip() or "no signature"

    @staticmethod
    def _verified_through_missed(commit: str, tags: list[str]) -> str:
        """The tag of *tags* (the ones on *commit*) that verifies once the releases between
        HEAD and *commit* are followed, oldest first: each that verifies against the signers
        trusted so far hands on the signers file it carries — what this install would trust
        had it updated to it. A release nothing trusted has signed hands on nothing."""
        order = {c: i for i, c in enumerate(
            _git("rev-list", "--topo-order", "--reverse", f"HEAD..{commit}").stdout.split())}
        missed = []
        refs = _git("for-each-ref", "--format=%(refname:short) %(*objectname)", "refs/tags/v*").stdout
        for line in refs.splitlines():
            tag, _, tagged = line.partition(" ")
            if tagged != commit and tagged in order:
                missed.append((order[tagged], tag, tagged))
        if not missed:
            trace(f"SignedRelease: no release between HEAD and {commit[:8]} to follow")
            return ""

        path = SIGNERS_FILE.relative_to(REPO_DIR).as_posix()
        with tempfile.TemporaryDirectory() as folder:
            trusted = Path(folder) / SIGNERS_FILE.name
            trusted.write_text(SIGNERS_FILE.read_text())
            followed = []
            for _, tag, tagged in sorted(missed):
                if SignedRelease._verify(tag, str(trusted)):
                    continue
                carried = _git("show", f"{tagged}:{path}")
                if carried.returncode != 0:
                    error(f"SignedRelease: {tag} verifies but carries no {path}: {carried.stderr.strip()}")
                    continue
                trusted.write_text(carried.stdout)
                followed.append(tag)
            if not followed:
                info(f"SignedRelease: none of the {len(missed)} missed release(s) verifies, no signers to follow")
                return ""
            for tag in tags:
                failure = SignedRelease._verify(tag, str(trusted))
                if not failure:
                    info(f"SignedRelease: {tag} verified with the signers handed on by {', '.join(followed)}")
                    return tag
                error(f"SignedRelease: {tag} fails also with the signers of {followed[-1]}: {failure}")
        return ""
