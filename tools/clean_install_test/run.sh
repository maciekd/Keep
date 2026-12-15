#!/bin/bash
# Installs Keep on a clean Mac: a fresh macOS VM on this machine or on another, made from a golden
# image for every run, with the installer run in it as a new user would run it. For whoever changes
# install.sh or src/common/install — the unit tests run them over fakes, this runs them for real.
#
#   tools/clean_install_test/run.sh [options] [KEY=VALUE ...]
#
# KEY=VALUE are the installer's own variables (the top of install.sh): KEEP_AI=local,
# ANTHROPIC_API_KEY=..., KEEP_NO_START=1, KEEP_ROLE=imessage_satellite ...
# KEEP_AI=claude_plan and KEEP_AI=chatgpt_plan need a person: Claude Code's login asks at the
# terminal, and a ChatGPT sign-in waits for a code to be entered at OpenAI's page. Run them without
# --unattended (KEEP_AI=openai with OPENAI_API_KEY=... runs unattended, as an Anthropic key does).
# KEEP_NO_TELEMETRY=1 is set for you, so a test sends no install events; KEEP_NO_TELEMETRY= (empty)
# turns that off.
#
#   --local               the VMs run on this Mac: nothing goes over ssh
#   --host <ssh host>     the machine the VMs run on (default: $KEEP_TEST_HOST, where `local` is
#                         this Mac). Either way an Apple Silicon Mac with tart
#                         (brew install openai/tools/tart) and room: a run takes the memory it is
#                         given and up to its disk size.
#   --worktree            install this checkout as it stands, uncommitted changes included (default)
#   --branch <name>       install a branch from GitHub instead, as the readme's command would
#   --macos <name>        the guest's macOS: sequoia (15, default), tahoe (26) — an image of
#                         github.com/cirruslabs/macos-image-templates, `macos-<name>-vanilla`
#   --memory <GB>         the guest's memory (default 32); --disk <GB> (120); --cpus <n> (8)
#   --unattended          nobody at the keyboard: sudo asks for no password in the guest, so give
#                         every answer as a variable. Without it the run is yours to type into —
#                         the installer's questions, and the password (admin) where sudo asks.
#   --keep always|failure|never   when the VM is left running for a look (default: failure)
#   --model full|seeded|partial   the local model (KEEP_AI=local): downloaded in full by the
#                         installer (default, 18 GB), put into the guest beforehand so nothing is
#                         downloaded (seeded), or all but its smallest weight file, which the
#                         installer then downloads — its bar and its resuming are seen (partial).
#                         The last two need `save-model <vm>` once, on a VM that has the model.
#
#   tools/clean_install_test/run.sh list | shell <vm> | delete <vm>|all | golden
#   tools/clean_install_test/run.sh again <vm>     the installer once more in a VM that was kept
#   tools/clean_install_test/run.sh save-model <vm>   keeps a VM's downloaded model on the host
#   tools/clean_install_test/run.sh fresh [--screen]  a clean Mac with nothing run in it, and what
#                         to paste into its Terminal: the install done by hand over screen sharing,
#                         where the system's consent dialogs show. --screen opens it right away.
#   tools/clean_install_test/run.sh screen <vm>    screen sharing with a VM (user admin, password admin)
#
# What a run leaves here: log/clean_install/<vm>/ with screen.log (what the user saw), install.log,
# config.yaml without its secrets and machine.txt (Homebrew, oMLX, its settings and log).
#
# A VM has the host's GPU through a virtual device; whether a local model runs on it is the
# guest's affair, and a run that reaches the model's first answer is what shows it.
set -euo pipefail
cd "$(dirname "$0")/../.."

HOST="${KEEP_TEST_HOST:-}"
SOURCE=worktree
MACOS=sequoia; MEMORY_GB=32; DISK_GB=120; CPUS=8; KEEP_VM=failure; UNATTENDED=0; MODEL=full; SCREEN=0
REMOTE_DIR=keep-install-tests
VARS=()
COMMAND=run

die() { printf 'clean-install test: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST=$2; shift 2 ;;
    --local) HOST=local; shift ;;
    --worktree) SOURCE=worktree; shift ;;
    --branch) SOURCE="branch:$2"; shift 2 ;;
    --macos) MACOS=$2; shift 2 ;;
    --memory) MEMORY_GB=$2; shift 2 ;;
    --disk) DISK_GB=$2; shift 2 ;;
    --cpus) CPUS=$2; shift 2 ;;
    --keep) KEEP_VM=$2; shift 2 ;;
    --unattended) UNATTENDED=1; shift ;;
    --model) MODEL=$2; shift 2 ;;
    --screen) SCREEN=1; shift ;;
    -h|--help) sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    list|golden|fresh) COMMAND=$1; shift ;;
    shell|delete|again|save-model|screen) COMMAND="$1 ${2:?$1 needs a VM}"; shift 2 ;;
    *=*) VARS+=("$1"); shift ;;
    *) die "unknown argument '$1' (--help)" ;;
  esac
done
[ -n "$HOST" ] || die "say where the VMs run: --local for this Mac, --host <ssh host>, or KEEP_TEST_HOST in the environment"

# The host is reached through these three alone: a command line run in its home folder, files put
# into its folder of the tests, and a run's files brought back. On this Mac none of them is ssh.
TTY_FLAG=-t; [ -t 0 ] || TTY_FLAG=-T      # without a terminal here there is none to pass on
on_host() {
  if [ "$HOST" = local ]; then (cd "$HOME" && bash -c "$1"); else ssh "$TTY_FLAG" "$HOST" "$1"; fi
}
send() {
  if [ "$HOST" != local ]; then scp -q "$@" "$HOST:$REMOTE_DIR/"; return; fi
  # Each file is put in place whole, under a new inode: a run going on here keeps reading the
  # host.sh it started with while a second command (list, screen) brings its own.
  local file name
  for file in "$@"; do
    name=$(basename "$file")
    cp "$file" "$HOME/$REMOTE_DIR/.$name.$$" && mv -f "$HOME/$REMOTE_DIR/.$name.$$" "$HOME/$REMOTE_DIR/$name"
  done
}
bring() {   # bring <folder under the host's> <folder here>
  if [ "$HOST" = local ]; then cp "$HOME/$REMOTE_DIR/$1"/* "$2/"; else scp -q "$HOST:$REMOTE_DIR/$1/*" "$2/"; fi
}
if [ "$HOST" = local ]; then where="this Mac"; else where=$HOST; fi

on_host "mkdir -p $REMOTE_DIR" </dev/null
send tools/clean_install_test/host.sh tools/clean_install_test/free_disk.py
remote() { on_host "cd $REMOTE_DIR && chmod +x host.sh && $*"; }

# fetch <vm>: what the run left on the host, into log/clean_install/<vm>/ here.
fetch() {
  [ -n "$1" ] || return 0
  mkdir -p "log/clean_install/$1"
  bring "runs/$1" "log/clean_install/$1" 2>/dev/null || true
  echo "What the run left: log/clean_install/$1/"
}

# screen <vm>: the guest's own screen sharing — on this Mac at the guest's address, else through a
# tunnel over the host (the guest's address is the host's alone). The port is the guest address's
# last number over 5900.
screen() {
  local ip port
  ip=$(remote "./host.sh ip $1" </dev/null | tr -d '\r')
  [ -n "$ip" ] || die "no address for $1: is it running? (list)"
  if [ "$HOST" = local ]; then
    echo "Screen sharing with $1: vnc://$ip   (user admin, password admin)"
    open "vnc://admin@$ip"
    return
  fi
  port=$((5900 + ${ip##*.}))
  ssh -f -N -o ExitOnForwardFailure=yes -L "$port:$ip:5900" "$HOST" 2>/dev/null || true    # a tunnel left from before serves too
  echo "Screen sharing with $1: vnc://localhost:$port   (user admin, password admin)"
  open "vnc://admin@localhost:$port"
}

# The line a person pastes into the guest's Terminal: the readme's command, for this branch.
install_line() {
  local branch
  case "$SOURCE" in branch:*) branch=${SOURCE#branch:} ;; *) branch=$(git symbolic-ref --short HEAD) ;; esac
  if [ "$branch" = release ]; then
    echo "curl -fsSL https://raw.githubusercontent.com/maciekd/Keep/release/install.sh | bash"
  else
    echo "curl -fsSL https://raw.githubusercontent.com/maciekd/Keep/$branch/install.sh | KEEP_BRANCH=$branch bash"
  fi
}

case "$COMMAND" in
  run) ;;
  screen\ *) screen "${COMMAND#screen }"; exit ;;
  fresh)
    out=$(mktemp)
    remote "MACOS=$MACOS MEMORY_GB=$MEMORY_GB DISK_GB=$DISK_GB CPUS=$CPUS MODEL=$MODEL ./host.sh fresh" | tee "$out"
    vm=$(sed -n 's/^READY vm=\([^ ]*\) .*/\1/p' "$out" | tr -d '\r' | tail -n 1)
    rm -f "$out"
    [ -n "$vm" ] || die "the VM did not come up"
    printf '\nIn its Terminal (what is pushed to GitHub is what installs, not this checkout):\n\n  %s\n\n' "$(install_line)"
    echo "Screen sharing:  tools/clean_install_test/run.sh screen $vm"
    echo "When done:       tools/clean_install_test/run.sh delete $vm"
    if [ "$SCREEN" = 1 ]; then screen "$vm"; fi
    exit ;;
  *)
    status=0
    # shellcheck disable=SC2086
    remote "MACOS=$MACOS ./host.sh $COMMAND" || status=$?
    case "$COMMAND" in again\ *) fetch "${COMMAND#again }" ;; esac
    exit "$status" ;;
esac

# The checkout as it stands, as a repository the installer can clone: a commit of the working tree
# (the tracked and the untracked files, never the ignored ones — config.yaml, the logs — and never
# a copy somebody made of config.yaml, whatever it is called: it holds the install's secrets) made
# in a throwaway clone, so this checkout's index, branches and stash are not touched.
bundle_worktree() {
  local work index tree commit
  work=$(mktemp -d)
  index="$work/index"
  cp "$(git rev-parse --git-path index)" "$index"
  GIT_INDEX_FILE="$index" git add -A
  GIT_INDEX_FILE="$index" git rm -q --cached --ignore-unmatch -- ':(top,glob)config.yaml*' ':(top,glob)config.yml*'
  tree=$(GIT_INDEX_FILE="$index" git write-tree)
  commit=$(git commit-tree "$tree" -p HEAD -m "The working tree, for a clean-install test")
  git clone -q --shared --no-checkout . "$work/repo"
  git -C "$work/repo" update-ref refs/heads/keep-test "$commit"
  git -C "$work/repo" bundle create -q "$work/keep-src.bundle" keep-test
  cp install.sh "$work/keep-src.install.sh"
  send "$work/keep-src.bundle" "$work/keep-src.install.sh"
  rm -rf "$work"
}

if [ "$SOURCE" = worktree ]; then
  echo "Sending this checkout ($(git rev-parse --short HEAD) and its uncommitted changes) to $where..."
  bundle_worktree
  SOURCE="bundle:\$HOME/$REMOTE_DIR/keep-src.bundle"
fi

quoted=""
for pair in ${VARS[@]+"${VARS[@]}"}; do quoted+=" $(printf '%q' "$pair")"; done
screen=$(mktemp)
status=0
remote "MACOS=$MACOS MEMORY_GB=$MEMORY_GB DISK_GB=$DISK_GB CPUS=$CPUS KEEP_VM=$KEEP_VM UNATTENDED=$UNATTENDED MODEL=$MODEL SOURCE=$SOURCE ./host.sh run$quoted" \
  | tee "$screen" || status=${PIPESTATUS[0]}

vm=$(sed -n 's/^RESULT .* vm=\([^ ]*\) .*/\1/p' "$screen" | tr -d '\r' | tail -n 1)
rm -f "$screen"
fetch "$vm"
exit "$status"
