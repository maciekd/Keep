#!/bin/bash
# Runs speech_engine_trial.py in a venv of its own: the trial needs a newer ElevenLabs SDK than the
# server pins, and the server's venv is brought back to its pins at every restart.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
venv="$here/.venv"

if [ ! -x "$venv/bin/python" ] || [ "$here/requirements.txt" -nt "$venv/installed" ]; then
    echo "Setting up the trial's venv in $venv ..."
    python3.12 -m venv "$venv"
    "$venv/bin/pip" install -q -r "$here/requirements.txt"
    touch "$venv/installed"
fi

cd "$here/../.."
exec "$venv/bin/python" "$here/speech_engine_trial.py" "$@"
