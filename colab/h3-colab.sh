#!/usr/bin/env bash
# Drive the whole Colab side from a terminal, via Google's official Colab CLI.
#
#   ./h3-colab.sh up            # rent a GPU, install H3 + ComfyUI, print URL/token
#   ./h3-colab.sh up --models all
#   ./h3-colab.sh status        # GPU, tunnel URL, CU balance
#   ./h3-colab.sh logs          # tail ComfyUI's log on the VM
#   ./h3-colab.sh down          # release the GPU (it bills until you do)
#
# The CLI is Linux/macOS only -- on Windows run this from WSL, or use the notebook
# route in COLAB.md, which needs no CLI at all.
#
# Two things worth knowing about the CLI: it exits 0 even when a command failed, so
# this script reads what it prints; and a second session with the same name orphans
# the first one, which keeps billing. Hence the existence check before `colab new`.
set -uo pipefail

SESSION="${H3_COLAB_SESSION:-h3}"
GPU="${H3_COLAB_GPU:-G4}"
GPU_FALLBACK="${H3_COLAB_GPU_FALLBACK:-H100}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP="$HERE/h3_colab_setup.py"

die() { echo "error: $*" >&2; exit 1; }
have_cli() {
    command -v colab >/dev/null 2>&1 ||
        die "the Colab CLI is not installed. Run: uv tool install google-colab-cli (or pip install google-colab-cli)"
}

session_exists() {
    colab sessions 2>&1 | grep -qE "(^|[[:space:]])${SESSION}([[:space:]]|$)"
}

ensure_session() {
    if session_exists; then
        echo "reusing the existing session '$SESSION'"
        return
    fi
    echo "renting a $GPU for session '$SESSION'…"
    local out
    out="$(colab new -s "$SESSION" --gpu "$GPU" 2>&1)"
    echo "$out"
    if ! session_exists; then
        echo "$GPU is not available; trying $GPU_FALLBACK…"
        out="$(colab new -s "$SESSION" --gpu "$GPU_FALLBACK" 2>&1)"
        echo "$out"
        session_exists || die "could not get a GPU. 'colab usage' shows your balance; about 3 GPUs can run at once."
    fi
}

# `colab exec -f` sends a file's contents to the remote kernel and forwards no
# arguments, so bake the arguments into a copy of the script.
exec_setup() {
    local tmp
    tmp="$(mktemp "${TMPDIR:-/tmp}/h3-setup-XXXXXX.py")"
    {
        echo "import sys"
        printf 'sys.argv = ["h3_colab_setup.py"'
        for arg in "$@"; do printf ', %s' "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$arg")"; done
        printf ']\n'
        cat "$SETUP"
    } >"$tmp"
    colab exec -s "$SESSION" -f "$tmp"
    local rc=$?
    rm -f "$tmp"
    return $rc
}

cmd_up() {
    have_cli
    [[ -f "$SETUP" ]] || die "missing $SETUP"
    ensure_session
    echo
    exec_setup "$@" | tee /tmp/h3-colab-up.log
    echo
    if grep -q '^READY' /tmp/h3-colab-up.log; then
        local url token
        url="$(grep -m1 '^COMFY_URL=' /tmp/h3-colab-up.log | cut -d= -f2-)"
        token="$(grep -m1 '^COMFY_TOKEN=' /tmp/h3-colab-up.log | cut -d= -f2-)"
        echo "Point the backend at it:"
        echo "  cd backend && ./run.sh      # with these in .env:"
        echo "    COMFY_URL=$url"
        echo "    COMFY_TOKEN=$token"
        echo "  python -m app.tpl2api t2v i2v"
    else
        die "setup did not reach READY. Scroll up for the reason, or run: $0 logs"
    fi
}

cmd_status() {
    have_cli
    colab status -s "$SESSION" 2>&1
    echo
    exec_setup --status
    echo
    colab usage 2>&1
}

cmd_logs() {
    have_cli
    echo '!tail -n 60 /content/h3-logs/comfyui.log' | colab exec -s "$SESSION"
}

cmd_down() {
    have_cli
    exec_setup --stop
    colab stop -s "$SESSION" 2>&1
    echo "released '$SESSION'. Check with: colab sessions"
}

case "${1:-}" in
    up)     shift; cmd_up "$@" ;;
    status) cmd_status ;;
    logs)   cmd_logs ;;
    down|stop) cmd_down ;;
    *) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ; exit 1 ;;
esac
