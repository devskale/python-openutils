#!/bin/bash
#
# Deploy the uniioai-proxy: git pull -> uv sync (frozen) -> test gate -> restart.
#
# Provider / extras selection (which optional provider SDKs to install):
#   (no arg)        BASE only — the lean default. Ships the core providers that
#                   need no extra SDK (tu, openai-compat, ollama) plus image
#                   generation (pollinations). Right for a box that only serves
#                   tu; nothing optional is installed, so nothing heavy stays
#                   resident. This is the default so a bare `./deploy.sh` is
#                   always lean and removals stick across redeploys.
#   --base          same as no arg (explicit).
#   --extras A,B,C  base + exactly those extras. Available extras:
#                   anthropic  gemini  mistral  cohere  huggingface  groq  ai21
#   --all-extras    base + every optional provider SDK (opt-in; the old default).
#
# Test gate:
#   (no flag)       the full suite runs here, before the restart.
#   --tested SHA    the suite already passed elsewhere for exactly this commit
#                   (deploy-remote.sh does that): the box checks that it is on
#                   SHA and that the proxy can be imported, then restarts.
#                   amd has 951 MB; the suite took 20 min there (2026-12-23).
#
#   ⚠️ PRODUCTION (amd / uniinfer.skale.dev) MUST use `./deploy.sh --all-extras`.
#   A bare deploy strips the optional SDKs from the venv and breaks those
#   providers live. See AGENTS.md → Deploy.

set -e

export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UNIINFER="$ROOT/packages/uniinfer"
EXTRAS_FLAGS=""
TESTED=""

usage() {
    sed -n '3,26p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --base|--no-extras)
            EXTRAS_FLAGS=""
            ;;
        --all-extras)
            EXTRAS_FLAGS="--all-extras"
            ;;
        --extras)
            if [ -z "${2:-}" ]; then
                echo "--extras needs a comma-separated list (e.g. --extras anthropic,groq)"
                exit 1
            fi
            IFS=',' read -ra _xs <<< "$2"
            for _x in "${_xs[@]}"; do
                [ -n "$_x" ] && EXTRAS_FLAGS="$EXTRAS_FLAGS --extra $_x"
            done
            [ -z "$EXTRAS_FLAGS" ] && { echo "--extras list was empty"; exit 1; }
            shift
            ;;
        --tested)
            [ -n "${2:-}" ] || { echo "--tested needs the commit the suite passed for"; exit 1; }
            TESTED="$2"
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
    shift
done

echo "Extras selection:${EXTRAS_FLAGS:- (base only — lean default)}"

echo "Pulling latest code..."
cd "$ROOT"
# Self-heal: local lockfile drift (an earlier bare `uv sync` rewrites uv.lock)
# blocks `git pull` on the deploy box. Tracked lockfiles are disposable here —
# source of truth is git. Discard drift, then pull. (Retro 2026-11-11: two
# deploy aborts on exactly this.)
git checkout -- packages/*/uv.lock 2>/dev/null || true
git pull

echo "Syncing dependencies..."
cd "$UNIINFER"
# Frozen: install from the committed uv.lock, never mutate it on the server
# (a bare `uv sync` rewrites a stale uv.lock → blocks the next `git pull`).
if ! uv lock --check; then
    echo "❌ uv.lock is stale — pyproject.toml changed without 'uv lock'."
    echo "   Fix: (cd packages/uniinfer && uv lock) then commit+push uv.lock, and re-run."
    exit 1
fi
uv sync --frozen $EXTRAS_FLAGS

# Test gate: der Deploy ist der einzige Trichter, den JEDE Proxy-Änderung
# passieren muss (kein CI im Repo). Rot = Abbruch, Service läuft weiter auf
# altem Code. Vertrag: scripts/lib/uniinfer-deploy-gate.test (Metarepo).
if [ -n "$TESTED" ]; then
    HEAD_SHA="$(git rev-parse HEAD)"
    if [ "$HEAD_SHA" != "$TESTED" ]; then
        echo "❌ Suite passed for $TESTED, but this checkout is on $HEAD_SHA — deploy aborted."
        exit 1
    fi
    echo "Suite passed elsewhere for $TESTED; checking that the proxy starts here..."
    if ! uv run --no-sync python -c "import uniinfer.proxy_app"; then
        echo "❌ Proxy cannot be imported — deploy aborted, service keeps running the previous code."
        exit 1
    fi
else
    echo "Running test gate (suite must be green before restart)..."
    if ! uv run pytest uniinfer/tests/ -q; then
        echo "❌ Tests failed — deploy aborted, service keeps running the previous code."
        exit 1
    fi
fi

# Idempotent: allow the proxy user to trigger the models-refresh oneshot
# (POST /v1/system/update-models delegates to it so the gather runs in the
# refresh service's own cgroup instead of throttling the proxy's MemoryMax —
# issue: uniinfer-update-models-watchdog-kill). Best effort: wheel-only hosts
# without polkit keep the in-process fallback.
echo "Ensuring polkit rule for models-refresh trigger..."
POLKIT_RULE=/etc/polkit-1/rules.d/40-uniinfer-models-refresh.rules
POLKIT_BODY='polkit.addRule(function(action, subject) {
    if (action.id == "org.freedesktop.systemd1.manage-units"
        && subject.user == "'"$USER"'"
        && action.lookup("unit") == "uniioai-models-refresh.service") {
        return polkit.Result.YES;
    }
});'
if sudo test -d /etc/polkit-1/rules.d; then
    if ! sudo test -f "$POLKIT_RULE" || [ "$(sudo cat "$POLKIT_RULE")" != "$POLKIT_BODY" ]; then
        printf '%s\n' "$POLKIT_BODY" | sudo tee "$POLKIT_RULE" >/dev/null
        echo "  installed $POLKIT_RULE"
    else
        echo "  already present"
    fi
else
    echo "  /etc/polkit-1/rules.d missing — skipping (in-process fallback stays active)"
fi

echo "Restarting uniioai-proxy service..."
sudo systemctl restart uniioai-proxy

sleep 3
echo "Checking service status..."
sudo systemctl status uniioai-proxy --no-pager -l | head -5

echo "✅ Update complete!"
