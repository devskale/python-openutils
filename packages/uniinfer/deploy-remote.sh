#!/bin/bash
#
# Deploy the uniioai-proxy to a small box: run the suite here for the pushed
# commit, then let the box restart on exactly that commit.
#
#   ./deploy-remote.sh <ssh-host> [deploy.sh options]     e.g. amd --all-extras

set -euo pipefail

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    sed -n '3,6p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
HOST="$1"
shift
cd "$(dirname "${BASH_SOURCE[0]}")"

git fetch -q
SHA="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain --untracked-files=no -- .. )" ]; then
    echo "❌ Uncommitted changes: the suite would not test what gets deployed."
    exit 1
fi
if [ "$SHA" != "$(git rev-parse '@{u}')" ]; then
    echo "❌ HEAD is not the pushed state — push or pull first."
    exit 1
fi

echo "Running the suite for $SHA..."
if ! uv run --frozen pytest uniinfer/tests/ -q; then
    echo "❌ Tests failed — nothing deployed."
    exit 1
fi

ssh "$HOST" "cd code/python-openutils/packages/uniinfer && git pull -q --ff-only && ./deploy.sh $* --tested $SHA"
