#!/usr/bin/env bash
# ./view.sh output.ply   or   ./view.sh output.blend
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$HERE/setup_env.sh"
exec "$HERE/.venv/bin/python" -u "$HERE/view.py" "$@"
