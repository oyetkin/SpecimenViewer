#!/usr/bin/env bash
# ./reconstruct.sh 360image_composite.png output.blend [--ply] [more options, see --help]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$HERE/setup_env.sh"
exec "$HERE/.venv/bin/python" -u "$HERE/blender_model_creator.py" "$@"
