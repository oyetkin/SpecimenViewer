#!/usr/bin/env bash
# Prepares Python on this computer: pyenv -> Python 3.13 -> .venv with the packages in requirements.txt.
# reconstruct.sh and view.sh call it; it does nothing once everything is in place.
# Everything it adds stays in this folder, unless you already have pyenv (then Python goes there)
# or the folder's path has a space in it (then pyenv goes to its usual place, ~/.pyenv).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
READY="$VENV/ready"
STAMP="$(cksum < "$HERE/requirements.txt")"
if [ -f "$READY" ] && [ "$(cat "$READY")" = "$STAMP" ] && "$VENV/bin/python" -c "" 2>/dev/null; then exit 0; fi
say() { printf '\n== %s\n' "$*"; }

apt_packages() {        # offers to install system packages; the password question comes from sudo itself
    local why="$1"; shift
    echo "$why"
    echo "    sudo apt-get update && sudo apt-get install -y $*"
    if command -v apt-get >/dev/null; then
        if [ "$(id -u)" = 0 ]; then apt-get update -qq && apt-get install -y -qq "$@" && return 0; fi
        if [ -t 0 ] && command -v sudo >/dev/null; then
            read -r -p "Run this now? [Y/n] " a
            case "$a" in [Nn]*) ;; *) sudo apt-get update -qq && sudo apt-get install -y -qq "$@" && return 0 ;; esac
        fi
    fi
    echo "Please install them (other systems: the packages of the same name), then run this again."
    exit 1
}

if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' 2>/dev/null; then
    say "1/3 Python 3.13 through pyenv"
    if command -v pyenv >/dev/null; then PYENV="$(command -v pyenv)"
    elif [ -x "$HOME/.pyenv/bin/pyenv" ]; then PYENV="$HOME/.pyenv/bin/pyenv"
    else
        export PYENV_ROOT="$HERE/.pyenv"
        case "$HERE" in *[[:space:]]*) export PYENV_ROOT="$HOME/.pyenv" ;; esac      # Python does not compile in a path with spaces
        PYENV="$PYENV_ROOT/bin/pyenv"
        if [ ! -x "$PYENV" ]; then
            echo "pyenv is not installed: downloading it into $PYENV_ROOT"
            mkdir -p "$PYENV_ROOT"
            curl -fsSL https://github.com/pyenv/pyenv/archive/refs/heads/master.tar.gz | tar xz --strip-components=1 -C "$PYENV_ROOT"
        fi
    fi
    VERSION="$("$PYENV" versions --bare | grep -E '^3\.13\.[0-9]+$' | sort -V | tail -n 1 || true)"
    if [ -z "$VERSION" ]; then
        if [ "$(uname)" = Linux ]; then     # pyenv compiles Python: it needs a compiler and these headers
            OK=1
            command -v cc >/dev/null && command -v make >/dev/null || OK=0
            if [ $OK = 1 ]; then
                for h in zlib.h openssl/ssl.h ffi.h bzlib.h lzma.h sqlite3.h; do
                    echo "#include <$h>" | cc -E - >/dev/null 2>&1 || OK=0
                done
            fi
            [ $OK = 1 ] || apt_packages "pyenv builds Python from source and needs some system packages:" \
                build-essential curl libssl-dev zlib1g-dev libbz2-dev liblzma-dev libffi-dev libsqlite3-dev
        fi
        VERSION="$("$PYENV" install --list | tr -d ' ' | grep -E '^3\.13\.[0-9]+$' | sort -V | tail -n 1)"
        echo "installing Python $VERSION (compiling takes 2 to 10 minutes) ..."
        "$PYENV" install -s "$VERSION"
    fi
    PY="$("$PYENV" prefix "$VERSION")/bin/python"
    rm -rf "$VENV"
    "$PY" -m venv "$VENV"
fi

say "2/3 Blender, PyTorch and the other packages (about 1 GB to download)"
EXTRA=()
# the plain Linux build of PyTorch brings gigabytes of GPU libraries that are not used here
[ "$(uname)" = Linux ] && EXTRA=(--extra-index-url https://download.pytorch.org/whl/cpu)
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check ${EXTRA[@]+"${EXTRA[@]}"} -r "$HERE/requirements.txt"

say "3/3 Checking"
if ! OUT="$("$VENV/bin/python" -c 'import bpy, torch, numba, cv2, skimage, anthropic; print("Blender", bpy.app.version_string, "and PyTorch", torch.__version__, "are ready")' 2>&1)"; then
    case "$OUT" in
        *"cannot open shared object file"*)
            apt_packages "Blender needs some system libraries ($(echo "$OUT" | tail -n 1)):" \
                libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libgomp1
            "$VENV/bin/python" -c 'import bpy, torch, numba, cv2, skimage, anthropic' ;;
        *) echo "$OUT"; exit 1 ;;
    esac
else echo "$OUT" | tail -n 1; fi
printf '%s' "$STAMP" > "$READY"
