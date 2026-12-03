#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" && -x "$HOME/.local/bin/uv" ]]; then UV_BIN="$HOME/.local/bin/uv"; fi
if [[ -z "$UV_BIN" ]]; then echo 'uv is required' >&2; exit 1; fi
EXTRAS=(--extra test)
if [[ "${1:-}" == "--sysid" ]]; then EXTRAS+=(--extra sysid); shift; fi
if [[ $# -ne 0 ]]; then echo 'Usage: setup.sh [--sysid]' >&2; exit 2; fi
"$UV_BIN" sync --frozen --python 3.11 "${EXTRAS[@]}"
