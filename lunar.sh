#!/usr/bin/env bash
# Lunar WebUI launcher (Linux / macOS). The Windows equivalent is RunLunarMaster.bat.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Everything Lunar creates lives inside this folder.
export UV_CACHE_DIR="$ROOT/.runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$ROOT/.runtime/python"
export UV_TOOL_DIR="$ROOT/.runtime/uv-tools"
export UV_TOOL_BIN_DIR="$ROOT/.runtime/uv-tools/bin"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_NO_MODIFY_PATH=1
export TMPDIR="$ROOT/tmp"
export HF_HOME="$ROOT/cache/huggingface"
export TORCH_HOME="$ROOT/cache/torch"
export XDG_CACHE_HOME="$ROOT/cache"

mkdir -p "$ROOT/.runtime" "$ROOT/tmp" "$ROOT/cache"

UV="$ROOT/.runtime/uv/uv"

if [ ! -x "$UV" ]; then
    echo "[Lunar] uv not found - downloading..."
    mkdir -p "$ROOT/.runtime/uv"
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64)   TARGET="x86_64-unknown-linux-gnu" ;;
        Linux-aarch64)  TARGET="aarch64-unknown-linux-gnu" ;;
        Darwin-x86_64)  TARGET="x86_64-apple-darwin" ;;
        Darwin-arm64)   TARGET="aarch64-apple-darwin" ;;
        *) echo "[Lunar] ERROR: unsupported platform $(uname -s)-$(uname -m)"; exit 1 ;;
    esac
    URL="https://github.com/astral-sh/uv/releases/latest/download/uv-${TARGET}.tar.gz"
    curl -L --fail --retry 3 -o "$ROOT/tmp/uv.tar.gz" "$URL"
    tar -xzf "$ROOT/tmp/uv.tar.gz" -C "$ROOT/.runtime/uv" --strip-components=1
    rm -f "$ROOT/tmp/uv.tar.gz"
    chmod +x "$UV"
fi

echo "[Lunar] Syncing environment (first run downloads Python and PyTorch, this takes a while)..."
"$UV" sync

echo "[Lunar] Starting..."
exec "$UV" run --no-sync python launch.py "$@"
