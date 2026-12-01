#!/bin/bash
# Install (or update) YuJa Offline for the current user. Safe to run again.
# Needs only an internet connection: no Homebrew, Xcode, git or admin password.
set -euo pipefail

# An Apple Silicon Mac in a Rosetta (Intel) Terminal: install natively, or transcription is lost.
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ]; then
  exec arch -arm64 /bin/bash "$0" "$@"
fi
cd "$(dirname "$0")"

echo "Installing YuJa Offline…"
ORIGINAL_PATH="$PATH"
BIN="$HOME/.local/bin"
TOOLS="$HOME/Library/Application Support/yuja-offline/uv"
UV="$TOOLS/uv"

if [ ! -x "$UV" ]; then  # a private uv, so an existing (e.g. Intel Homebrew) one is never used
  echo "• Getting uv, the Python installer from astral.sh…"
  mkdir -p "$TOOLS"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS" UV_NO_MODIFY_PATH=1 \
    INSTALLER_NO_MODIFY_PATH=1 sh >/dev/null
fi

echo "• Installing the yuja command (first time: a few minutes)…"
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
# Pin exactly the versions that were tested (uv tool install otherwise ignores uv.lock).
"$UV" export --frozen --no-hashes --no-dev --no-emit-project -o "$CONSTRAINTS" >/dev/null 2>&1 || : >"$CONSTRAINTS"
UV_TOOL_BIN_DIR="$BIN" "$UV" tool install --force --reinstall --python 3.12 --managed-python \
  --constraints "$CONSTRAINTS" --quiet .

# Make `yuja` available in every new Terminal window.
case ":$ORIGINAL_PATH:" in
  *":$BIN:"*) ;;
  *) PATH="$ORIGINAL_PATH" UV_TOOL_BIN_DIR="$BIN" "$UV" tool update-shell >/dev/null 2>&1 \
       || echo "export PATH=\"$BIN:\$PATH\"" >>"$HOME/.zshrc" ;;
esac

# A double-clickable launcher on the Desktop (made here, so macOS doesn't block it).
LAUNCHER="$HOME/Desktop/YuJa Offline.command"
if [ -d "$HOME/Desktop" ]; then
  printf '#!/bin/bash\n"$HOME/.local/bin/yuja"\necho\nread -n 1 -s -r -p "Press any key to close this window."\n' \
    >"$LAUNCHER"
  chmod +x "$LAUNCHER"
fi

echo
"$BIN/yuja" doctor || true
echo
echo "Done! Double-click “YuJa Offline” on your Desktop, or open Terminal and type:  yuja"
