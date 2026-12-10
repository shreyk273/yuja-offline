#!/bin/bash
# Install (or update) YuJa Offline for the current user. Safe to run again.
# Needs only an internet connection: no Homebrew, Xcode, git or admin password.
set -euo pipefail

if [ "$(uname -s)" != Darwin ]; then
  echo "This installer is for macOS. On Linux, see the README (uv sync, then uv run yuja)."
  exit 1
fi

fail() {
  echo
  echo "✗ Installation didn't finish: $1"
  echo "  Check your internet connection and run it again. Anything already installed still works."
  exit 1
}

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
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

if [ ! -x "$UV" ]; then  # a private uv: never touches (or depends on) one you may already have
  echo "• Getting uv, the Python installer from astral.sh…"
  mkdir -p "$TOOLS"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS" sh >/dev/null 2>&1 \
    || fail "couldn't download uv from astral.sh"
  [ -x "$UV" ] || fail "uv didn't install correctly"
fi

echo "• Downloading the components (first time: a few minutes)…"
# Pin exactly the versions that were tested (uv tool install otherwise ignores uv.lock).
if ! "$UV" export --frozen --no-hashes --no-dev --no-emit-project -o "$STAGE/constraints.txt" >/dev/null 2>&1; then
  echo "  (couldn't read the tested version list; using the newest compatible versions)"
  : >"$STAGE/constraints.txt"
fi
INSTALL=(tool install --python 3.12 --managed-python --constraints "$STAGE/constraints.txt" --quiet .)
# 1) Into a throw-away copy first: an interrupted download leaves the current install untouched.
UV_TOOL_DIR="$STAGE/tools" UV_TOOL_BIN_DIR="$STAGE/bin" "$UV" "${INSTALL[@]}" \
  || fail "couldn't download everything that's needed"
# 2) Swap in the new version, using only what was just downloaded.
echo "• Installing…"
UV_TOOL_BIN_DIR="$BIN" "$UV" "${INSTALL[@]}" --force --reinstall --offline || fail "couldn't install the yuja command"

# Make `yuja` available in every new Terminal window.
case ":$ORIGINAL_PATH:" in
  *":$BIN:"*) ;;
  *) PATH="$ORIGINAL_PATH" UV_TOOL_BIN_DIR="$BIN" "$UV" tool update-shell >/dev/null 2>&1 \
       || echo "export PATH=\"$BIN:\$PATH\"" >>"$HOME/.zshrc" ;;
esac

# A double-clickable launcher on the Desktop (made here, so macOS doesn't block it).
LAUNCHER="$HOME/Desktop/YuJa Offline.command"
WHERE="open Terminal and type:  yuja"
if [ -d "$HOME/Desktop" ] && printf '#!/bin/bash\n"$HOME/.local/bin/yuja"\necho\nread -n 1 -s -r -p "Press any key to close this window."\n' >"$LAUNCHER" 2>/dev/null; then
  chmod +x "$LAUNCHER"
  WHERE="double-click “YuJa Offline” on your Desktop, or $WHERE"
fi

echo
"$BIN/yuja" doctor || true
echo
echo "Done! To start, $WHERE"
