#!/bin/bash
# Remove YuJa Offline from this Mac. Your downloaded lectures (Movies/YuJa) are never touched.
set -u

if [ "$(uname -s)" != Darwin ]; then
  echo "This uninstaller is for macOS. On Linux, delete the cloned folder and ~/.local/share/yuja-offline."
  exit 1
fi
APP="$HOME/Library/Application Support/yuja-offline"
UV="$APP/uv/uv"
[ -x "$UV" ] || UV="$(command -v uv || true)"
[ -n "$UV" ] && "$UV" tool uninstall yuja-offline >/dev/null 2>&1
rm -f "$HOME/Desktop/YuJa Offline.command" "$HOME/Library/Logs/yuja-offline.log"*
read -r -p "Also delete the speech models it downloaded (4-8 GB)? [y/N] " answer
if [ "${answer:-n}" = y ] || [ "${answer:-n}" = Y ]; then
  for m in Qwen--Qwen3-ASR-1.7B Qwen--Qwen3-ASR-0.6B Qwen--Qwen3-ForcedAligner-0.6B; do
    rm -rf "$HOME/.cache/huggingface/hub/models--$m"
  done
fi
rm -rf "$APP"  # your sign-in, settings and the private uv
echo "YuJa Offline is removed. Your lectures in Movies/YuJa are still there."
