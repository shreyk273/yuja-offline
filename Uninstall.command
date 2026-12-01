#!/bin/bash
# Double-click to remove YuJa Offline (your downloaded lectures are kept).
cd "$(dirname "$0")"
/bin/bash ./uninstall.sh
echo
read -n 1 -s -r -p "Press any key to close this window."
