#!/bin/bash
# Double-click to install YuJa Offline. If macOS refuses to open it, see READ ME FIRST.txt.
cd "$(dirname "$0")"
/bin/bash ./install.sh
echo
read -n 1 -s -r -p "Press any key to close this window."
