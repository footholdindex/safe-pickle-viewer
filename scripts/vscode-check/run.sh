#!/bin/sh
# Runs the extension inside the installed VS Code with a throwaway profile, so the user's settings and
# extensions are not touched. Usage: scripts/vscode-check/run.sh <out.json> <file> [<file> ...]
set -e
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$1"; shift
FILES="$(printf '%s:' "$@")"; FILES="${FILES%:}"
TMP="$(mktemp -d)"
APP="/Applications/Visual Studio Code.app/Contents/MacOS"
BIN="$APP/Electron"; [ -x "$BIN" ] || BIN="$APP/Code"
PV_FILES="$FILES" PV_OUT="$OUT" "$BIN" --extensionDevelopmentPath="$HERE" --extensionTestsPath="$HERE/scripts/vscode-check/index.js" \
  --user-data-dir="$TMP/user" --extensions-dir="$TMP/ext" --disable-workspace-trust --skip-welcome --skip-release-notes --disable-updates "$TMP" || true
rm -rf "$TMP"
cat "$OUT"
