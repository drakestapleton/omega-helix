#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# scripts/inspector-check.sh -- Pure-OM-2 omega-inspector static scan gate for omega-helix.
# Usage:
#   sh scripts/inspector-check.sh             # scan staged .om files (fast pre-commit / PR check)
#   sh scripts/inspector-check.sh --repo      # full repo audit across all .om files
#   sh scripts/inspector-check.sh <file.om>   # scan specific .om files
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
HOOK="${OMEGA_INSPECTOR_HOOK:-$HOME/.local/bin/omega-inspector-hook}"

if [ ! -x "$HOOK" ]; then
  echo "[omega-helix] SKIP: $HOOK not installed (run omega-inspector/scripts/install-hooks.sh)" >&2
  exit 0
fi

cd "$ROOT"
if [ "$#" -eq 0 ]; then
  exec "$HOOK" --staged
elif [ "$1" = "--repo" ]; then
  exec "$HOOK" --repo "$ROOT"
else
  exec "$HOOK" "$@"
fi
