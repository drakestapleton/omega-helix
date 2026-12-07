#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# gate.sh -- Reproducible Refinery-wired verification gate + negative controls (macOS & Linux).
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"
ATLAS_TMP="/tmp/omrun_gate_atlas_$$"
mkdir -p "$ATLAS_TMP"
trap 'rm -rf "$ATLAS_TMP" /tmp/omrun_gate_rec.txt /tmp/omrun_gate_neg1.txt /tmp/omrun_bad.omk' EXIT

if [ "$OS" = "Darwin" ]; then
  OMC="${OMRUN_OMC:-$HOME/.local/bin/omc}"
  SYNTH="$REPO_ROOT/bin/omsynth-macos"
  OMKC="$REPO_ROOT/bin/omkc-macos"
  mkdir -p "$REPO_ROOT/bin"
  { printf 'target a64macos\n'; cat "$SCRIPT_DIR/omsynth.om"; } | "$OMC" > "$SYNTH.tmp"
  chmod +x "$SYNTH.tmp" && mv -f "$SYNTH.tmp" "$SYNTH"
  RUNNER="$SCRIPT_DIR/omrun.sh"
  export OMRUN_OMC="$OMC" OMRUN_SYNTH="$SYNTH" OMRUN_OMKC="$OMKC" OMRUN_ATLAS="$ATLAS_TMP"
else
  OMC="${OMRUN_OMC:-$HOME/canon/omega-mv/seed/out/omc}"
  SYNTH="${OMRUN_SYNTH:-/tmp/omsynth-linux}"
  RUNNER="/tmp/omrun-linux"
  "$OMC" < "$SCRIPT_DIR/omsynth.om" > "$SYNTH.tmp" && chmod +x "$SYNTH.tmp" && mv -f "$SYNTH.tmp" "$SYNTH"
  "$OMC" < "$SCRIPT_DIR/omrun_linux.om" > "$RUNNER.tmp" && chmod +x "$RUNNER.tmp" && mv -f "$RUNNER.tmp" "$RUNNER"
  export OMRUN_OMC="$OMC" OMRUN_SYNTH="$SYNTH"
fi

echo "=== OMRUN REFINERY GATE ($OS/$ARCH) ==="
PASS=0

check_eq() {
  NAME="$1"
  EXPECT="$2"
  REC_SUB="$3"
  shift 3
  OUT="$("$@" 2>/tmp/omrun_gate_rec.txt)"
  REC="$(cat /tmp/omrun_gate_rec.txt)"
  if [ "$OUT" != "$EXPECT" ]; then
    echo "FAIL $NAME: got=[$OUT] expect=[$EXPECT]"
    exit 1
  fi
  case "$REC" in
    *"disposed=1"*) ;;
    *) echo "FAIL $NAME: missing disposed=1 in receipt [$REC]"; exit 1 ;;
  esac
  if [ -n "$REC_SUB" ]; then
    case "$REC" in
      *"$REC_SUB"*) ;;
      *) echo "FAIL $NAME: missing [$REC_SUB] in receipt [$REC]"; exit 1 ;;
    esac
  fi
  echo "PASS $NAME | $OUT | $REC"
  PASS=$((PASS + 1))
}

if [ "$OS" = "Darwin" ]; then
  check_eq "fib50_miss_promote" "fib(50) = 12586269025" "atlas=MISS promoted=1" "$RUNNER" fib 50
  check_eq "fib50_atlas_hit"    "fib(50) = 12586269025" "atlas=HIT promoted=0 teacher_calls=0 omk_gate=PASS" "$RUNNER" fib 50
  check_eq "primes50000"        "primes(<= 50000) = 5133" "promoted=1" "$RUNNER" primes 50000
  check_eq "hash"               "fnv1a64=0x3d549cfda09693a9" "promoted=1" "$RUNNER" hash sovereign-intelligence
  check_eq "hex"                "6f6d656761" "promoted=1" "$RUNNER" hex omega
  check_eq "stats"              "count=5 sum=150 min=-5 max=100 mean=30" "promoted=1" "$RUNNER" stats 10 -5 42 100 3
else
  check_eq "fib50"       "fib(50) = 12586269025" "" "$RUNNER" fib 50
  check_eq "primes50000" "primes(<= 50000) = 5133" "" "$RUNNER" primes 50000
  check_eq "hash"        "fnv1a64=0x3d549cfda09693a9" "" "$RUNNER" hash sovereign-intelligence
  check_eq "hex"         "6f6d656761" "" "$RUNNER" hex omega
  check_eq "stats"       "count=5 sum=150 min=-5 max=100 mean=30" "" "$RUNNER" stats 10 -5 42 100 3
fi

# Negative control 1: OM-2 contract violation (fib 94 -> trap 9 -> exit 109)
set +e
"$RUNNER" fib 94 >/dev/null 2>/tmp/omrun_gate_neg1.txt
RC1=$?
set -e
if [ "$RC1" -ne 109 ]; then
  echo "FAIL neg_ctrl_contract: expected exit 109 (trap 9), got $RC1"
  exit 1
fi
echo "PASS neg_ctrl_contract | fib(94) trapped with exit=109 (OM-2 requires le n 93)"
PASS=$((PASS + 1))

# Negative control 2: Invalid OMK01 magic refused with exit 61
printf 'BADMAGIC0000000000000000' > /tmp/omrun_bad.omk
set +e
"$SYNTH" linux omk /tmp/omrun_bad.omk >/dev/null 2>&1
RC2=$?
set -e
if [ "$RC2" -ne 61 ]; then
  echo "FAIL neg_ctrl_omk_magic: expected exit 61, got $RC2"
  exit 1
fi
echo "PASS neg_ctrl_omk_magic | invalid OMK01 rejected with exit=61"
PASS=$((PASS + 1))

# Negative control 3 (macOS Refinery Gate 62): Tamper Atlas .omkp frame -> dropped with exit 62
if [ "$OS" = "Darwin" ] && [ -x "${OMKC:-}" ]; then
  KEY="$(printf '%s\n' "fib 50" | shasum -a 256 | awk '{print substr($1,1,16)}')"
  # Flip basis_hash byte in .omkp wire frame
  perl -i -0777 -pe 'substr($_, 12, 1) = chr(ord(substr($_, 12, 1)) ^ 0xff)' "$ATLAS_TMP/${KEY}.omkp"
  set +e
  "$RUNNER" fib 50 >/dev/null 2>&1
  RC3=$?
  set -e
  if [ "$RC3" -ne 62 ]; then
    echo "FAIL neg_ctrl_refinery_gate: expected exit 62 (Gate 62 drop), got $RC3"
    exit 1
  fi
  echo "PASS neg_ctrl_refinery_gate | tampered Atlas OMKP frame dropped with exit=62 before compile"
  PASS=$((PASS + 1))
fi

echo "OMRUN_GATE PASS checks=$PASS os=$OS arch=$ARCH"
