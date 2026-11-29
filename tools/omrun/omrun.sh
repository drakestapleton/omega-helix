#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# omrun.sh -- Disposable, Instant Software Runner wired through the Omega Refinery.
# Pipeline:
#   1. Refinery Atlas Lookup (OMK01 + OMKP Gate 62/63 O(1) ingress firewall)
#      - Atlas HIT  -> 0 teacher calls, omkc gate verify -> omsynth omk unpack -> omc -> run -> destroy
#      - Atlas MISS -> synthesize (local omsynth OR --ai Spark q36-35b) -> Trickster CEGIS compile gate
#                   -> omkc pack + omkc verify (bit-exact) + omkc frame -> promote ~800 B .omk to Atlas
#   2. Execute ephemeral ~33 KB native ARM64 Mach-O binary (embedded signature, zero codesign)
#   3. Immediately delete temp .om + native binary (verified disposed=1, 0 bytes of app left on disk)
#   4. Emit OMRUN_RECEIPT with exact timing, byte sizes, Atlas status, and disposal proof.

set -eu

SELF="$0"
if [ -L "$SELF" ]; then
  SELF="$(readlink "$SELF")"
fi
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$SELF")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
OMC="${OMRUN_OMC:-$HOME/.local/bin/omc}"
SYNTH="${OMRUN_SYNTH:-$REPO_ROOT/bin/omsynth-macos}"
OMKC="${OMRUN_OMKC:-$REPO_ROOT/bin/omkc-macos}"
ATLAS_DIR="${OMRUN_ATLAS:-$HOME/.cache/omega-refinery/atlas}"
AI_URL="${OMRUN_AI_URL:-http://127.0.0.1:18090/v1/chat/completions}"
AI_MODEL="${OMRUN_AI_MODEL:-qwen3.6-35b-a3b-w4-mtp}"

if [ $# -lt 1 ]; then
  printf 'usage: omrun <fib|primes|wc|hash|hex|stats|bench|omk> [args...] | omrun --ai "<plain-English job>"\n' >&2
  exit 2
fi

if [ ! -x "$OMC" ]; then
  printf 'omrun: omc not found at %s\n' "$OMC" >&2
  exit 3
fi

# Auto-build omsynth-macos & omkc-macos once if missing
mkdir -p "$(dirname -- "$SYNTH")" "$ATLAS_DIR"
if [ ! -x "$SYNTH" ]; then
  { printf 'target a64macos\n'; cat "$SCRIPT_DIR/omsynth.om"; } | "$OMC" > "$SYNTH.tmp"
  chmod +x "$SYNTH.tmp"
  mv -f "$SYNTH.tmp" "$SYNTH"
fi
if [ ! -x "$OMKC" ] && [ -f "$REPO_ROOT/tools/omkc/omkc.om" ]; then
  "$OMC" < "$REPO_ROOT/tools/omkc/omkc.om" > "$OMKC.tmp"
  chmod +x "$OMKC.tmp"
  mv -f "$OMKC.tmp" "$OMKC"
fi

now_ms() {
  perl -MTime::HiRes=time -e 'printf "%.0f\n", time()*1000' 2>/dev/null || printf '%s000\n' "$(date +%s)"
}

TMP_OM="/tmp/omrun_$$.om"
TMP_OM_LINUX="/tmp/omrun_$$.linux.om"
TMP_BIN="/tmp/omrun_$$.bin"
TMP_ERR="/tmp/omrun_$$.err"
TMP_JSON="/tmp/omrun_$$.json"
TMP_OMK="/tmp/omrun_$$.omk"
TMP_OMKP="/tmp/omrun_$$.omkp"
cleanup() {
  rm -f "$TMP_OM" "$TMP_OM_LINUX" "$TMP_BIN" "$TMP_ERR" "$TMP_JSON" "$TMP_OMK" "$TMP_OMKP"
}
trap cleanup EXIT INT TERM

T0="$(now_ms)"
MODE="refinery-local"
IS_AI=0
IS_RAW_OMK=0
if [ "$1" = "--ai" ]; then
  IS_AI=1
  MODE="refinery-ai-q36"
  shift
  if [ $# -lt 1 ]; then
    printf 'omrun: --ai requires a plain-English job prompt\n' >&2
    exit 2
  fi
elif [ "$1" = "omk" ]; then
  IS_RAW_OMK=1
  MODE="refinery-omk"
fi

# Canonical Atlas key (SHA-256 prefix of job spec)
JOB_KEY="$(printf '%s\n' "$*" | shasum -a 256 | awk '{print substr($1,1,16)}')"
ATLAS_OMK="$ATLAS_DIR/${JOB_KEY}.omk"
ATLAS_OMKP="$ATLAS_DIR/${JOB_KEY}.omkp"

ATLAS_STATE="MISS"
PROMOTED=0
TEACHER_CALLS=0
OMK_GATE="SKIP"
OMK_BYTES=0

if [ "$IS_RAW_OMK" -eq 1 ]; then
  # Direct OMK01 disposable run
  "$SYNTH" macos "$@" > "$TMP_OM"
  OMK_BYTES="$(wc -c < "$2" | tr -d ' ')"
  ATLAS_STATE="DIRECT"
  T1="$(now_ms)"
  if ! "$OMC" < "$TMP_OM" > "$TMP_BIN" 2> "$TMP_ERR"; then
    cat "$TMP_ERR" >&2
    exit 1
  fi
  T2="$(now_ms)"
elif [ -f "$ATLAS_OMK" ] && [ -f "$ATLAS_OMKP" ] && [ -x "$OMKC" ]; then
  # Refinery Atlas HIT -> O(1) OMKP Gate 62/63 ingress firewall -> zero teacher calls!
  if ! "$OMKC" gate "$ATLAS_OMK" "$ATLAS_OMKP" >/dev/null 2>"$TMP_ERR"; then
    printf 'omrun: REFINERY GATE DROP on Atlas entry %s\n' "$JOB_KEY" >&2
    cat "$TMP_ERR" >&2
    exit 62
  fi
  OMK_GATE="PASS"
  ATLAS_STATE="HIT"
  MODE="refinery-atlas"
  OMK_BYTES="$(wc -c < "$ATLAS_OMK" | tr -d ' ')"
  "$SYNTH" macos omk "$ATLAS_OMK" > "$TMP_OM"
  T1="$(now_ms)"
  if ! "$OMC" < "$TMP_OM" > "$TMP_BIN" 2> "$TMP_ERR"; then
    cat "$TMP_ERR" >&2
    exit 1
  fi
  T2="$(now_ms)"
else
  # Refinery Atlas MISS -> synthesize + Trickster CEGIS gate + promote verified OMK01
  if [ "$IS_AI" -eq 1 ]; then
    PROMPT="$*"
    SYS_PROMPT='Write ONLY a complete valid Omega OM-2 program with NO markdown fences and NO explanation. Line 1 MUST be: om2. Rules: fn main to int, prefix ops (add/sub/mul/div/rem/lt/le/gt/ge/eq/ne), explicit types (x = ulong 0), text s "hello\n", w = write 1 s 0 len s, while COND bound 100000, end closes blocks, no // or # comments (use note), never name a variable out/len/new/read/write.'

    call_ai() {
      USER_MSG="$1"
      TEACHER_CALLS=$((TEACHER_CALLS + 1))
      BODY=$(USER_MSG="$USER_MSG" SYS_PROMPT="$SYS_PROMPT" AI_MODEL="$AI_MODEL" perl -e '
        sub esc { my $s = shift; $s =~ s/\\/\\\\/g; $s =~ s/"/\\"/g; $s =~ s/\n/\\n/g; $s =~ s/\r//g; $s =~ s/\t/\\t/g; return $s; }
        printf "{\"model\":\"%s\",\"max_tokens\":1024,\"temperature\":0.1,\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},{\"role\":\"user\",\"content\":\"%s\"}]}",
          esc($ENV{AI_MODEL}), esc($ENV{SYS_PROMPT}), esc($ENV{USER_MSG});
      ')
      if curl -sf --max-time 60 -H 'Content-Type: application/json' -d "$BODY" "$AI_URL" > "$TMP_JSON" 2>/dev/null; then
        :
      elif ssh -o ConnectTimeout=5 spark "curl -sf --max-time 60 -H 'Content-Type: application/json' -d @- http://127.0.0.1:18090/v1/chat/completions" <<EOF > "$TMP_JSON" 2>/dev/null
$BODY
EOF
      then
        :
      else
        printf 'omrun: Spark omega-router unreachable (start tunnel or check spark:18090)\n' >&2
        return 1
      fi
      perl -0777 -ne '
        if (/"content"\s*:\s*"((?:\\.|[^"\\])*)"/s) {
          my $c = $1;
          $c =~ s/\\n/\n/g; $c =~ s/\\t/\t/g; $c =~ s/\\"/"/g; $c =~ s/\\\\/\\/g;
          $c =~ s/^```[a-zA-Z0-9_-]*\n//;
          $c =~ s/\n```\s*$//;
          $c =~ s/^\s*target\s+a64macos\n//;
          print "om2\n" unless $c =~ /^\s*om2\b/;
          print $c, "\n";
          exit 0;
        }
        exit 1;
      ' "$TMP_JSON" > "$TMP_OM_LINUX"
      { printf 'target a64macos\n'; cat "$TMP_OM_LINUX"; } > "$TMP_OM"
    }

    if ! call_ai "$PROMPT"; then
      exit 1
    fi
    T1="$(now_ms)"
    if ! "$OMC" < "$TMP_OM" > "$TMP_BIN" 2> "$TMP_ERR"; then
      ERR_TXT="$(cat "$TMP_ERR")"
      OLD_SRC="$(cat "$TMP_OM_LINUX")"
      if call_ai "Fix this Omega OM-2 program. Compiler error: ${ERR_TXT}. Previous code:\n${OLD_SRC}\nReturn ONLY the fixed OM-2 code starting with om2."; then
        T1="$(now_ms)"
        if ! "$OMC" < "$TMP_OM" > "$TMP_BIN" 2> "$TMP_ERR"; then
          # Trickster CEGIS: reject hallucinated teacher output, 0 Atlas pollution
          cat "$TMP_ERR" >&2
          exit 71
        fi
      else
        cat "$TMP_ERR" >&2
        exit 71
      fi
    fi
    T2="$(now_ms)"
  else
    "$SYNTH" linux "$@" > "$TMP_OM_LINUX"
    { printf 'target a64macos\n'; cat "$TMP_OM_LINUX"; } > "$TMP_OM"
    T1="$(now_ms)"
    if ! "$OMC" < "$TMP_OM" > "$TMP_BIN" 2> "$TMP_ERR"; then
      cat "$TMP_ERR" >&2
      exit 1
    fi
    T2="$(now_ms)"
  fi

  # Refinery Promotion: pack verified target-neutral .om -> OMK01 + verify bit-exact + OMKP frame/gate
  if [ -x "$OMKC" ] && [ -f "$TMP_OM_LINUX" ]; then
    if "$OMKC" pack "$TMP_OM_LINUX" "$TMP_OMK" >/dev/null 2>&1 \
       && "$OMKC" verify "$TMP_OM_LINUX" "$TMP_OMK" >/dev/null 2>&1 \
       && "$OMKC" frame "$TMP_OMK" "$TMP_OMKP" >/dev/null 2>&1 \
       && "$OMKC" gate "$TMP_OMK" "$TMP_OMKP" >/dev/null 2>&1; then
      mv -f "$TMP_OMK" "$ATLAS_OMK"
      mv -f "$TMP_OMKP" "$ATLAS_OMKP"
      OMK_BYTES="$(wc -c < "$ATLAS_OMK" | tr -d ' ')"
      OMK_GATE="PASS"
      PROMOTED=1
    fi
  fi
fi

OM_BYTES="$(wc -c < "$TMP_OM" | tr -d ' ')"
BIN_BYTES="$(wc -c < "$TMP_BIN" | tr -d ' ')"
chmod 700 "$TMP_BIN"

set +e
"$TMP_BIN"
RUN_RC=$?
set -e
T3="$(now_ms)"

rm -f "$TMP_OM" "$TMP_OM_LINUX" "$TMP_BIN" "$TMP_ERR" "$TMP_JSON" "$TMP_OMK" "$TMP_OMKP"
if [ ! -e "$TMP_BIN" ] && [ ! -e "$TMP_OM" ]; then
  DISPOSED=1
else
  DISPOSED=0
fi

SYNTH_MS=$((T1 - T0))
COMPILE_MS=$((T2 - T1))
RUN_MS=$((T3 - T2))
TOTAL_MS=$((T3 - T0))

printf 'OMRUN_RECEIPT mode=%s atlas=%s promoted=%s teacher_calls=%s omk_gate=%s synth_ms=%s compile_ms=%s run_ms=%s total_ms=%s om_bytes=%s omk_bytes=%s bin_bytes=%s disposed=%s exit=%s\n' \
  "$MODE" "$ATLAS_STATE" "$PROMOTED" "$TEACHER_CALLS" "$OMK_GATE" "$SYNTH_MS" "$COMPILE_MS" "$RUN_MS" "$TOTAL_MS" "$OM_BYTES" "$OMK_BYTES" "$BIN_BYTES" "$DISPOSED" "$RUN_RC" >&2

exit "$RUN_RC"
