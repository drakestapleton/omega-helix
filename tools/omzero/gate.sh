#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# tools/omzero/gate.sh -- Protocol Omega-Zero Epoch E1 & E2 Verification Gate (macOS ARM64 & Linux AArch64).
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"
TMPDIR_OMZ="/tmp/omzero_gate_$$"
mkdir -p "$TMPDIR_OMZ"
trap 'rm -rf "$TMPDIR_OMZ"' EXIT

if [ "$OS" = "Darwin" ]; then
  OMC="${OMZERO_OMC:-$HOME/.local/bin/omc}"
  QBIN="$TMPDIR_OMZ/omz_quotient"
  RBIN="$TMPDIR_OMZ/omz_ring"
  { printf 'target a64macos\n'; cat "$SCRIPT_DIR/omz_quotient.om"; } | "$OMC" > "$QBIN"
  { printf 'target a64macos\n'; cat "$SCRIPT_DIR/omz_ring.om"; } | "$OMC" > "$RBIN"
else
  OMC="${OMZERO_OMC:-$HOME/canon/omega-mv/seed/out/omc}"
  QBIN="$TMPDIR_OMZ/omz_quotient"
  RBIN="$TMPDIR_OMZ/omz_ring"
  "$OMC" < "$SCRIPT_DIR/omz_quotient.om" > "$QBIN"
  "$OMC" < "$SCRIPT_DIR/omz_ring.om" > "$RBIN"
fi
chmod +x "$QBIN" "$RBIN"

echo "=== PROTOCOL OMEGA-ZERO E1–E2 GATE ($OS/$ARCH) ==="
echo "  binaries: omz_quotient=$(wc -c < "$QBIN" | tr -d ' ') B, omz_ring=$(wc -c < "$RBIN" | tr -d ' ') B"

# 1. Epoch E1: Quotient Sieve self-test (5 gates + 1-bit tamper + bad OMK01 negative controls)
"$QBIN" selftest

# 2. Epoch E2: Zero-File W^X Ring self-test (5 gates + W^X + x0 seal negative controls + < 650 ns/call)
"$RBIN" selftest

# 3. CLI functional checks matching omrun
OUT_FIB="$("$RBIN" fib 50 2>"$TMPDIR_OMZ/rec_fib.txt")"
if [ "$OUT_FIB" != "fib(50) = 12586269025" ]; then
  echo "FAIL fib50: got=[$OUT_FIB]"
  exit 1
fi
echo "  cli_fib50 PASS | $OUT_FIB | $(cat "$TMPDIR_OMZ/rec_fib.txt")"

OUT_PRM="$("$RBIN" primes 50000 2>"$TMPDIR_OMZ/rec_prm.txt")"
if [ "$OUT_PRM" != "primes(<= 50000) = 5133" ]; then
  echo "FAIL primes50000: got=[$OUT_PRM]"
  exit 1
fi
echo "  cli_primes50000 PASS | $OUT_PRM | $(cat "$TMPDIR_OMZ/rec_prm.txt")"

# 4. Negative controls: OM-2 requires contract traps (exit 109)
set +e
"$RBIN" fib 94 >/dev/null 2>&1
RC_FIB94=$?
"$RBIN" primes 0 >/dev/null 2>&1
RC_PRM0=$?
set -e
if [ "$RC_FIB94" -ne 109 ] || [ "$RC_PRM0" -ne 109 ]; then
  echo "FAIL contract_traps: fib94=$RC_FIB94 primes0=$RC_PRM0 (expect 109, 109)"
  exit 1
fi
echo "  neg_ctrl_contract_traps PASS fib94_rc=109 primes0_rc=109"

# 5. Linux-only live strace zero-file syscall proof + real AArch64 mmap(PROT_EXEC) silicon proof
if [ "$OS" = "Linux" ]; then
  if command -v strace >/dev/null 2>&1; then
    strace -e trace=open,openat,unlink,unlinkat,execve -o "$TMPDIR_OMZ/strace_fib.log" "$RBIN" fib 50 >/dev/null 2>&1
    strace -e trace=open,openat,unlink,unlinkat,execve -o "$TMPDIR_OMZ/strace_prm.log" "$RBIN" primes 50000 >/dev/null 2>&1
    FS_FIB="$(grep -cE '^(open|openat|unlink|unlinkat)\(' "$TMPDIR_OMZ/strace_fib.log" || true)"
    EX_FIB="$(grep -cE '^execve\(' "$TMPDIR_OMZ/strace_fib.log" || true)"
    FS_PRM="$(grep -cE '^(open|openat|unlink|unlinkat)\(' "$TMPDIR_OMZ/strace_prm.log" || true)"
    EX_PRM="$(grep -cE '^execve\(' "$TMPDIR_OMZ/strace_prm.log" || true)"
    if [ "$FS_FIB" -ne 0 ] || [ "$FS_PRM" -ne 0 ] || [ "$EX_FIB" -ne 1 ] || [ "$EX_PRM" -ne 1 ]; then
      echo "FAIL strace_zero_file: fib(fs=$FS_FIB,execve=$EX_FIB) primes(fs=$FS_PRM,execve=$EX_PRM)"
      exit 1
    fi
    echo "  linux_strace_zero_file PASS open_unlink=0 child_execve=0 (fib50 + primes50000)"
  fi

  # Real AArch64 mmap(PROT_READ|PROT_EXEC) execution of the exact 40-byte stencil emitted by omz_ring
  if [ "$ARCH" = "aarch64" ] && command -v python3 >/dev/null 2>&1; then
    "$RBIN" dump-a64 fib "$TMPDIR_OMZ/fib_a64.bin" >/dev/null
    python3 - "$TMPDIR_OMZ/fib_a64.bin" <<'PY'
import ctypes, mmap, sys, time
code = open(sys.argv[1], "rb").read()
assert len(code) == 40, f"expected 40B stencil, got {len(code)}"
buf = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
buf.write(code)
addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_uint64)(addr)
for n, exp in [(0, 0), (1, 1), (10, 55), (50, 12586269025), (93, 12200160415121876738)]:
    got = fn(n)
    assert got == exp, f"fib({n}): got {got} != {exp}"
t0 = time.perf_counter_ns()
for _ in range(100000):
    fn(50)
t1 = time.perf_counter_ns()
ns = (t1 - t0) / 100000.0
buf.close()
print(f"  silicon_a64_mmap_exec PASS bytes=40 exact=5/5 fib50=12586269025 ns_per_call={ns:.1f}")
PY
  fi

  # Optional live Spark OMK01 archive scan
  if [ -d "$HOME/omega-archive/worktree-omk-traces" ]; then
    ls "$HOME/omega-archive/worktree-omk-traces"/*.omk > "$TMPDIR_OMZ/vault.list" 2>/dev/null || true
    if [ -s "$TMPDIR_OMZ/vault.list" ]; then
      "$QBIN" scan "$TMPDIR_OMZ/vault.list"
    fi
  fi
fi

echo "OMZ_E1_E2_GATE: PASS"
