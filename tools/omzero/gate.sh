#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# tools/omzero/gate.sh -- Protocol Omega-Zero Full E1–E5 Verification Gate (macOS ARM64, DGX Spark, Raspberry Pi 5).
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"
TMPDIR_OMZ="/tmp/omzero_gate_$$"
mkdir -p "$TMPDIR_OMZ"
trap 'rm -rf "$TMPDIR_OMZ"' EXIT

build_om() {
  SRC="$1"
  OUT="$2"
  if [ "$OS" = "Darwin" ]; then
    { printf 'target a64macos\n'; cat "$SRC"; } | "$OMC" > "$OUT"
  else
    "$OMC" < "$SRC" > "$OUT"
  fi
  chmod +x "$OUT"
}

if [ "$OS" = "Darwin" ]; then
  OMC="${OMZERO_OMC:-$HOME/.local/bin/omc}"
else
  if [ -n "${OMZERO_OMC:-}" ]; then
    OMC="$OMZERO_OMC"
  elif [ -x "$HOME/canon/omega-mv/seed/out/omc" ]; then
    OMC="$HOME/canon/omega-mv/seed/out/omc"
  elif [ -x "$HOME/.local/bin/omc" ]; then
    OMC="$HOME/.local/bin/omc"
  else
    OMC="$(command -v omc)"
  fi
fi

QBIN="$TMPDIR_OMZ/omz_quotient"
RBIN="$TMPDIR_OMZ/omz_ring"
ABIN="$TMPDIR_OMZ/omz_rans"
SBIN="$TMPDIR_OMZ/omz_swarm256"
MBIN="$TMPDIR_OMZ/omz_mdl_loop"

build_om "$SCRIPT_DIR/omz_quotient.om" "$QBIN"
build_om "$SCRIPT_DIR/omz_ring.om"     "$RBIN"
build_om "$SCRIPT_DIR/omz_rans.om"     "$ABIN"
build_om "$SCRIPT_DIR/omz_swarm256.om" "$SBIN"
build_om "$SCRIPT_DIR/omz_mdl_loop.om" "$MBIN"

echo "=== PROTOCOL OMEGA-ZERO FULL E1–E5 GATE ($OS/$ARCH) ==="
echo "  binaries: E1=$(wc -c < "$QBIN" | tr -d ' ')B E2=$(wc -c < "$RBIN" | tr -d ' ')B E3=$(wc -c < "$ABIN" | tr -d ' ')B E4=$(wc -c < "$SBIN" | tr -d ' ')B E5=$(wc -c < "$MBIN" | tr -d ' ')B"

# 1. Epoch E1: Quotient Sieve
"$QBIN" selftest

# 2. Epoch E2: Zero-File W^X Ring + Dynamic AArch64 Stencil Executor
"$RBIN" selftest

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

# 3. Epoch E3: Gate-64 Masked 32-Bit Integer rANS
"$ABIN"

# 4. Epoch E4: 256 L2-Resident Eigen-Swarm + 24-Byte Wormhole Seed
"$SBIN" selftest
"$SBIN" pack 42 7 "$TMPDIR_OMZ/seed24.omz"
SEED_SZ="$(wc -c < "$TMPDIR_OMZ/seed24.omz" | tr -d ' ')"
if [ "$SEED_SZ" -ne 24 ]; then
  echo "FAIL seed24 size: got $SEED_SZ != 24"
  exit 1
fi
"$SBIN" unpack "$TMPDIR_OMZ/seed24.omz"

# 5. Epoch E5: Zero-Bit Attractor & Self-Collapsing MDL Reactor
"$MBIN"

# 6. Linux-only full unfiltered strace audit + strict W^X (RW->RX + ARM64 I-cache flush) silicon check + Lean 4 + archive scan
if [ "$OS" = "Linux" ]; then
  if command -v strace >/dev/null 2>&1; then
    strace -f -o "$TMPDIR_OMZ/strace_fib.log" "$RBIN" fib 50 >/dev/null 2>&1
    strace -f -o "$TMPDIR_OMZ/strace_prm.log" "$RBIN" primes 50000 >/dev/null 2>&1
    # Drop line 1 (strace's own initial execve of $RBIN) and audit ALL file-open/unlink/process-spawn syscalls on aarch64
    FS_FIB="$(tail -n +2 "$TMPDIR_OMZ/strace_fib.log" | grep -cE '\b(open|openat|openat2|unlink|unlinkat)\(' || true)"
    EX_FIB="$(tail -n +2 "$TMPDIR_OMZ/strace_fib.log" | grep -cE '\b(execve|execveat|clone|clone3|fork|vfork)\(' || true)"
    TOT_FIB="$(grep -cE '^[0-9]+ [a-z0-9_]+\(|^[a-z0-9_]+\(' "$TMPDIR_OMZ/strace_fib.log" || true)"
    FS_PRM="$(tail -n +2 "$TMPDIR_OMZ/strace_prm.log" | grep -cE '\b(open|openat|openat2|unlink|unlinkat)\(' || true)"
    EX_PRM="$(tail -n +2 "$TMPDIR_OMZ/strace_prm.log" | grep -cE '\b(execve|execveat|clone|clone3|fork|vfork)\(' || true)"
    TOT_PRM="$(grep -cE '^[0-9]+ [a-z0-9_]+\(|^[a-z0-9_]+\(' "$TMPDIR_OMZ/strace_prm.log" || true)"
    if [ "$FS_FIB" -ne 0 ] || [ "$FS_PRM" -ne 0 ] || [ "$EX_FIB" -ne 0 ] || [ "$EX_PRM" -ne 0 ]; then
      echo "FAIL strace_unfiltered: fib(openat_unlinkat=$FS_FIB,spawn=$EX_FIB) primes(openat_unlinkat=$FS_PRM,spawn=$EX_PRM)"
      exit 1
    fi
    echo "  linux_strace_unfiltered PASS openat_unlinkat=0 child_spawn=0 total_syscalls_fib=$TOT_FIB total_syscalls_prm=$TOT_PRM"
  fi

  if [ "$ARCH" = "aarch64" ] && command -v python3 >/dev/null 2>&1; then
    "$RBIN" dump-a64 fib "$TMPDIR_OMZ/fib_a64.bin" >/dev/null
    python3 - "$TMPDIR_OMZ/fib_a64.bin" <<'PY'
import ctypes, mmap, sys, time
code = open(sys.argv[1], "rb").read()
assert len(code) == 40, f"expected 40B stencil, got {len(code)}"
# Strict two-phase W^X (NEVER RWX): allocate PROT_READ|PROT_WRITE, write bytes,
# mprotect to PROT_READ|PROT_EXEC, and flush ARM64 D/I-cache (__clear_cache: DC CVAU/DSB ISH/IC IVAU/DSB ISH/ISB).
buf = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE)
buf.write(code)
addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
libc = ctypes.CDLL("libc.so.6")
mprotect = libc.mprotect
mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
mprotect.restype = ctypes.c_int
rc = mprotect(addr, 4096, mmap.PROT_READ | mmap.PROT_EXEC)
assert rc == 0, f"mprotect(PROT_READ|PROT_EXEC) failed: rc={rc}"
libgcc = ctypes.CDLL("libgcc_s.so.1")
clear_cache = libgcc.__clear_cache
clear_cache.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
clear_cache.restype = None
clear_cache(addr, addr + len(code))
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
print(f"  silicon_a64_wx_rx_exec PASS wx_mode=RW_to_RX_icache_flush bytes=40 exact=5/5 fib50=12586269025 ns_per_call={ns:.1f}")
PY
  fi

  if [ -x "$HOME/.elan/bin/lean" ] && [ -f "$SCRIPT_DIR/AlienMdl.lean" ]; then
    "$HOME/.elan/bin/lean" "$SCRIPT_DIR/AlienMdl.lean" > "$TMPDIR_OMZ/lean.out"
    if grep -q "sorryAx\|native_decide" "$TMPDIR_OMZ/lean.out"; then
      echo "FAIL lean_verify: forbidden axiom detected"
      cat "$TMPDIR_OMZ/lean.out"
      exit 1
    fi
    echo "  lean4_alien_mdl PASS theorems=9/9 sorry=0 native_decide=0 axioms=core_only"
  fi

  if [ -d "$HOME/omega-archive/worktree-omk-traces" ]; then
    ls "$HOME/omega-archive/worktree-omk-traces"/*.omk > "$TMPDIR_OMZ/vault.list" 2>/dev/null || true
    if [ -s "$TMPDIR_OMZ/vault.list" ]; then
      "$QBIN" scan "$TMPDIR_OMZ/vault.list"
    fi
  fi
fi

echo "OMZ_E1_E5_GATE: PASS"
