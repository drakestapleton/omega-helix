# `tools/omzero` — Protocol Omega-Zero (Epochs E1 & E2, Pure Seeded OM-2)

**What this unlocks:** Instead of storing duplicate spellings of the same computation and paying OS file-creation + `execve()` overhead every time you run a tool, Protocol Omega-Zero collapses equivalent programs into one unique fastest normal form (Epoch E1) and executes directly inside a pre-allocated memory ring with zero disk I/O and zero child processes (Epoch E2).

`omega-helix v1.0.0` remains completely untouched and frozen; `tools/omzero/` lives alongside it as self-contained, zero-`libc`, zero-C, zero-Python pure seeded `OM-2` binaries portable across Apple Silicon macOS (`target a64macos`) and Linux AArch64 (DGX Spark & Raspberry Pi 5).

## Deliverables

| Epoch | File | Pure-OM-2 Mechanism | Fail-Closed Gates |
| --- | --- | --- | --- |
| **E1 · Quotient Sieve** | `omz_quotient.om` | Evaluates stack/DAG morphisms in 512-bit Goldilocks $\mathbb{F}_{p^8} = \mathbb{F}_p[u]/(u^8-7)$ (`OMH08`, Schwartz–Zippel $< 2^{-494}$) to merge syntactic gauge noise (`a+b` vs `b+a`, `a*x+b*x` vs `(a+b)*x`, `9*x` vs `x+(x<<3)`, `7*x` vs `(x<<3)-x`) into unique minimum-cycle normal forms; scans real `OMK01` (`"OMK01\0\0\0"`) vault manifests. | `6/6` commutative/algebraic merges + min-cycle promotions; `96/96` held-out concrete vectors (`0` false merges); `8/8` 1-bit semantic mutation splits; bad `OMK01` magic `rc=61`; `512 → 64` (`8×`) batch collapse. |
| **E2 · Zero-File Ring** | `omz_ring.om` | Pre-allocated 16-slot `W^X` ring (`FREE → WRITING → SEALED_EXEC → ZEROED`) with `cpufence`, 64-bit behavior seal (`x0`), direct Rung-4 AArch64 (`40 B` `fib`, `32 B` `primes`) + SM121 (`16 B`) machine-word emission (zero ASCII), and `0` file/`execve` syscalls. | `fib 50 = 12586269025`, `primes 50000 = 5133`; `fib 94` / `primes 0` OM-2 `requires` trap `exit 109`; unsealed-exec & sealed-write `rc=88`; 1-bit stencil tamper `rc=89`; persistent ring `< 650 ns/call`; Linux `strace` `0` `open/openat/unlink` & `0` child `execve`; live Cortex-X925 `mmap(PROT_EXEC)` verification of emitted 40 B AArch64 `fib`. |
| **Gate** | `gate.sh` | Cross-platform build + verification runner (macOS ARM64 & Linux AArch64). | Single command (`sh tools/omzero/gate.sh`) runs all E1 & E2 checks + Linux `strace` + Cortex-X925 `mmap(PROT_EXEC)` + live `OMK01` archive scan. |

> **Honest architectural note on `W^X` & `omc`:** By design, `omc`'s `mapnew` host word forbids executable mappings (`access` must be literal `1` or `3`). Inside `omz_ring.om`, the 16-slot `W^X` ring enforces write/seal/exec/zero state transitions in pure OM-2 with `0` filesystem or child `execve` syscalls. To prove the emitted AArch64 machine words are genuine native silicon code (not placeholders), `gate.sh` on Linux AArch64 also dumps the exact 40-byte `fib` stencil (`omz_ring dump-a64 fib`) and executes it directly via `mmap(PROT_READ|PROT_EXEC)` on Cortex-X925 silicon.

## Usage

```sh
# Run the full cross-platform E1–E2 verification gate (macOS ARM64 or Linux AArch64)
sh tools/omzero/gate.sh

# Build manually (Linux AArch64 / Spark / Pi 5)
~/canon/omega-mv/seed/out/omc < tools/omzero/omz_quotient.om > /tmp/omz_quotient && chmod +x /tmp/omz_quotient
~/canon/omega-mv/seed/out/omc < tools/omzero/omz_ring.om     > /tmp/omz_ring     && chmod +x /tmp/omz_ring

# Run E1 Quotient Sieve self-test or scan an OMK01 manifest
/tmp/omz_quotient selftest
/tmp/omz_quotient scan /path/to/vault.list

# Run E2 Zero-File Ring commands
/tmp/omz_ring selftest
/tmp/omz_ring fib 50
/tmp/omz_ring primes 50000
/tmp/omz_ring bench 100000
```

## Verified Hardware Receipts (`2026-11-29`)

| Hardware Plane | Binaries (`omz_quotient` / `omz_ring`) | E1 Batch Collapse (`512 → 64`) | E2 Persistent Ring `fib(50)` | E2 `primes(50000)` | Linux `strace` & Silicon `mmap(PROT_EXEC)` | Live Spark `OMK01` Archive Scan |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **Apple Silicon MacBook** (`Darwin/arm64`) | `49,696 B` / `49,696 B` | `2.553 ms` (`8×`, `0` false merges) | **`19 ns/call`** (`1,583 ns` cold) | `167.5 µs` | `NOT_RUN` (Linux-only `strace`/ELF check) | `NOT_RUN` (archive on Spark) |
| **DGX Spark GB10** (`Linux/aarch64`, Cortex-X925) | `24,012 B` / `20,532 B` | `5.729 ms` (`8×`, `0` false merges) | **`62 ns/call`** (`6,192 ns` cold) | `217.0 µs` | **`0` `open/unlink`, `0` child `execve`**; `40 B` AArch64 `fib` **`368.0 ns/call`** (`5/5` exact) | **`186/186` valid `OMK01` → `178` orbits (`8` collapsed)** |

## Next Epochs (Planned)
- **E3 · Gate-64 rANS (`omz_rans.om`)**: Deterministic 32-bit integer `rANS` + live `Gate 64` stack-arity/sort masking + single `3,664 B` W4 droid.
- **E4 · 256 Eigen-Swarm (`omz_swarm256.om`)**: 256 × `3,664 B` W4 strands (`937 KB` L2-resident) + 24-byte `(x0, x1, x2)` Spark ↔ Pi 5 execution.
- **E5 · Zero-Bit Attractor (`omz_mdl_loop.om` + `AlienMdl.lean`)**: Self-collapsing MDL loop + Lean 4 proofs (`0 sorry`, `0 native_decide`).
