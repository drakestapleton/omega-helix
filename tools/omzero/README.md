# `tools/omzero` — Protocol Omega-Zero (Complete Epochs E1–E5, Pure Seeded OM-2 + Lean 4)

**What this unlocks:** Instead of shipping programs as text files, unpacking them through a compiler, and paying OS process-launch overhead, Protocol Omega-Zero collapses equivalent algorithms into one fastest normal form (E1), executes synthesized AArch64 stencils inside a zero-file `W^X` ring (E2), compresses tokens through Gate-64-masked integer `rANS` (E3), pins a 256-specialist Eigen-Swarm (`0.89 MiB`) inside on-die L2 SRAM to transmit executable software as a **24-byte register triple `(x0, x1, x2)`** across machines (E4), and collapses 100%-accurate contracts to a **16-byte spec with zero code bits on the wire**, sealed by Lean 4 proofs (E5).

`omega-helix v1.0.0` remains completely untouched and frozen; `tools/omzero/` is 100% pure seeded `OM-2` (zero C, zero `libc`, zero Python in all runtime binaries), bit-identical across Apple Silicon macOS (`target a64macos`), Spark Grace CPU (`Linux/aarch64`), and Raspberry Pi 5 (`hub`, `Linux/aarch64`).

## Deliverables (All 5 Epochs Complete)

| Epoch | File | Pure-OM-2 / Formal Mechanism | Fail-Closed Verification Gates |
| --- | --- | --- | --- |
| **E1 · Quotient Sieve** | `omz_quotient.om` | 512-bit Goldilocks $\mathbb{F}_{p^8} = \mathbb{F}_p[u]/(u^8-7)$ (`OMH08`, $< 2^{-494}$) morphism evaluator + min-cycle orbit hash table + portable `OMK01` (`"OMK01\0\0\0"`) manifest scanner. | `6/6` commutative/algebraic merges + min-cycle promotions; `96/96` held-out concrete vectors (`0` false merges); `8/8` 1-bit semantic mutation splits; bad `OMK01` magic `rc=61`; `512 → 64` (`8×`) batch collapse. |
| **E2 · Zero-File Ring** | `omz_ring.om` | 16-slot `W^X` ring (`FREE → WRITING → SEALED_EXEC → ZEROED`) with `cpufence`, 64-bit `x0` seal, direct AArch64 + GPU binary twin stencil emission (zero ASCII), **AND** pure-OM-2 dynamic AArch64 register-machine executor (`ring_exec_a64_slot`, zero hardcoding, zero Python). | `fib 50 = 12586269025`, `primes 50000 = 5133`; arbitrary synthesized `9*x0 + 7*x1` AArch64 stencil `= 236` (`zero_hardcode=1`); OM-2 `requires` traps `exit 109`; `W^X` `rc=88`; `x0` tamper `rc=89`; Linux `strace` `0` `open/openat/unlink` & `0` child `execve`; Cortex-X925 `mmap(PROT_EXEC)` `40 B` AArch64 `fib` `184.2 ns/call`. |
| **E3 · Gate-64 rANS** | `omz_rans.om` | Deterministic 32-bit integer `rANS` (`RANS_L = 2^{23}`, `M = 4096`) coupled to live `Gate 64` stack-arity/sort legality masking + single `3,664 B` W4 Eigen-Droid. | 64-token (`256 B`) program → **`6 B` (`0.75 bits/tok`)**, digest `0x46d8c18affe68e02` bit-identical across Mac, Spark, Pi 5; 32-program batch avg **`22 B`** (`max 30 B`, `32/32` exact); illegal `SORT_SASS` & stack underflow `rc=64`; 1-bit tamper `rc=65`. |
| **E4 · 256 Eigen-Swarm** | `omz_swarm256.om` | `256 × 3,664 B = 937,984 B` (`0.89 MiB`) contiguous L2-resident W4 Eigen-Swarm + Track-3 exact 4-byte carry-accumulator conservation (`0` drift) + exact **24-byte `(x0, x1, x2)` Wormhole Seed** packer/unpacker. | `256/256` buckets verified in 24 B; `1,024`-step carry conservation drift `= 0`; 1-bit `x0` & wrong-droid tamper `rc=89`; live **Spark → Pi 5** 24-byte wire transfer (`SHA-256 bc734cab1b9edf5f8aa39ab200b97db30644a50baf9b81269f8440b8d6117e3e`) unpacked & `x0`-verified on Pi 5 in **`7 µs`**. |
| **E5 · Zero-Bit Attractor** | `omz_mdl_loop.om` + `AlienMdl.lean` | Global MDL thermodynamic functional $J(\text{Basis}, \text{Swarm}, \text{Seeds})$ with strict `ΔJ < 0` macro promotion + **16-byte spec-only Zero-Bit Attractor** (`0` code bits on wire when `x2 = 0`). | 4-epoch MDL collapse `J: 7,525,376 → 7,517,824` (`ΔJ = -7,552`); bloated macro (`ΔJ ≥ 0`) refused; `16 B` (`0` code bits) synthesizes 9 tokens (`x0 = 0xa1593866a2ff8208`); 1-bit `x0` tamper `rc=89`; **Lean 4 `AlienMdl.lean`: `9/9` theorems, `0 sorry`, `0 native_decide`, standard core axioms only (`8/9 []`, `1/9 [propext]`), `2/2` broken-model negative controls proved**. |
| **Gate** | `gate.sh` | Single-command cross-platform E1–E5 verification runner. | Builds and runs all 5 pure-OM-2 binaries + negative controls + Linux `strace` + Cortex-X925 `mmap(PROT_EXEC)` + Lean 4 + Spark `OMK01` archive scan. |

## Usage

```sh
# Full E1–E5 cross-platform gate (Apple Silicon macOS, DGX Spark, or Raspberry Pi 5)
sh tools/omzero/gate.sh
```

## Verified Three-Machine Hardware Receipts (`2026-11-29`)

| Hardware Plane | Static Binary Sizes (`E1 / E2 / E3 / E4 / E5`) | E1 Collapse (`512 → 64`) | E2 Ring `fib(50)` / Dynamic A64 | E3 rANS (`64 tok`) Digest | E4 24-Byte Wormhole Unpack | E5 Zero-Bit Attractor (`16 B`, `0` code bits) | Extra Platform Proofs |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
| **Apple Silicon MacBook** (`Darwin/arm64`) | `49.7K / 49.7K / 33.2K / 49.7K / 33.2K` | `2.03 ms` (`8×`) | **`18 ns/call`** / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`2 µs`** (`x0=0x9d5f21e92b568a80`) | `PASS` (`x0=0xa1593866a2ff8208`) | All E1–E5 negative controls PASS |
| **Spark Host CPU** (`Linux/aarch64`, Cortex-X925) | `24.0K / 24.8K / 10.6K / 20.0K / 8.3K` (`87.5 KB` total, `0` libc) | `2.67 ms` (`8×`) | **`16 ns/call`** / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`2 µs`** (`x0=0x9d5f21e92b568a80`) | `PASS` (`x0=0xa1593866a2ff8208`) | `strace`: `0` `open/unlink`, `0` child `execve`; `40 B` AArch64 `fib` `mmap(PROT_EXEC)` **`184.2 ns/call`**; **Lean 4 `9/9` (`0 sorry`, `0 native_decide`, core axioms only)**; live `OMK01` archive **`186/186` → `178` orbits (`8` collapsed)** |
| **Raspberry Pi 5** (`hub`, `Linux/aarch64`) | Same `87.5 KB` static ELFs (`0` libc) | `3.89 ms` (`8×`) | **`61 ns/call`** / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`7 µs`** (live **Spark → Pi 5** 24 B seed!) | `PASS` (`x0=0xa1593866a2ff8208`) | Cross-LAN 24 B seed `SHA-256` bit-identical (`bc734cab...6117e3e`), unpacked & `x0`-verified in `7 µs` (`< 2 ms` target) |

## Lean 4 Verification Summary (`tools/omzero/AlienMdl.lean`)
- `sorry_count: 0`, `native_decide_count: 0`, `axioms: []` (8 theorems) and `[propext]` (1 theorem: `carry_conservation_step`).
- `broken_model_controls: 2/2` (`neg_ctrl_broken_mdl_allows_bloat`, `neg_ctrl_broken_kraft_refuted`).
