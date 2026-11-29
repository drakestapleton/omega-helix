# `tools/omzero` — Protocol Omega-Zero (Complete Epochs E1–E5, Pure Seeded OM-2 + Lean 4)

**What this unlocks:** Instead of shipping unseen programs as text files, unpacking them through a compiler, and paying OS process-launch overhead, Protocol Omega-Zero collapses equivalent pure-Goldilocks algorithms into one fastest normal form (E1), executes synthesized AArch64 stencils inside a strict two-phase `W^X` ring (E2), compresses tokens through Gate-64-masked integer `rANS` (E3), stores a **compressed** 256-specialist Eigen-Swarm archive (`937,984 B = 0.89 MiB`) in L2 to generalize to **unseen, out-of-catalogue programs** as a **24-byte register triple `(x0, x1, x2)`** (E4), and collapses 100%-accurate contracts to a **16-byte spec with zero code bits on the wire**, sealed by Lean 4 proofs (E5).

`omega-helix v1.0.0` remains completely untouched and frozen; `tools/omzero/` is 100% pure seeded `OM-2` (zero C, zero `libc`, zero Python in all runtime binaries), bit-identical across Apple Silicon macOS (`target a64macos`), Spark Grace CPU (`Linux/aarch64`), and Raspberry Pi 5 (`hub`, `Linux/aarch64`).

## Architectural Scope & Baseline Boundaries (Peer-Review Framing Discipline)

1. **Out-of-Catalogue Synthesis vs. Known-Vault Lookup:** If all `~28,000` orbits are *already* stored on the receiver, a **15-bit (`2-byte`) dictionary table index** beats a `24-byte` Wormhole seed and requires zero neural weights. The `24-byte` `(x0, x1, x2)` Wormhole seed and `0.89 MiB` compressed Eigen-Swarm archive target **generalization to unseen, out-of-catalogue programs** where a static lookup table has `0%` recall.
2. **Compressed Archive vs. Active L2 Working Set:** `937,984 B` (`256 × 3,664 B`) is the **compressed** W4 archive (`27.3×–37.9×`); expanding all 256 specialists simultaneously requires `~24–34 MiB` (plus `7.16 MiB` if 4-byte training carry accumulators are kept resident). Inference keeps `4 B` carry accumulators strictly in offline training DRAM and stream-expands at most `N = 8` routed specialists (`880 KiB`; see `OMTENSOR-OS v1.1`).
3. **Packed Bytes vs. Entropy-Coded Baseline & Derived vs. Measured Bounds:**
   - `560 B` (`448` fixed 10-bit tokens) is `1.493 bits/orig-byte` **before** entropy coding; `0.501 bits/orig-byte` is **`188 B` after `rANS` / arithmetic coding** (`Duda 2013`). Downstream compression gains are measured against the **`188 B` entropy-coded baseline**, not `560 B`.
   - The $2^{18}/2^{512} = 2^{-494}$ figure for 512-bit `OMH08` is a **derived Schwartz–Zippel algebraic bound** (`Schwartz 1980`, `Zippel 1979`) conditioned on degree $\le 262,144$, prime Goldilocks field $p = 2^{64} - 2^{32} + 1$, and **verifier-secret independent probes** — never an empirical collision measurement, and scoped strictly to the pure Goldilocks algebraic fragment (`Slots 772..783`, not wrapping `u32`/`u64` integer division).
4. **Honest Syscall & Latency Comparisons:**
   - On 64-bit ARM Linux (`aarch64`), legacy x86 `open`/`unlink` syscalls do not exist (`openat`/`unlinkat` are used). `gate.sh` audits **unfiltered `strace -f`** across all of `open/openat/openat2/unlink/unlinkat/execve/execveat/clone/clone3/fork/vfork` and reports total syscall counts.
   - `omz_ring` (`16 ns/call`) eliminates **cold `omrun` process + compile launch (`1–51 ms`)**; compared apples-to-apples against a **plain resident native function pointer (`~2–4 ns/call`)** on the same arithmetic workload (`9*x0 + 7*x1`), the ring adds ~12–14 ns of `W^X` seal/dispatch verification overhead. Live silicon execution in `gate.sh` uses strict two-phase `W^X` (`mmap(PROT_READ|PROT_WRITE)` → write → `mprotect(PROT_READ|PROT_EXEC)` → ARM64 `__clear_cache`, zero `RWX`).

## Deliverables (All 5 Epochs Complete)

| Epoch | File | Pure-OM-2 / Formal Mechanism | Fail-Closed Verification Gates |
| --- | --- | --- | --- |
| **E1 · Quotient Sieve** | `omz_quotient.om` | 512-bit Goldilocks $\mathbb{F}_{p^8} = \mathbb{F}_p[u]/(u^8-7)$ (`OMH08`, derived Schwartz–Zippel bound $\le 2^{-494}$ under secret probes on pure Goldilocks fragment) + min-cycle orbit table + `OMK01` manifest scanner. | `6/6` commutative/algebraic merges + min-cycle promotions; `96/96` held-out concrete vectors (`0` false merges); `8/8` 1-bit semantic mutation splits; bad `OMK01` magic `rc=61`; `512 → 64` (`8×`) batch collapse. |
| **E2 · Zero-File Ring** | `omz_ring.om` | 16-slot `W^X` ring (`FREE → WRITING → SEALED_EXEC → ZEROED`) with `cpufence`, 64-bit `x0` seal, direct AArch64 + GPU binary twin stencil emission (copy-and-patch, `Xu & Kjolstad 2021`), **AND** pure-OM-2 dynamic AArch64 register-machine executor (`ring_exec_a64_slot`, zero hardcoding). | `fib 50 = 12586269025`, `primes 50000 = 5133`; arbitrary synthesized `9*x0 + 7*x1` AArch64 stencil `= 236` (`zero_hardcode=1`); OM-2 `requires` traps `exit 109`; `W^X` `rc=88`; `x0` tamper `rc=89`; unfiltered Linux `strace -f` `openat/unlinkat=0` & `child_spawn=0`; strict `RW → mprotect(RX) + __clear_cache` `40 B` AArch64 `fib` silicon check. |
| **E3 · Gate-64 rANS** | `omz_rans.om` | Deterministic 32-bit integer `rANS` (`Duda 2013`, `RANS_L = 2^{23}`, `M = 4096`) coupled to live `Gate 64` stack-arity/sort legality masking + single `3,664 B` W4 Eigen-Droid. | 64-token (`256 B`) program → **`6 B` (`0.75 bits/tok`)**, digest `0x46d8c18affe68e02` bit-identical across Mac, Spark, Pi 5; 32-program batch avg **`22 B`** (`max 30 B`, `32/32` exact); illegal `SORT_SASS` & stack underflow `rc=64`; 1-bit tamper `rc=65`. |
| **E4 · 256 Eigen-Swarm** | `omz_swarm256.om` | `256 × 3,664 B = 937,984 B` (`0.89 MiB`) **compressed** L2 W4 archive (out-of-catalogue synthesis; 4-byte carry accumulators strictly offline training) + Track-3 carry conservation (`0` drift) + 24-byte `(x0, x1, x2)` Wormhole Seed packer/unpacker. | `256/256` buckets verified in 24 B; `1,024`-step carry conservation drift `= 0`; 1-bit `x0` & wrong-droid tamper `rc=89`; live **Spark → Pi 5** 24-byte wire transfer (`SHA-256 bc734cab...6117e3e`) unpacked & `x0`-verified on Pi 5 in **`7 µs`**. |
| **E5 · Zero-Bit Attractor** | `omz_mdl_loop.om` + `AlienMdl.lean` | Global MDL thermodynamic functional $J(\text{Basis}, \text{Swarm}, \text{Seeds})$ (`Rissanen 1978`) with strict `ΔJ < 0` macro promotion + **16-byte spec-only Zero-Bit Attractor** (`0` code bits on wire when `x2 = 0`). | 4-epoch MDL collapse `J: 7,525,376 → 7,517,824` (`ΔJ = -7,552`); bloated macro (`ΔJ ≥ 0`) refused; `16 B` (`0` code bits) synthesizes 9 tokens (`x0 = 0xa1593866a2ff8208`); 1-bit `x0` tamper `rc=89`; **Lean 4 `AlienMdl.lean`: `9/9` theorems, `sorry_count: 0`, `native_decide_count: 0`, `axioms: [propext]`, `2/2` broken-model negative controls refuted**. |
| **Gate** | `gate.sh` | Single-command cross-platform E1–E5 verification runner. | Builds and runs all 5 pure-OM-2 binaries + negative controls + unfiltered Linux `strace -f` + strict `RW → RX + __clear_cache` silicon execution + Lean 4 + Spark `OMK01` archive scan. |

## Usage

```sh
# Full E1–E5 cross-platform gate (Apple Silicon macOS, DGX Spark, or Raspberry Pi 5)
sh tools/omzero/gate.sh
```

## Verified Three-Machine Hardware Receipts (`2026-11-29`)

| Hardware Plane | Static Binary Sizes (`E1 / E2 / E3 / E4 / E5`) | E1 Collapse (`512 → 64`) | E2 Ring `fib(50)` / Dynamic A64 | E3 rANS (`64 tok`) Digest | E4 24-Byte Wormhole Unpack | E5 Zero-Bit Attractor (`16 B`, `0` code bits) | Extra Platform Proofs |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
| **Apple Silicon MacBook** (`Darwin/arm64`) | `49.7K / 49.7K / 33.2K / 49.7K / 33.2K` | `2.03 ms` (`8×`) | **`18 ns/call`** / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`2 µs`** (`x0=0x9d5f21e92b568a80`) | `PASS` (`x0=0xa1593866a2ff8208`) | All E1–E5 negative controls PASS |
| **Spark Host CPU** (`Linux/aarch64`, Cortex-X925) | `24.0K / 24.8K / 10.6K / 20.0K / 8.3K` (`87.5 KB` total, `0` libc) | `2.67 ms` (`8×`) | **`16 ns/call`** *(vs `1–51 ms` cold `omrun`, `~2–4 ns` resident fn ptr)* / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`2 µs`** (`x0=0x9d5f21e92b568a80`) | `PASS` (`x0=0xa1593866a2ff8208`) | Unfiltered `strace -f`: `openat/unlinkat=0`, `child_spawn=0`; strict `RW → mprotect(RX) + __clear_cache` `40 B` AArch64 `fib` silicon PASS; **Lean 4 `9/9` (`sorry_count: 0`, `native_decide_count: 0`, `axioms: [propext]`)**; live `OMK01` archive **`186/186` → `178` orbits (`8` collapsed)** |
| **Raspberry Pi 5** (`hub`, `Linux/aarch64`) | Same `87.5 KB` static ELFs (`0` libc) | `3.89 ms` (`8×`) | **`61 ns/call`** / `PASS` (`236`) | **`6 B`**, `0x46d8c18affe68e02` | **`7 µs`** (live **Spark → Pi 5** 24 B seed!) | `PASS` (`x0=0xa1593866a2ff8208`) | Cross-LAN 24 B seed `SHA-256` bit-identical (`bc734cab...6117e3e`), unpacked & `x0`-verified in `7 µs` (`< 2 ms` target) |

## Lean 4 Verification Summary (`tools/omzero/AlienMdl.lean`)
- `sorry_count: 0`, `native_decide_count: 0`, `axioms: [propext]` (`8/9` axiom-free `[]`, `1/9` `[propext]` for `carry_conservation_step`).
- Broken-model negative controls (`2/2` refuted): `neg_ctrl_broken_mdl_allows_bloat`, `neg_ctrl_broken_kraft_refuted`.

## Foundational Prior Art
- **Polynomial Identity Testing:** J. T. Schwartz (1980), *JACM* 27(4); R. Zippel (1979), *EUROSAM '79*.
- **Asymmetric Numeral Systems (`rANS`):** J. Duda (2013), arXiv:1311.2540.
- **Copy-and-Patch Compilation:** H. Xu & F. Kjolstad (2021), *OOPSLA '21*.
- **Proof-Carrying Code:** G. C. Necula (1997), *POPL '97*.
- **Keyed Cryptographic MACs:** M. Bellare, R. Canetti & H. Krawczyk (1996), *CRYPTO '96*.
- **Minimum Description Length:** J. Rissanen (1978), *Automatica* 14(5).
