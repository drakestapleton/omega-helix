# Omega Helix `v1.0.0` Substrate Freeze & Exit Contract

**Status:** Active Scope Lock — **2 of 3 Exit Milestones Complete (`M1` Sealed at `v0.4.2`, `M2` Sealed at `v0.5.0`)**
**Current Baseline:** `v0.5.0` (Bare-Metal GB10 VFIO Silicon Closure)
**Pinned Rung-4 Basis:** `RUNG4_BASIS_HASH = 0x949e18774e11f38e` (`Slots 768..783`)
**Updated:** 2026-11-28

## 1. Mandatory Rule for Automated & Interactive CLI Agents

Every AI coding session (Claude Code, Antigravity, Codex, OMP) operating inside `omega-helix` is bound by this contract:

1. **No Unsolicited Follow-Up Scope:** When a requested milestone or fix passes verification and lands, report the verified receipt and **stop**. Do **not** append speculative menus (*"Two next moves"*, *"Want me to ship Option A?"*, or unrequested `v0.4.x` / `v0.5.x` side-quests).
2. **Closed Substrate Scope:** Only **M3 (`v1.0.0`)** in Section 3 remains before full substrate freeze. Any work outside M3 is **out of scope** unless explicitly directed in writing by the repository owner.
3. **Post-`v1.0.0` Freeze:** Once `v1.0.0` is tagged, `omega-helix` enters **maintenance-only substrate freeze** (bug fixes and hardware safety patches only; all new work moves to downstream workloads).

## 2. Sealed Baseline (`v0.4.0` → `v0.4.2` — Already Done, Do Not Re-Architect)

| Layer | Canonical Artifact | Sealed Receipt |
| :--- | :--- | :--- |
| Rung-4 Compiler & Stencils (`768..783`) | `tools/omkc/omkc_direct.om` (`PR #65`) | `basis_hash = 0x949e18774e11f38e`; native Spark Cortex-X925 `mmap(PROT_EXEC)` at `565.1 ns/op` (`Slot 783` $\mathbb{F}_{p^8}$) and `448.2 ns/op` (`Slot 782` $3 \times 3$ `MM3`). |
| Formal Algebra & Edge STARK Proofs | `docs/proofs/*.lean` (`PR #56`–`#67`) | 47+ kernel-checked theorems on Spark Lean 4.36.0 (`sorry_count = 0`, `native_decide_count = 0`, standard core axioms only), including `OmkpV2StarkEdge.lean` (`5/5` PASS). |
| **M1 (Sealed `v0.4.2`)** — Zero-Trust `OMKP v2` STARK Edge | `tools/omkc/omkp_v2_prover.om` (25 KB ELF) + `tools/omkc/omega_edge.om` (50 KB ELF, `PR #67` / `49b3b35`) | `100,381 B` `flags = 0x05` STARK (`0 B` raw trace, 68 queries, 340 Poseidon2 Merkle paths, 272 FRI colinearity checks, 68 AIR quotient checks, 102-bit proven / 204-bit conjectured) proved in `16 ms` on Spark and verified cross-LAN in `59.72 ms` on Pi 5 `192.168.1.192:9490` (`flags = 0x03` preserved at `2.29 ms`; 4/4 `HTTP 403` negative controls `Gates 85..87` verified). |
| **M2 (Sealed `v0.5.0`)** — Bare-Metal GB10 VFIO Silicon Closure | `evidence/v0.5.0-gb10-vfio-stark/RECEIPT.md` + `iort.aml` (`3,904 B`) one-shot initrd override | Live `spark-b87b` ACPI IORT override (`RMR_NODE idx=50 flags=0x00000011`, `direct-relaxable` on IOMMU group `20`, `efivarfs ro`, stock initrd byte-identical); `000f:01:00.0` bound to `vfio-pci` (zero `nvidia.ko`); `omega-vfio-probe` PASS + `omega-vfio-compute` `ALL_PASS` (`M16` `0x16c0ffee` + 48-SM `OMMA_SP_168128` at `936.32 TFLOP/s`, `XID_DELTA=0`, `DMESG_FAULTS=0`); live `flags=0x05` `OMKP v2` STARK verified `HTTP 200` (`60.43 ms`) + 4/4 `HTTP 403` negative controls on `192.168.1.192:9490/omkp`. |

## 3. Exit Milestones to `v1.0.0`

| Milestone | Status | Target Tag | Exact Exit Criterion | Reboot Required |
| :--- | :--- | :--- | :--- | :--- |
| **M1 — Zero-Trust Wire Proof Closure** | **DONE (`49b3b35`)** | `v0.4.2` | Sealed in PR #67 (`085f91e` / `ef82307`), `evidence/v0.4.2-omkp-v2-stark/RECEIPT.md`. | None |
| **M2 — Bare-Metal GB10 VFIO Silicon Closure** | **DONE (`v0.5.0`)** | `v0.5.0` | Sealed in `evidence/v0.5.0-gb10-vfio-stark/RECEIPT.md` (live ACPI IORT `direct-relaxable`, zero `nvidia.ko` `/dev/vfio/20`, 48-SM GB10 `ALL_PASS` at `936.32 TFLOP/s`, `XID_DELTA=0`, `DMESG_FAULTS=0`, live Pi 5 `:9490` `OMKP v2` STARK `HTTP 200` + 4/4 `HTTP 403`). | Completed |
| **M3 — Sovereign End-to-End Workload Closure** | **FINAL (`v1.0.0` Freeze)** | `v1.0.0` | Execute one production sovereign workload end-to-end over the M1 + M2 pipe — either an `OLLMSP02` W4 `.omk` Science Council inference or a deterministic `omega-verdant` Prism synthesis — emitting a public `OMKP v2` receipt on `interplane.io`, then tag `v1.0.0` and freeze the substrate. | No |

## 4. Explicit Non-Goals (Hard Rejects Before & After `v1.0.0`)

1. **No Rung-4 Slot Creep (`> 783`):** `Slots 768..783` and `RUNG4_BASIS_HASH = 0x949e18774e11f38e` are frozen. Do not allocate `Slot 784+`, invent a "Rung-5" tier, or mutate `m_pop` / `m_push` / `m_sort`.
2. **No Impure Language or Runtime Drift:** Zero C, zero `gcc`/`clang`, zero Python, zero `libc`, zero CUDA/PTX, and zero `nvidia.ko` in shipped binaries. All deliverables compile strictly via `omc` from pure seeded `OM-2` (`.om`) with `<= 4` parameters per function and flattened local expressions.
3. **No New Proof Systems or Wire Versions Beyond `OMKP v2`:** `flags = 0x03` and `flags = 0x05` are final. Do not propose Groth16/PLONK/recursive SNARK wrappers, `OMKP v3`, TLS stack rewrites, or multi-node consensus protocols inside `omega-helix`.
4. **No Speculative Refactors or Benchmark Churn:** Do not split `omkc_direct.om`, `omkp_v2_prover.om`, or `omega_edge.om` into multi-file frameworks, add CLI subcommands not required by M2–M3, or re-run microbenchmarks on already-sealed PRs.

## 5. Non-Negotiable Hardware & Kernel Safety Guardrails

- **Quarantined Kernel Module (`RCCA-SPARK-DMA-UAF-20261126`):** `aien_gpu.ko` (`/dev/aien-gpu`) is quarantined (`chmod 000`). **Never** suggest, rebuild, `chmod`, or `insmod` `aien_gpu.ko`. The sole sanctioned `000f:01:00.0` unblock is the userspace `initrd` `iort.aml` override (`omega-iort-patch`).
- **DGX Spark (`spark-b87b`) Firmware & MMIO Invariants:** Never read or map `0x06000000`–`0x0600FFFF` (eSPI MMIO watchdog reboot hazard); keep `/sys/firmware/efi/efivars` mounted read-only (`ro`); never invoke `efibootmgr`, `fwupd`, or GPU SPI flash writes; never reboot or rebind PCI devices without explicit owner approval in the current turn.
- **Raspberry Pi 5 (`192.168.1.192`) Ingress Isolation:** Keep `:9490` UFW-restricted to `192.168.1.0/24` and never disrupt live `interplane.io` `:80` / `:443` traffic during M2 testing.