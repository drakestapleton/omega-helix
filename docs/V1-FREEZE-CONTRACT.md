# Omega Helix `v1.0.0` Substrate Freeze & Exit Contract

**Status:** **SUBSTRATE FROZEN AT `v1.0.0`** — **3 of 3 Exit Milestones Complete (`M1`, `M2`, and `M3` Sealed)**
**Current Baseline:** `v1.0.0` (Permanent Maintenance-Only Substrate Freeze)
**Canonical Repo Path:** `docs/V1-FREEZE-CONTRACT.md`
**Pinned Rung-4 Basis:** `RUNG4_BASIS_HASH = 0x949e18774e11f38e` (`Slots 768..783`)
**Public Verified Receipt:** `https://github.com/drakestapleton/omega-helix/releases/tag/v1.0.0`
**Updated:** 2026-11-28

## 1. Mandatory Rule for Automated & Interactive CLI Agents

Every AI coding session (Claude Code, Antigravity, Codex, OMP) operating inside `omega-helix` is bound by this contract:

1. **No Unsolicited Follow-Up Scope:** When a requested milestone or fix passes verification and lands, report the verified receipt and **stop**. Do **not** append speculative menus (*"Two next moves"*, *"Want me to ship Option A?"*, or unrequested side-quests).
2. **Permanent Substrate Freeze (`v1.0.0`):** All three exit milestones (**M1**, **M2**, **M3**) are complete. `omega-helix` is now in **maintenance-only substrate freeze** — only bug fixes and hardware safety patches are permitted; all new feature work moves to downstream workloads.
3. **Zero Re-Architecture:** The sealed `v0.4.0` → `v1.0.0` layers below are final and immutable.

## 2. Sealed Baseline (`v0.4.0` → `v1.0.0` — Permanent Freeze)

| Layer | Canonical Artifact | Sealed Receipt |
| :--- | :--- | :--- |
| Rung-4 Compiler & Stencils (`768..783`) | `tools/omkc/omkc_direct.om` (`PR #65`) | `basis_hash = 0x949e18774e11f38e`; native Spark Cortex-X925 `mmap(PROT_EXEC)` at `565.1 ns/op` (`Slot 783` $\mathbb{F}_{p^8}$) and `448.2 ns/op` (`Slot 782` $3 \times 3$ `MM3`). |
| Formal Algebra & Edge STARK Proofs | `docs/proofs/*.lean` (`PR #56`–`#67`) | 47+ kernel-checked theorems on Spark Lean 4.36.0 (`sorry_count = 0`, `native_decide_count = 0`, standard core axioms only), including `OmkpV2StarkEdge.lean` (`5/5` PASS). |
| **M1 (Sealed `v0.4.2`)** — Zero-Trust `OMKP v2` STARK Edge | `tools/omkc/omkp_v2_prover.om` (25 KB ELF) + `tools/omkc/omega_edge.om` (50 KB ELF, `PR #67` / `49b3b35`) | `100,381 B` `flags = 0x05` STARK (`0 B` raw trace, 68 queries, 340 Poseidon2 Merkle paths, 272 FRI colinearity checks, 68 AIR quotient checks, 102-bit proven / 204-bit conjectured) verified cross-LAN on Pi 5 `192.168.1.192:9490`. |
| **M2 (Sealed `v0.5.0`)** — Bare-Metal GB10 VFIO Silicon Closure | `/boot/initrd.img-7.0.0-1019-nvidia.iort` + `omega-vfio-compute` (`PR #69` / `dd4eff7` / `e9ce0b0`) | `ACPI: Table Upgrade: override [IORT-MEDTEK-MTKSGI  ]` (`direct-relaxable` on group 20, stock `initrd` untouched, `efivarfs ro`); zero-driver `vfio-pci` (`/dev/vfio/20`) 48-SM / 384-warp `OMMA_SP_168128` at **`936.32 TFLOP/s`** (`XID_DELTA = 0`, `DMESG_FAULTS = 0`) → `15 ms` `OMKP v2` STARK → `60.43 ms` `HTTP 200` (`accepted:3`, 4/4 `403` negative controls `dropped:8`) on `192.168.1.192:9490`. |
| **M3 (Sealed `v1.0.0`)** — Sovereign End-to-End Workload Closure | `evidence/v1.0.0-sovereign-science-council/RECEIPT.md` + `https://github.com/drakestapleton/omega-helix/releases/tag/v1.0.0` | Real `3 × 3,664 B` `OLLMSP02` W4 Science Council strands (`sci_physics`, `sci_math`, `sci_verify`; 1-bit tamper `rc=61`) + live 48-SM / 384-warp GB10 `/dev/vfio/20` execution (`936.30 TFLOP/s`, `d0=0x4a2000a0`, `XID_DELTA=0`, `DMESG_FAULTS=0`) bound into `flags=0x05` `OMKP v2` STARK (`10 ms` prove, `61.90 ms` `HTTP 200` + `5/5` `HTTP 403` negative controls on Pi 5 `:9490`, LAN-only UFW `192.168.1.0/24`) + public GET-only receipt `HTTP 200` on `the forge site`. |

## 3. Exit Milestones to `v1.0.0` (All Complete — Substrate Frozen)

| Milestone | Status | Target Tag | Exact Exit Criterion | Reboot Required |
| :--- | :--- | :--- | :--- | :--- |
| **M1 — Zero-Trust Wire Proof Closure** | **DONE (`49b3b35`)** | `v0.4.2` | Sealed in PR #67 (`085f91e` / `ef82307`), `evidence/v0.4.2-omkp-v2-stark/RECEIPT.md`. | None |
| **M2 — Bare-Metal GB10 VFIO Silicon Closure** | **DONE (`dd4eff7`)** | `v0.5.0` | Sealed in PR #69 (`dd4eff7` / `e9ce0b0`), `evidence/v0.5.0-gb10-vfio-stark/RECEIPT.md`. | Completed |
| **M3 — Sovereign End-to-End Workload Closure** | **DONE (`v1.0.0`)** | `v1.0.0` | Sealed in `evidence/v1.0.0-sovereign-science-council/RECEIPT.md` + public `https://github.com/drakestapleton/omega-helix/releases/tag/v1.0.0`, substrate permanently frozen. | Completed |

## 4. Explicit Non-Goals (Hard Rejects Before & After `v1.0.0`)

1. **No Rung-4 Slot Creep (`> 783`):** `Slots 768..783` and `RUNG4_BASIS_HASH = 0x949e18774e11f38e` are frozen. Do not allocate `Slot 784+`, invent a "Rung-5" tier, or mutate `m_pop` / `m_push` / `m_sort`.
2. **No Impure Language or Runtime Drift:** Zero C, zero `gcc`/`clang`, zero Python, zero `libc`, zero CUDA/PTX, and zero `nvidia.ko` in shipped binaries. All deliverables compile strictly via `omc` from pure seeded `OM-2` (`.om`) with `<= 4` parameters per function and flattened local expressions.
3. **No New Proof Systems or Wire Versions Beyond `OMKP v2`:** `flags = 0x03` and `flags = 0x05` are final. Do not propose Groth16/PLONK/recursive SNARK wrappers, `OMKP v3`, TLS stack rewrites, or multi-node consensus protocols inside `omega-helix`.
4. **No Speculative Refactors or Benchmark Churn:** Do not split `omkc_direct.om`, `omkp_v2_prover.om`, or `omega_edge.om` into multi-file frameworks, add CLI subcommands, or re-run microbenchmarks on already-sealed releases.

## 5. Non-Negotiable Hardware & Kernel Safety Guardrails

- **Quarantined Kernel Module (`RCCA-SPARK-DMA-UAF-20261126`):** `aien_gpu.ko` (`/dev/aien-gpu`) is quarantined (`chmod 000`). **Never** suggest, rebuild, `chmod`, or `insmod` `aien_gpu.ko`.
- **DGX Spark (`spark-b87b`) Firmware & MMIO Invariants:** Never read or map `0x06000000`–`0x0600FFFF` (eSPI MMIO watchdog reboot hazard); keep `/sys/firmware/efi/efivars` mounted read-only (`ro`); never invoke `efibootmgr`, `fwupd`, or GPU SPI flash writes; never reboot or rebind PCI devices without explicit owner approval in the current turn.
- **Raspberry Pi 5 (`192.168.1.192`) Ingress Isolation:** Keep `:9490` UFW-restricted to `192.168.1.0/24` and never disrupt live public web `:80` / `:443` traffic.
