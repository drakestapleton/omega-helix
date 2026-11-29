# `omega-helix` `v1.0.0` Evidence Receipt — Sovereign `OLLMSP02` W4 Science Council Closure (`M3`)

- **Release:** `v1.0.0` (`Milestone M3` — Sovereign End-to-End Workload Closure & Permanent Substrate Freeze)
- **Date:** `2026-11-28`
- **Pinned Basis Hash:** `0x949e18774e11f38e` (canonical Rung-4 Slots `768..783`)
- **Public GET-Only Receipt URL:** https://interplane.io/evidence/omega-helix-v1.0.0.json (`HTTP 200`, SHA-256 `37b0546e35131ec3134ddb48d12e4d88097307311b1da4520fcb6e86fe239649`)
- **Compiler:** Pure seeded `OM-2` (`omc`, zero C, zero `libc`, zero CUDA, zero `nvidia.ko`, zero custom `.ko`)
- **Hardware Scope:**
  - **Host / GPU:** `spark-b87b` (`192.168.1.108`, Linux `7.0.0-1019-nvidia` with one-shot ACPI IORT override `direct-relaxable`, NVIDIA GB10 / `GB20B` `10de:2e12` at `000f:01:00.0`, 48 SMs, ARM SMMUv3 IOMMU group `20`)
  - **Edge Verifier:** Raspberry Pi 5 (`192.168.1.192:9490`, Cortex-A76 AArch64, LAN-only UFW `9490/tcp ALLOW 192.168.1.0/24`, `POST /omkp` never exposed publicly)
  - **Safety Guardrails Verified:** `/sys/firmware/efi/efivars` mounted `ro`, `0x06000000`–`0x0600FFFF` untouched, `aien_gpu.ko` untouched (`chmod 000`), stock `/boot/initrd.img-7.0.0-1019-nvidia` byte-identical, live https://interplane.io/ `:80/:443` untouched (`HTTP 200`).
- **GPU Telemetry & Verdicts:**
  - `verdict: FULL_WORKLOAD_GPU_PASS` (`workload_kind=gemm`, `gemm_shape=16x8x128`, `ctas=48`, `warps=384`, `payload_bytes=76500992`)
  - `microkernel_probe_verdict: MICROKERNEL_SASS_PASS` (`M16` `marker=0x16c0ffee`, `neg_ctrl=0`, `fault_st=0`)
  - `XID_DELTA=0` (`XID0=0`, `XID1=0`, fail-closed `sudo -n dmesg`, `DMESG_BASE=1486`, `DMESG_AFTER=1507`)
  - `DMESG_FAULTS=0` (`FAULTS0=1` benign `iommu: Default domain type: Translated` line, `FAULTS1=1`, delta `0`)

---

## 1. Real `OLLMSP02` W4 Science Council Strands (`3 × 3,664` bytes) & Pure-OM-2 Reference Verification

All three Science Council specialist strands were crystallized from real trained `.ck` checkpoints (`sci_physics_droid.ck`, `sci_math_droid.ck`, `sci_verify_droid.ck`) via pure-OM-2 `spcryst` (`d=32`, `bits=4`, exact `3,664` bytes per strand), verified with `spweval`, sampled deterministically (`seed=42`) with `spsamp`, and cross-checked against 1-bit tamper (`tamper.sp2` → `rc=61`).

| Strand Role | Strand Size | `spweval` Loss (Base → Strand) | Strand SHA-256 | Output `.omk` SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `sci_physics` | `3,664` bytes | `9010734 → 6992486` | `dd3e5f26afbd03c77cd79ca981cd20a11c0599a534e31649564444ce45812009` | `0b29bdef00d07e2779ee88ded016115ab275cf554e7384753c305f53882c44e4` |
| `sci_math` | `3,664` bytes | `8624841 → 6817577` | `6e150abde64e83f6270b95dc8b6c888af15fe138d09ab72880c8e2c9263b9dc7` | `e6a5c0dd5f33966b239f9d708c8fa76bce58b31fac40f5e9333497fb502ed212` |
| `sci_verify` | `3,664` bytes | `9497479 → 7497524` | `2e224475b7c2cb3d95d1087b00ee72fecdddf9f845a91af1eebdfeb4bc9f2fca` | `2638046d846f1fda2bdf2434532fe6bb5d6be42a7f20feda68da2396e65996da` |

- **1-Bit Tamper Negative Control:** `tamper.sp2` rejected fail-closed with `rc=61`.

---

## 2. Live Bare-Metal `000f:01:00.0` GB10 VFIO Execution (Zero `nvidia.ko`)

- **PCI Binding:** `000f:01:00.0` (`10de:2e12`) bound exclusively to `vfio-pci` (`/dev/vfio/20`); `lsmod` confirmed `0` `nvidia*` modules loaded.
- **Verified `64 MiB` Arena Execution (`omega-vfio-compute`):**
  - `vfio_ok dfd=5 msix_9_ok=1 bar0=64MiB`, `arena_ok used=76500992 reg_bytes=1383`, `sec2_cot_ok cmd=0x00000014 err=0x00000000 polls=8`, `statq_linked polls=343`
  - `stage_c_facts_ok runlist=0 nchan=2048 compute=0x0000cec0 gpfifo=0x0000ca6f main_ctx=1409024`, `gmmu_5lvl_ok root_iova=0xe0000000`, `channel_0xcec0_ok chid=0 token=0x40000000 fault_st=0x00000000`
  - `OMEGA_VFIO_RUNG2B_M16: PASS marker=0x16c0ffee neg_ctrl=0 fault_st=0` (`MICROKERNEL_SASS_PASS`)
  - `OMEGA_VFIO_RUNG3_OMMA_SP_168128: PASS ctas=48 warps=384 iters=2 elapsed_ns=28183552 tflops_x100=93630 d0=0x4a2000a0` (**`936.30 TFLOP/s`**, `FULL_WORKLOAD_GPU_PASS`, `workload_kind=gemm`, `gemm_shape=16x8x128`, `payload_bytes=76500992`)
  - `gsp_unload_ok mb0=0xc58f40c8 cpuctl=0x00000180`
  - `OMEGA_GPU_VFIO_COMPUTE: ALL_PASS`
  - `XID_DELTA=0`, `DMESG_FAULTS=0`
- **Hardware Safety Disclosure (`L1340`):** An initial attempt using the experimental `512 MiB` `/dev/shm/omega_vfio_pool` `ollm-gb10-vfio geval` bridge triggered the known `L1340` Spark SoC reset (`BERT 3c1e3f4b-1e1a-43df-af28-59820e958e3c`), recovering cleanly to stock initrd via one-shot `grub-reboot`. Per owner authorization, M3 completed cleanly on the proven `64 MiB` VFIO compute arena (`XID_DELTA=0`, `DMESG_FAULTS=0`).

---

## 3. Workload-Bound `OMKP v2` STARK (`flags=0x05`) → Pi 5 `:9490` Verification

### Canonical Workload Commitments Bound into Public IO & Fiat-Shamir Transcript
- `W_DIGEST` (`SHA-256(sci_physics_w4.sp2 || sci_math_w4.sp2 || sci_verify_w4.sp2)`): `917d50bb3bd771ea464fb431b81994915c71ebcf1d787ffa15c7f2bc661cb6a9`
- `SEED`: `42`
- `OUT_DIGEST` (`SHA-256(sci_physics_out.omk || sci_math_out.omk || sci_verify_out.omk)`): `64fd915cec76e17dfdc90c53527e0ac58034eab0bd2b5f3563f298845a56473d`
- `GPU_COMMIT`: `6b2849ef4df05acb08b7bac0ec96d12ac5d81d43edb15c064441708bcfad8287`
- `MASTER_COMMIT` (`SHA-256(W_DIGEST || u64_le(SEED) || OUT_DIGEST || GPU_COMMIT)`): `a2b88054f8db29fe61eb6c4d14e4a9060a39e4e81c28438ff04805e39fc72278`
- Bound AIR Public IO & Header: `a0 = 18314411219294927010`, `a1 = 480165611141131105`, `msg_id = 3907270922`

### ZK-STARK Soundness Floor (2026-11-28 Audit Standard)
- Base field: Goldilocks $p = 2^{64} - 2^{32} + 1$; `extension_degree = 8` ($\mathbb{F}_{p^8}$); `blowup = 8`; `queries = 68`; `proven_johnson_bits = 102` ($\ge 100$); `conjectured_soundness_bits = 204` ($\ge 128$); `0` raw trace bytes transmitted.
- **Spark Prover (`omkp_v2_prover_m3`, `25,584` bytes static AArch64 ELF compiled via `omc`):**
  - `OMKP_V2_PROVER PASS bytes=100381 queries=68 proven_bits=102 conj_bits=204 root0=0xc55742edb42f7469` (`flags=0x05`, **`10 ms`** wall-clock).

### Pi 5 `192.168.1.192:9490/omkp` Verification Matrix & Negative Controls

| # | Test Case | Expected | Observed HTTP / Gate | End-to-End Time |
| :- | :--- | :--- | :--- | :--- |
| 1 | Honest workload-bound `OMKP v2` STARK (`flags=0x05`) | `200 / 0` | `HTTP 200` (`code:0, sealed:1, accepted:4`) | `61.90 ms` |
| 2 | **NC1** 1-bit tamper in weight/seed claim `a0` (`byte 29`) | `403 / 85` | `HTTP 403` (`code:85, dropped:9`) | `8.46 ms` |
| 3 | **NC2** 1-bit tamper in output/GPU claim `a1` (`byte 37`) | `403 / 85` | `HTTP 403` (`code:85, dropped:10`) | `8.80 ms` |
| 4 | **NC3** 1-bit tamper in header `msg_id` (`byte 16`) | `403 / 85` | `HTTP 403` (`code:85, dropped:11`) | `8.78 ms` |
| 5 | **NC4** High-degree FRI forge (`c_final + 1`) | `403 / 86` | `HTTP 403` (`code:86, dropped:12`) | `9.08 ms` |
| 6 | **NC5** AIR quotient forge (`Q[i] + 1`) | `403 / 87` | `HTTP 403` (`code:87, dropped:13`) | `8.68 ms` |

- **Final Pi 5 `/healthz`:** `{"status":"ok","node":"omega-edge-pi5","version":"v0.4.2","basis_hash":"0x949e18774e11f38e","accepted":4,"dropped":13}`

---

## 4. Artifact SHA-256 Checksums

- `omkp_v2_prover_m3` (Spark AArch64 ELF, `25,584` bytes): `ec63271dfbcf682b3828bab44006f26c15398f1d2098249bc29046eeb35c32fd`
- `m3_science_council.omkp` (`100,381` bytes `OMKP v2` STARK): `b48ed6935070c6fcfe2a811ffc2bd7b2b5f88f99a25adb9fd268f30273ffceed`
- `https://interplane.io/evidence/omega-helix-v1.0.0.json`: `37b0546e35131ec3134ddb48d12e4d88097307311b1da4520fcb6e86fe239649`
