# `omega-helix` `v0.5.0` Evidence Receipt — Bare-Metal GB10 VFIO Silicon Closure (`M2`)

- **Release:** `v0.5.0` (`Milestone M2` — Bare-Metal GB10 `000f:01:00.0` VFIO Silicon Closure → Live Cross-LAN `OMKP v2` STARK Verification)
- **Date:** `2026-11-28`
- **Pinned Basis Hash:** `0x949e18774e11f38e` (canonical Rung-4 Slots `768..783`)
- **Compiler:** Pure seeded `OM-2` (`omc`, zero C, zero `libc`, zero CUDA, zero `nvidia.ko`, zero custom `.ko`)
- **Hardware Scope:**
  - **Host / GPU:** `spark-b87b` (`192.168.1.108`, Linux `7.0.0-1019-nvidia`, NVIDIA GB10 / `GB20B` `10de:2e12` at `000f:01:00.0`, 48 SMs, ARM SMMUv3 IOMMU group `20`)
  - **Edge Verifier:** Raspberry Pi 5 (`192.168.1.192:9490`, Cortex-A76 AArch64, LAN-only UFW `192.168.1.0/24 -> 9490/tcp`)
  - **Safety Guardrails Verified:** `/sys/firmware/efi/efivars` mounted `ro` (zero `efibootmgr` / `fwupd` / NVRAM / SPI writes), `0x06000000`–`0x0600FFFF` untouched, `aien_gpu.ko` untouched (`RCCA-SPARK-DMA-UAF-20261126` quarantine honored), stock `/boot/initrd.img-7.0.0-1019-nvidia` byte-identical, live `interplane.io` `:80/:443` untouched (`HTTP 200` on `https://interplane.io/`).
- **GPU Telemetry & Verdicts:**
  - `verdict: FULL_WORKLOAD_GPU_PASS` (`workload_kind=gemm`, `gemm_shape=16x8x128`, `ctas=48`, `warps=384`, `payload_bytes=76500992`)
  - `microkernel_probe_verdict: MICROKERNEL_SASS_PASS` (`M16` `marker=0x16c0ffee`, `neg_ctrl=0`, `fault_st=0`)
  - `XID_DELTA=0` (`XID0=0`, `XID1=0`, fail-closed `sudo -n dmesg`, `DMESG_BASE=1492`, `DMESG_AFTER=1523`)
  - `DMESG_FAULTS=0` (`FAULTS0=1` benign `iommu: Default domain type: Translated` line, `FAULTS1=1`, delta `0`)

---

## 1. Pre-Reboot Gate & One-Shot ACPI IORT Override

| Check | Observed Value | Status |
| :--- | :--- | :--- |
| Kernel ACPI override support | `CONFIG_ACPI_TABLE_UPGRADE=y` in `/boot/config-7.0.0-1019-nvidia` | PASS |
| Kernel lockdown state | `[none] integrity confidentiality` (`/sys/kernel/security/lockdown`) | PASS |
| Staged `iort.aml` size & checksum | `3,904` bytes, `rev=6`, `oem_revision=1 > 0` (live), 8-bit sum `0x00` | PASS |
| Staged `RMR_NODE idx=50` | `flags=0x00000011` (`remap_permitted=1`, live was `0x00000010`) | PASS |
| Uncompressed `newc` cpio member | Exact path `kernel/firmware/acpi/iort.aml` (`4,608` bytes, 9 blocks) | PASS |
| Separate override initrd | `/boot/initrd.img-7.0.0-1019-nvidia.iort` (`sha256: 4afd74e4...`) | PASS |
| Stock initrd integrity | `/boot/initrd.img-7.0.0-1019-nvidia` byte-identical (`sha256: e3d16ab9...`) | PASS |
| One-shot GRUB arming | `grub-reboot 'DGX OS GNU/Linux (Omega VFIO IORT Initrd M2)'` (`grubenv` only) | PASS |
| UEFI NVRAM guard | `efivarfs on /sys/firmware/efi/efivars type efivarfs (ro,...)` | PASS |

### Post-Reboot Kernel Verification (`spark-b87b`)
- **`dmesg` ACPI IORT override:**
  - `ACPI: IORT ACPI table found in initrd [kernel/firmware/acpi/iort.aml][0xf40]`
  - `ACPI: Table Upgrade: override [IORT-MEDTEK-MTKSGI  ]`
  - `ACPI: IORT 0x000000206E6BB000 000F40 (v06 MEDTEK MTKSGI   00000001 MTK  00000001)`
- **`/sys/kernel/iommu_groups/20/reserved_regions`:**
  - `0x0000000008000000 0x00000000080fffff msi`
  - `0x00000000a1600000 0x00000000b97fffff direct-relaxable`
  - `0x0000000280000000 0x0000000302ffffff direct-relaxable`
- **`omega-iort-audit`:** `RMR_NODE idx=50 flags=0x00000011 remap_permitted=1 mem_ranges=3` → `VERDICT=NO_STRICT_RMR_FOUND`
- **One-shot fallback verified:** `grub-editenv /boot/grub/grubenv list` confirms `next_entry=` cleared after boot.

---

## 2. Live Bare-Metal `000f:01:00.0` VFIO Silicon Execution (Zero `nvidia.ko`)

- **PCI Binding:** `000f:01:00.0` (`10de:2e12`) bound exclusively to `vfio-pci` (`/dev/vfio/20`); `lsmod` confirmed zero `nvidia*` modules loaded.
- **Rung-1 VFIO Probe (`omega-vfio-probe`):**
  - `vfio_api=0 type1v2_ext=1 group20_flags=0x00000001 device_fd=5 num_regions=9 num_irqs=5`
  - `BOOT_0=0x1bb000a1 BOOT_42=0x1bba1000 (pread_match=1)`
  - `SMMUv3_DMA_map_1MiB@0xc0000000 rc=0 flush_4KiB@0xbffff000 rc=0 neg_reserved_0x08000000 rc=-22 unmap_rc=0/0`
  - `OMEGA_GPU_VFIO_RUNG1: PASS chip=GB20B boot0=0x1bb000a1 boot42=0x1bba1000 smmuv3_isolated=1`
- **48-SM Bare-Metal Compute (`omega-vfio-compute`):**
  - `vfio_ok dfd=5 msix_9_ok=1 bar0=64MiB` (`VFIO_SET_IOMMU` PASS)
  - `arena_ok used=76500992 reg_bytes=1383`, `sec2_cot_ok cmd=0x00000014 err=0x00000000 polls=8`, `statq_linked polls=344`
  - `stage_c_facts_ok runlist=0 nchan=2048 compute=0x0000cec0 gpfifo=0x0000ca6f main_ctx=1409024`
  - `gmmu_5lvl_ok root_iova=0xe0000000`, `channel_0xcec0_ok chid=0 token=0x40000000 fault_st=0x00000000`
  - `OMEGA_VFIO_RUNG2B_M16: PASS marker=0x16c0ffee neg_ctrl=0 fault_st=0` (`MICROKERNEL_SASS_PASS`)
  - `OMEGA_VFIO_RUNG3_OMMA_SP_168128: PASS ctas=48 warps=384 iters=2 elapsed_ns=28182829 tflops_x100=93632 d0=0x4a2000a0` (`936.32 TFLOP/s` FP4 sparse tensor, `FULL_WORKLOAD_GPU_PASS`, `payload_bytes=76500992`, `workload_kind=gemm`, `gemm_shape=16x8x128`)
  - `gsp_unload_ok mb0=0xc58f40c8 cpuctl=0x00000180`
  - `OMEGA_GPU_VFIO_COMPUTE: ALL_PASS`
  - `XID_DELTA=0`, `DMESG_FAULTS=0`

---

## 3. Live Cross-LAN `OMKP v2` STARK Verification (`192.168.1.108` → `192.168.1.192:9490`)

### ZK-STARK Soundness Floor (2026-11-28 Audit Standard)
- Base field: Goldilocks $p = 2^{64} - 2^{32} + 1$; `extension_degree = 8` ($\mathbb{F}_{p^8}$); `blowup = 8`; `queries = 68`; `proven_johnson_bits = 102` ($\ge 100$); `conjectured_soundness_bits = 204` ($\ge 128$); `0` raw trace bytes transmitted.
- **Spark Prover (`omkp_v2_prover`):** `OMKP_V2_PROVER PASS bytes=100381 queries=68 proven_bits=102 conj_bits=204 root0=0x622e81806b54801e` (`flags=0x05`, `15 ms` wall-clock on Grace Cortex-X925).

### Pi 5 `192.168.1.192:9490/omkp` Verification Matrix & Negative Controls

| # | Test Case | Expected | Observed HTTP / Gate | End-to-End Time |
| :- | :--- | :--- | :--- | :--- |
| 1 | Honest `OMKP v2` STARK (`flags=0x05`, `100,381` bytes) | `200 / 0` | `HTTP 200` (`code:0, sealed:1, accepted:3`) | `60.43 ms` |
| 2 | **NC1a** Header `msg_id` 1-bit tamper (`byte 16`) | `403 / 85` | `HTTP 403` (`code:85, dropped:5`) | `9.60 ms` |
| 3 | **NC1b** Merkle path 1-bit tamper (`byte 350`) | `403 / 85` | `HTTP 403` (`code:85, dropped:6`) | `8.73 ms` |
| 4 | **NC2** High-degree FRI forge (`c_final + 1`) | `403 / 86` | `HTTP 403` (`code:86, dropped:7`) | `9.92 ms` |
| 5 | **NC3** AIR quotient forge (`Q[i] + 1`) | `403 / 87` | `HTTP 403` (`code:87, dropped:8`) | `9.54 ms` |

- **Final Pi 5 `/healthz`:** `{"status":"ok","node":"omega-edge-pi5","version":"v0.4.2","basis_hash":"0x949e18774e11f38e","accepted":3,"dropped":8}`

---

## 4. Artifact SHA-256 Checksums

- `iort-stage/kernel/firmware/acpi/iort.aml`: `e960024af43099baf95647b9722caa5e39c246db2ece309e47cd577b081a7db2`
- `/boot/initrd.img-7.0.0-1019-nvidia` (stock, unchanged): `e3d16ab9f05187e99dba506efb3352ebc55f56ea2cd98e507647cbd817d5a457`
- `/boot/initrd.img-7.0.0-1019-nvidia.iort`: `4afd74e4885d9afd81ad24734d869eed84603a362e9ba6e83b24a4d1b9e95e56`
- `omega-vfio-probe` (Spark AArch64 ELF): `a23d6da53d14d0018d9aa0038f7e203d2f685e45f464becc579466518fafe123`
- `omega-vfio-compute` (Spark AArch64 ELF): `aa9b37d81bd46c22c0a1e556b7d24c6efe0f8db028b7dce971375bed4f4e016e`
- `omkp_v2_prover` (Spark AArch64 ELF): `94fc51c2320baed694083a138099143d84791f6b57684c0c9516a1e7ec84dec5`
- `m2_gb10_vfio.omkp` (`100,381` bytes `OMKP v2` STARK): `e49408f646f9874b52dbc5c4bf9273d1a00e45d0d9eb35a7e663c7de481ad095`
