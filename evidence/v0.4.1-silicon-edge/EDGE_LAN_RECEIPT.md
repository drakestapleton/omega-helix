# `omega-helix` `v0.4.1` Release Receipt — Unified Rung-4 Silicon & Pi 5 Cross-LAN Edge Verifier

- **Release Tag:** `v0.4.1`
- **Date:** `2026-11-28`
- **Canonical `RUNG4_BASIS_HASH`:** `0x949e18774e11f38e` (bit-identical across macOS ARM64, Spark Cortex-X925, and Pi 5 Cortex-A76)
- **Audit Floors (2026-11-28):**
  - `verdict: BLOCKED_HARDWARE` (GB10 `000f:01:00.0` `vfio-pci` QMD dispatch blocked at `step=6 rc=-22` by Linux `7.0.0-1019-nvidia` ACPI IORT RMR `-EINVAL`)
  - `cpu_edge_verified: true` (live ARMv9 Cortex-X925 `mmap(PROT_EXEC)` + live Pi 5 Cortex-A76 `omega_edge` HTTP/OMKP verifier)
  - `xid_delta: 0` (`XID_DELTA=0`, `DMESG_FAULTS=0`)
  - `efivarfs`: `ro,nosuid,nodev,noexec,relatime` (read-only preserved; UEFI/NVRAM and `0x06000000–0x0600FFFF` untouched)

---

## 1. Live Cross-LAN `spark-b87b` (`192.168.1.108`) → Raspberry Pi 5 (`192.168.1.192:9490`) Verification

Deployed `tools/omkc/omega_edge.om` (`35 KB` zero-`libc` pure seeded `OM-2` `a64linux` ELF) onto Raspberry Pi 5 (`hub`, `192.168.1.192`) on isolated LAN-only port `9490` (live `omega-edge.target` `:80/:443` untouched).

| Check | Route / Payload | Expected | Observed Live Result |
| :--- | :--- | :--- | :--- |
| **Pi 5 Cortex-A76 Self-Test** | `/tmp/v041/omega_edge --selftest` | `OMEGA_EDGE_V041: PASS` | **`OMEGA_EDGE_V041: PASS`** (`accepted=3 dropped=5 tag0=0x4321bba25f7e3a76`) |
| **Pre-Test Health** | `GET http://192.168.1.192:9490/healthz` | `HTTP 200` | **`HTTP 200`** `{"status":"ok","node":"omega-edge-pi5","version":"v0.4.1","basis_hash":"0x949e18774e11f38e","accepted":0,"dropped":0}` |
| **Valid Sealed `OMKP` (`61 B`)** | `POST /omkp` (`Slots 768+777+769+770` + 32 B Poseidon2-`E2M1` seal) | `HTTP 200` (`code:0`) | **`HTTP 200`** `{"status":"pass","code":0,"verb":1,"sort":1,"toks":4,"sealed":1,"accepted":1}` |
| **NEG 1 — Wrong `basis_hash`** | `POST /omkp` (1-bit flip at offset `8`) | `HTTP 409` (`code:62`) | **`HTTP 409`** `{"status":"drop","code":62,"dropped":1}` |
| **NEG 2 — Out-of-Range Slot `999`** | `POST /omkp` (token `999 > 783`) | `HTTP 400` (`code:63`) | **`HTTP 400`** `{"status":"drop","code":63,"dropped":2}` |
| **NEG 3 — Cross-Sort `SASS`/`A64`** | `POST /omkp` (`target_sort = 2` on SASS stream) | `HTTP 422` (`code:64`) | **`HTTP 422`** `{"status":"drop","code":64,"dropped":3}` |
| **NEG 4 — 1-Bit Poseidon2 Seal Tamper** | `POST /omkp` (1-bit flip in 32 B trailer) | `HTTP 403` (`code:85`) | **`HTTP 403`** `{"status":"drop","code":85,"dropped":4}` |
| **Post-Test Health Counters** | `GET http://192.168.1.192:9490/healthz` | `accepted:1, dropped:4` | **`HTTP 200`** `{"status":"ok","node":"omega-edge-pi5","version":"v0.4.1","basis_hash":"0x949e18774e11f38e","accepted":1,"dropped":4}` |
| **Public WAN Edge** | `GET https://interplane.io/` | `HTTP 200` | **`HTTP 200`** |

---

## 2. Live Spark Cortex-X925 `mmap(PROT_EXEC)` & `000f:01:00.0` VFIO Audit

- **Cortex-X925 `mmap(PROT_EXEC)` (Core 5, 200,000 iters, `100/100` bit-exact vs. Python arbitrary-precision `int`):**
  - `Slot 783` (`a64_fp8_shift15`, `10,372 B`): **`565.1 ns/op` (`1.77 M` 512-bit $\mathbb{F}_{p^8}$ products/sec/core)**
  - `Slot 782` (`a64_mm3_cse23`, `3,732 B`): **`448.2 ns/op` (`2.23 M` $3\times 3$ Goldilocks matmuls/sec/core)**
- **Spark `000f:01:00.0` `vfio-pci` Dispatch:**
  - `000f:01:00.0` bound cleanly to `vfio-pci` (`/dev/vfio/20` created, `XID_DELTA=0`, `DMESG_FAULTS=0`).
  - `omega-vfio-compute` returned `OMEGA_GPU_VFIO_RUNG2A: FAIL step=6 rc=-22` (`-EINVAL`) due to Linux kernel ACPI IORT RMR enforcement (`vfio-pci 000f:01:00.0: Firmware has requested this device have a 1:1 IOMMU mapping, rejecting configuring the device without a 1:1 mapping`). Status: **`BLOCKED_HARDWARE`** pending initrd IORT override or bare-metal `SPARK.EFI` boot.
