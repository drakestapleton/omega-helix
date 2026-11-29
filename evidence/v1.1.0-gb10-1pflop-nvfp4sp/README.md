# Omega Helix v1.1.0 — Live SM121 1 PFLOP Sparse NVFP4 (`OMMA.SF.SP.168128`) Silicon Receipt

**Verdict:** `PASS` · **Scope:** `MICROKERNEL_SASS_PASS` (`INREG_OMMA_SP_168128`) · **Telemetry:** `XID_DELTA=0`, `DMESG_FAULTS=0`, `nvrm_errors_delta=0`

## What This Measures (Honest Scope & Driver Disclosure)

This receipt repeats the `v0.2.0` live SM121 NVFP4 Tensor Core GEMM benchmark (`4096x4096x8192`, `459.09 TFLOPS` dense `OMMA.SF.16864`) on NVIDIA DGX Spark GB10 (`sm_121`, 48 SMs) using the **1 PFLOP (1,000 TFLOPS) 2:4 Structured Sparse NVFP4** Tensor Core instruction (`OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3.4X`, `32,768` FLOPs/warp-instruction = `2x` dense), emitted directly from pure seeded Omega (`OM-2`, `seed/out/omc`, zero C/GCC/CUDA/`libc`) in `native/gpu/gr.om` (slot `96`, `48 CTAs x 128 threads = 192 warps`, `64 GPRs`, max `R59`).

- **Zero `nvidia.ko` / Pure-Omega Userspace VFIO:** Executed on DGX Spark booted in `DGX OS GNU/Linux (Omega VFIO IORT Initrd M2)` with **`0` NVIDIA kernel modules loaded** over pure-Omega userspace `/dev/vfio/20` + ARM SMMUv3 (`omega-vfio-compute 64 --reflex`, single holder PID `88448`).
- **Microkernel Scope (`MICROKERNEL_SASS_PASS` / `INREG_OMMA_SP_168128`):** This is an in-register SM121 `OMMA.SF.SP.168128` instruction-rate microbenchmark verifying exact `f32` Tensor Core accumulation across all `192` warps (`1,536` output floats + `16` zero-sentinel guard words = `1,552` checked lanes). It is **not** a DRAM-bound end-to-end GEMM.

## Wolfram-Verified Live GB10 Results (`spark-window 20261129T233552Z-b63a2f`)

All four runs executed sequentially inside one exclusive quiet `spark-window` (`20261129T233552Z-b63a2f`, `lock_holders_max=1`, `wall_W_mean=60.0 W`, `idle_W_before=50.67 W`, `XID_DELTA=0`, `DMESG_FAULTS=0`) and were cross-checked via Wolfram Language (`WolframLanguageEvaluator`):

| Shape (`M x N x K`) | Iters | Total FLOPs | Compute Time | Compute TFLOPS (% of 1 PFLOP) | End-to-End Wall TFLOPS | Ratio vs `v0.2.0` Dense (`459.09 TF`) | Ratio vs PyTorch 2.14 BF16 (`85.84 TF`) | Checked Lanes (`bad`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`6144 x 4096 x 16384`** | **50** | `41,231,686,041,600` | `43.809 ms` | **`941.17 TFLOPS` (`94.12%`)** | `824.42 TFLOPS` (`82.44%`) | **`2.05x`** | **`10.96x`** | `1,552 / 1,552` (`0`) |
| `6144 x 4096 x 16384` | 20 | `16,492,674,416,640` | `19.036 ms` | **`866.41 TFLOPS` (`86.64%`)** | `766.47 TFLOPS` (`76.65%`) | `1.89x` | `10.09x` | `1,552 / 1,552` (`0`) |
| **`4096 x 4096 x 8192`** | **20** | `5,497,558,138,880` | `7.007 ms` | **`784.54 TFLOPS` (`78.45%`)** | `574.80 TFLOPS` (`57.48%`) | **`1.71x`** | **`9.14x`** | `1,552 / 1,552` (`0`) |
| `4096 x 4096 x 8192` | 50 | `13,743,895,347,200` | `22.158 ms` | **`620.28 TFLOPS` (`62.03%`)** | `483.40 TFLOPS` (`48.34%`) | `1.35x` | `7.23x` | `1,552 / 1,552` (`0`) |

*Note on `4096x4096x8192` vs `6144x4096x16384`: At `4096x4096x8192`, each kernel launch completes in `~350 us`, so GPU clock ramp and per-launch doorbell synchronization limit sustained utilization; at `6144x4096x16384` (50 iters, `43.809 ms`), the 48 GB10 SMs reach steady boost and sustain **`941.17 TFLOPS` (`0.9412 PFLOPS`, `94.12%` of the 1.0 PFLOP hardware ceiling)** with `824.42 TFLOPS` end-to-end wall throughput including all 50 VFIO doorbell and fence round-trips.*

## Negative Controls & Verification Gates

1. **Control 1 (Invalid code size `csz=100`):** Rejected fail-closed by VFIO holder with `status=22` (`PASS`).
2. **Control 2 (Zero-operand `A=0`):** Exact `0.0` across all `1,536` warp outputs + `16` sentinel words = `1,552` lanes (`bad=0`, `PASS`).
3. **Control 3 (Full-grid E2M1 Tensor Core linearity):** `B=1.0 (0x22222222)` produces exact `64.0` and `B=2.0 (0x44444444)` produces exact `128.0` across all `1,552` lanes (`ma=64, mb=128`, `bad=0`, `PASS`).
4. **SM121 SASS Disassembly Gate:** `NVDISASM=/usr/local/cuda-13.0/bin/nvdisasm sh tests/gpu-disasm.sh --all` -> `GPU_DISASM_OK slots=87 bad=0` (`GPR 96 max R59 need 62 declared 64 OK`).
5. **Pure-Omega Zero-Python Gate:** `sh scripts/verify-om.sh` -> `OMEGA_HELIX_PURE_OM_PASS` (`BTLOCK_OK`) on both DGX Spark AArch64 and Apple Silicon macOS.
6. **Post-Run Hardware Health:** `XID_DELTA=0`, `DMESG_FAULTS=0`, `OMEGA_REFLEX_LIVE: MICROKERNEL_SASS_PASS fault_st=0 XID_DELTA=0`.

## Artifacts & Reproduction

- Binary: `build/ollm-gb10` (`1,949,920 B`, static AArch64 ELF, SHA-256 `3ed32cf62e7c3209ab79a1dbf0629328b79b762c06014d3390cc9f8ea9492697`)
- Machine-readable receipt: [`nvfp4sp_1pflop_v110.json`](nvfp4sp_1pflop_v110.json)
- Raw Spark yardstick receipt: `/home/drakestapleton/yardsticks/receipts/2026-11-29-helix-1pflop-nvfp4sp.json`

```sh
TARGET=gb10 sh scripts/build.sh
./build/ollm-gb10 nvfp4sp 4096 4096 8192 20
./build/ollm-gb10 nvfp4sp 4096 4096 8192 50
./build/ollm-gb10 nvfp4sp 6144 4096 16384 20
./build/ollm-gb10 nvfp4sp 6144 4096 16384 50
```
