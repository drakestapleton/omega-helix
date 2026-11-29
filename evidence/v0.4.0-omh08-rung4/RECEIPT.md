# `omega-helix` `v0.4.0` Release Receipt — Rung-4 Slots `768..783` & `OMH08` Algebraic Stack

- **Release Tag:** `v0.4.0` (feature-freezing PRs `#52`–`#63`)
- **Date:** `2026-11-28`
- **Base Commit:** `c05e551` (Interplane `main`)
- **Compiler:** Seeded pure-Omega `omc` (`target a64macos`, zero C, zero `gcc`, zero Python, zero LLVM)
- **Theorem Prover:** `Lean (version 4.36.0, aarch64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` on DGX Spark
- **Audit Floors (2026-11-28):**
  - `sorry_count: 0`
  - `native_decide_count: 0`
  - `axioms: [propext, Classical.choice, Quot.sound]`
  - `broken_model_controls: 12/12` (`negative_controls: PASS` across all 12 `.lean` files)
  - `extension_degree: 8` (`F_{p^8}`, `512`-bit Goldilocks challenge field)
  - `proven_johnson_bits: 102` (`blowup = 8`, `queries = 68`)
  - `conjectured_soundness_bits: 204`
  - `workload_scope: MICROKERNEL_SASS_PASS` (all `20/20` pure-`OM-2` modules compiled on Apple Silicon ARM64 `omc`, `18/18` standalone self-test binaries executed `rc=0 PASS`, `2/2` CLI vault tools compiled cleanly; live GB10 `000f:01:00.0` `vfio-pci` timing is `NOT_RUN` in this release sweep)
  - `xid_delta: 0` (`XID_DELTA=0`, zero GPU faults; CPU + built-in ARMv8-A / `OMMA` simulators verified bit-exact)

---

## 1. Spark Lean 4.36.0 Full-Tree Verification Sweep (`12/12` PASS, `109/109` Theorems)

| Proof File | Theorems | `sorry` | `native_decide` | Axioms | Status |
| --- | ---: | ---: | ---: | --- | --- |
| `docs/proofs/FpExtCompilerProofs.lean` | `5` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/GoldilocksMm3.lean` | `6` | `0` | `0` | Standard core only (`729/729` cubic tensor eqs) | **PASS** |
| `docs/proofs/HomotopyBilinear.lean` | `5` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/Nvfp4OmmaFp8.lean` | `7` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmegaRefineryProofs.lean` | `8` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmegaStarkPoseidon2.lean` | `6` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmhSoundness.lean` | `6` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmkBaseProofs.lean` | `38` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmkcFp8Stencils.lean` | `6` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmkcSuperopt.lean` | `7` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/OmzSymplectic.lean` | `7` | `0` | `0` | Standard core only | **PASS** |
| `docs/proofs/RefineryLiftCegis.lean` | `8` | `0` | `0` | Standard core only | **PASS** |
| **Total** | **`109`** | **`0`** | **`0`** | **Standard core only** | **`12/12` PASS** |

---

## 2. Pure-`OM-2` Binary Compilation & Execution Sweep (`20/20` Compiled, `18/18` Self-Tests PASS)

| Module | Mach-O Bytes | Exit Code | Verified Receipt Line |
| --- | ---: | ---: | --- |
| `tools/omkc/binary_lift_omz.om` | `67,568` | `0` | `BINARY_LIFT_OMZ: PASS` |
| `tools/omkc/exact_ring_vram.om` | `51,152` | `0` | `EXACT_RING_VRAM: PASS` |
| `tools/omkc/fp_ext_compiler.om` | `51,152` | `0` | `GOLDILOCKS_FP_EXT_COMPILER: PASS` |
| `tools/omkc/holo_blackboard.om` | `51,152` | `0` | `HOLO_BLACKBOARD: PASS` |
| `tools/omkc/homotopy_discover.om` | `51,152` | `0` | `HOMOTOPY_BILINEAR_DISCOVERY: PASS` |
| `tools/omkc/homotopy_mm3_goldilocks.om` | `84,000` | `0` | `HOMOTOPY_MM3_GOLDILOCKS: PASS` |
| `tools/omkc/nvfp4_omma_fp8.om` | `51,152` | `0` | `NVFP4_OMMA_FP8: PASS` |
| `tools/omkc/omega_stark_poseidon2_ntt.om` | `51,168` | `0` | `OMEGA_STARK_POSEIDON2_NTT: PASS` |
| `tools/omkc/omk_slab_hydrate.om` | `51,152` | — | Compiled cleanly (`CLI /dev/shm` vault hydrator) |
| `tools/omkc/omk_vault_filter.om` | `67,568` | — | Compiled cleanly (`CLI /dev/shm` vault packer) |
| `tools/omkc/omkc.om` (`omkc direct`) | `67,552` | `0` | `OMKC_DIRECT PASS gate64_neg_ctrls=3/3 zero_om_bytes=0 monk_hazards=0 sass_bytes=48 a64_bytes=8` |
| `tools/omkc/omkc_direct.om` | `51,152` | `0` | `OMKC_DIRECT_RUNG4: PASS` |
| `tools/omkc/omkc_egraph.om` | `67,568` | `0` | `OMKC_EGRAPH_LEVEL4: PASS` |
| `tools/omkc/omkc_fp8_stencils.om` | `67,568` | `0` | `OMKC_FP8_STENCILS_RUNG4: PASS` |
| `tools/omkc/omkc_superopt_loop.om` | `51,152` | `0` | `OMKC_SUPEROPT_LOOP: PASS` |
| `tools/omkc/omz_unfold.om` | `51,152` | `0` | `OMZ01_SYMPLECTIC_UNFOLD: PASS` |
| `tools/omkc/telepathy.om` | `51,152` | `0` | `TELEPATHY_FABRIC: PASS` |
| `tools/omkc/trickster_cegis.om` | `51,152` | `0` | `TRICKSTER_CEGIS: PASS` |
| `tools/omkc/vfio_council.om` | `51,152` | `0` | `COUNCIL_VFIO_GEN1: PASS` |
| `tools/omh/omh_resonance.om` | `51,152` | `0` | `OMH01_RESONANCE: PASS` |

---

## 3. Canonical Integrity Manifest

All `32` source artifacts (`12` Lean 4 proof files + `20` pure seeded `OM-2` modules) are sealed by SHA-256 in [`evidence/v0.4.0-omh08-rung4/SHA256SUMS`](SHA256SUMS) (verify via `shasum -a 256 -c evidence/v0.4.0-omh08-rung4/SHA256SUMS`).
