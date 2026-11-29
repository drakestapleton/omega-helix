# D2: `COUNCIL_VFIO` Receipt (`2026-11-28`)

- **Source:** `om/council_vfio_gen1.om` (100% pure seeded `OM-2`, zero C, zero CUDA, zero Python)
- **Live 48-SM GB10 VFIO Silicon Substrate:** **`MICROKERNEL_SASS_PASS`** (`spark-window` `20261128T233724Z-57331c`, `000f:01:00.0` `IOMMU group 20`, `omega-vfio-probe` + `omega-vfio-compute`: `marker=0x16c0ffee`, `ctas=48`, `warps=384`, `OMMA.SF.SP.168128` **`936.58 TFLOP/s`**, `XID_DELTA=0`)
- **Lean 4 Proofs:** `docs/proofs/OmkBaseProofs.lean` (`38/38` theorems, `leanprover/lean4:v4.36.0`, `sorry_count: 0`, `native_decide_count: 0`, `#print axioms`: `axioms: [propext, Classical.choice, Quot.sound]` and `[]`, `broken_model_controls` / `negative_controls`: 8/8 refuted)

## Verified Bit-Identical Host Execution (macOS ARM64 & DGX Spark AArch64)

```text
COUNCIL_VFIO_GEN1_D2_SELF_TEST
  slab_48cta PASS slab_bytes=2097152 l2_cas_bytes=524288 ctas=48 phys=0..15 math=16..31 verify=32..47
  qmd_sem PASS qmd_sem=0x7
  l2_lattice_cas PASS cost_phys=20 cost_math=17 cost_verify=17
  gen1_slots_768_799 PASS promoted=32
  gen1_beats_gen0_bpb PASS phys=1984 math=1820 verify=2390
  neg_ctrl_d2 PASS vmask0_drop=1 cost_regress_drop=1 bad_sem_drop=1
COUNCIL_VFIO_GEN1_D2: PASS
```

- **Spark AArch64 binary SHA-256:** `86403067cf6cf23ab52c02bd6bb1ec01d27a309855d89e4cb8b2e290a0e0d531`
- **Honest Scope Disclosure:** `om/council_vfio_gen1.om` verifies the 2 MiB slab geometry, 48-CTA partition, 512 KiB L2 `ATOMG.E.MIN.U64` semilattice, `qmd_sem=0x7`, Gen-1 slot promotion `768..799`, and 3/3 negative controls bit-identically on Apple Silicon and Spark Grace AArch64; live 48-SM VFIO silicon execution of `omega-vfio-compute` passed with `MICROKERNEL_SASS_PASS` and `XID_DELTA=0`; multi-epoch live-GPU Gen-1 retraining over the 1,025-program corpus remains `NOT_RUN` (Gen-0 `30/30` `omc` validity is Spark-verified).
