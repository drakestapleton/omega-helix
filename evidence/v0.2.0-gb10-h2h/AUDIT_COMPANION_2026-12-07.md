# Audit Companion — PR #33 (`v0.2.0-gb10-h2h`, 2026-11-28 Standards)

This additive companion record documents the 2026-11-28 audit-standard fields for the immutable `evidence/v0.2.0-gb10-h2h/` receipt bundle landed in PR #33 (`47371c72370d9ec1a78175c8ff777f4db6a4f6c3` / `818863e`). All 9 files pinned in `SHA256SUMS.txt` remain byte-for-byte untouched (`shasum -a 256 -c SHA256SUMS.txt` 9/9 `OK`).

## GPU Silicon Scope & Telemetry

- workload_scope: FULL_WORKLOAD_GPU_PASS
- workload_kind: training
- gemm_shape: 4096x4096x8192
- layers: 8
- tokens: 16384
- payload_bytes: 380000000
- XID_DELTA=0 (xid_delta: 0 across Window 1 `20261126T031444Z-9d174e` and Window 2 `20261126T031723Z-957b70`; the non-zero `nvrm_errors_delta` values `8` and `118` in `spark_receipt_h2h.json` and `spark_receipt_pillars.json` are exclusively `NV_ERR_NO_MEMORY (0x51)` big-page allocation retry fallbacks, with `0` Xids / `0` GPU faults).
- Summary: `15.83M`-param v2 decoder-only Transformer (`V=4096, T=256, D=384, H=12, F=1536, L=8, B=64`, 30 steady steps at `260,243.3 tok/s`) and `4096x4096x8192` `OMMA.SF.16864` NVFP4 GEMM at `459.09 TFLOPS`.
- Honest Scope Boundaries Retained: Pillar 1 `gm.om`, Pillar 3 `ring.om` raw GPU `nvalloc`, Pillar 4 `gt.om` LUT-GEMM GPU launch, and Pillar 6 `ejit.om` live GPU hot-swap remain `CPU-SIM + NVDISASM (LIVE GPU NOT_RUN)`.

## Lean 4 Proof Audit

- Files: `tools/combined/experiment/Budget.lean` (plus `docs/proofs/*.lean` in later releases)
- sorry_count: 0
- native_decide_count: 0
- axioms: [propext, Classical.choice, Quot.sound]
- broken-model negative controls: refuted (broken-model refutation controls in `docs/proofs/` plus `rc=61` tamper / oracle-mutant controls in `scripts/verify.sh`)
