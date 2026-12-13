# Verification Receipt: Unified omega-helix Main (Loom sp2_chord_apply + ck_merge)

- **Date:** 2026-12-13 UTC
- **Repository:** `omega-helix`
- **Base Interplane commit:** `fb4f4222447d14950859387bed391c770702c9c7` (`ck_merge.om` + L2 staging invalidate)
- **Rebased local commit:** `95663fb015495029cb2039731d8e8eab2e0d41d6` -> `60b08507c01d31105ab31213f17ec0dc8fbdcf36` (0 conflicts; `native/cli.om`, `native/serve.om`, `native/spiral.om`, `scripts/build.sh`)
- **Pinned compiler:** `/home/drakestapleton/omega-mv/seed/out/omc` (`SHA-256 6ac2b1e7bd9b37f8800a0199960f9cb8170707d9fc58f51f3f00125a2d070173`)
- **Execution Scope:** CPU-only AArch64 Grace verification
- **GPU Verdict:** `NOT_RUN`

## Verification Gates Executed

1. **Static hazard scan (`omega-inspector scan --strict`):**
   - Targets: `native/cli.om`, `native/serve.om`, `native/spiral.om`, `native/gpu/gg.om`, `tools/ck_merge.om`
   - Result: `static_status=CLEAN`, `rc=0`, `call_cycles=0`, `param_over6=0`, `unbounded_while=0`.
2. **Pure-OM-2 static AArch64 builds (pinned `omc`):**
   - `TARGET=aarch64` `ollm`: `1,118,988` bytes, static ELF, `SHA-256 3bbd80e7f101ebcd77bc397aafa52acfad163cd365df96a601037dc61d571a85`
   - `TARGET=loom` `ollm-loom`: `1,118,988` bytes, static ELF, bit-identical to `ollm`
   - `tools/ck_merge.om` -> `ck_merge`: compiled cleanly
3. **CPU-only oracle & integrity suite (`scripts/verify-30s.sh`):**
   - `XPREP PASS`, `XINIT PASS`, `XGRAD PASS`, `XSTEP PASS`, `XEVAL PASS`
   - Negative control 1 (1-bit tampered `OLLMSP01` `.sp`): `rc=61`
   - Negative control 2 (`OLLM_ORACLE_MUTANT=tiemaxa`): `rc=1`
   - Output marker: `VERIFY_30S_PASS`
4. **Loom `spzero` / `spdumpz` / `spchord` positive & negative controls:**
   - `spzero` emitted valid 1,288-byte zero `.sp2` strand (`SPZERO 2 16 107 4 4 1208 ad76af06339a23f8`)
   - `spdumpz` emitted `OMLMPRB1` probe dump (`SPDUMPZ ad76af06339a23f8 256 16 2 4 1 17592 9505859088b6219f`)
   - `spchord` zero-strand identity: bit-identical loss `40162350f4b3f2f0` at `w=0.0` vs `w=1.0`
   - Negative controls: out-of-range weight `1000` rejected (`rc=67`), 1-bit tampered `.sp2` rejected (`rc=61`), missing `base.ck` rejected (`rc=70`)
5. **`tools/ck_merge.om` positive & negative controls:**
   - Positive control (2-way LERP `alpha=500` over 4-param `OLLMCK03`): `CK_MERGE_OK mode=2 params=4 fnv1a=0x4646f2969290b37d`, exact midpoint `(2.0, 4.0, 6.0, 8.0)` and FNV-1a header match
   - Negative control (`OLLMCK01` input): `CK_MERGE_ERR code=21` (`rc=21`)
