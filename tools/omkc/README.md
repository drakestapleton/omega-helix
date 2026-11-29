# `tools/omkc` — Pure Seeded-OM-2 `.omk` Self-Bootstrapping Compiler, Wire Firewall & Zero-Header Telepathy Fabric

100% pure seeded Omega (`om2`, zero C, zero `gcc`, zero Python, zero LLVM).

## What This Unlocks

Instead of shipping raw `.om` text or human JSON between droids and compilers, `.omk` (`OMK01`) compiles programs — and the entire 5-strand Omega seed helix itself — into compact 10-bit motif DAG streams (`2.14×` across the full seed helix, `19.84×` on `.omg` canonical ASTs), self-bootstraps to a bit-identical fixed point, enforces `O(1)` ingress gates (`Gate 62/63/64`) before touching a GPU, and lowers hardware motifs (`768..895`) directly into native SM121 SASS (`OMMA.SF.SP.168128`, `STG.E.SYS`, `EXIT`) and AArch64 machine code without unpacking back to `.om`.

## Modules

| File | Role | Verified Receipt (`2026-11-28`) |
| --- | --- | --- |
| `omkc.om` | Self-bootstrapping `OMK01` Re-Pair motif-DAG compressor (`1 MiB` capacity), bit-exact verifier, and `OMKP` 24-byte wire frame + `O(1)` ingress firewall (`Gate 62`/`63`). | Stage 0 = Stage 1 = Stage 2 pre-codesign Mach-O `SHA-256 = 9f4983b7aceac63a...df9675ce`; negative controls: 1-byte tamper `exit 61`, bad `basis_hash` `exit 62`, invalid verb `exit 63`. |
| `omkc_direct.om` | Rung-4 motif-native direct stencil compiler (`.omk` → SM121 SASS / AArch64 with zero `.om` unpack + `Gate 64` arity/sort drop). | `OMKC_DIRECT_RUNG4: PASS` (`sass_bytes=48`, `a64_bytes=8`, `omma_w0=0x0800747f`); unclosed tile & cross-sort injection dropped with `code=64`. |
| `telepathy.om` | Silicon-native zero-header address-encoded grammar (`raddr = Base \| (Verb_2b << 22) \| (TypeSort_4b << 18) \| (Slot_10b << 8)`), 4 MiB content-addressed holographic law blackboard (`16,384 × 256 B`), 64-bit lattice CAS, and live 2:4 sparse NVFP4 row graft. | `TELEPATHY_FABRIC: PASS` (`header_bytes=0`, `rkey_perm_neg_ctrl PASS`, `blackboard_cas PASS final_cost=19`, `nvfp4_weight_graft PASS row=712 ver=1 e8m0=127`). |
| `vfio_council.om` | `COUNCIL_VFIO_GEN1` 48-SM VFIO + 3-Droid Science Council module (`VA_COMP == BB_BASE == 0x1000000000`, `3 × 3,664 B` `.sp2` W4 SMEM staging, single-op `ATOMG.E.MIN.U64` L2 semilattice, 32-lane `OMKC-GPU` exact `i64` warp oracle, and autonomous `768..831` promotion). | `COUNCIL_VFIO_GEN1: PASS` bit-identical on macOS ARM64 & Spark AArch64 (`strand_bytes=10992`, `5/5` neg ctrls, `fp_atomics=0`, `basis_hash=0x22bfeb334b915c24`, Lean `19/19` `0 sorry`; live GB10 VFIO run `NOT_RUN` pending Spark Decisions 277–280). |
| `holo_blackboard.om` | 10,240-bit (`160 × u64 = 1,280 B`) Holographic VSA Blackboard wiring `omega-mv` `vsa_core.om` into `ATOMG.E.MIN.U64` lattice CAS with hard bundle cap (`<= 5`), margin/gap guard (`<= 3200`, `>= 400`), and exact `.omk` DAG hash match. | `HOLO_BLACKBOARD: PASS` bit-identical on macOS ARM64 & Spark AArch64 (`roles=3/3`, `min_gap=2445`, `noise_5pct_512flips PASS max_dist=2851`, `winner_cost=19`, `4/4` neg ctrls `rc=51/52/53/55`, Lean 4.36.0 `26/26` `0 sorry`). |
| `omkc_egraph.om` | Level-4 E-Graph Equational Quotienting pass (ported from `omega-mv` `ir_egraph.om` / EGP3) collapsing algebraically equivalent `.omg`/`.omk` ASTs into one canonical `SEMANTIC_ID` and minimal SM121-cost AST before Re-Pair motif mining. | `OMKC_EGRAPH_LEVEL4: PASS` bit-identical on macOS ARM64 & Spark AArch64 (`fma_comm` `5→2` `sem_id=0xbca164a74e4b1b4f`, `shl_annihilate` `6→1` `sem_id=0x26ae31a325e2d672`, `4/4` concrete envs, `3/3` neg ctrls, Lean 4.36.0 `32/32` `0 sorry`). |
| `exact_ring_vram.om` | Exact zero-float verification & 4 KiB strand paging wiring `omega-observer` UOR Merkle Delta-Matmul (`Z/2^64Z`), `omega-verdant` AQM cyclotomic ring (`Z[zeta_8]/(sqrt(2))^k`), and `vram_codec.om` (`VOMV` 4 KiB lossless codec). | `EXACT_RING_VRAM: PASS` bit-identical on macOS ARM64 & Spark AArch64 (`uor diff=0 c00=78756`, `aqm HTH k=2 norm=4/4`, `vram 4096→148 B (27.7×)`, `3/3` neg ctrls `rc=81/82/84`, Lean 4.36.0 `38/38` `0 sorry`). |
| `trickster_cegis.om` | Pillar 3 Adversarial Differential Extraction (Trickster delta-minimizer + zero-waste 35B teacher gating + `OMH01` Atlas). | `TRICKSTER_CEGIS: PASS` (`orig_cost=224→3`, Round 2 `64/64` local `0` escalations, `3/3` neg ctrls `rc=71/72/73`, Lean `RefineryLiftCegis.lean`). |
| `binary_lift_omz.om` | Pillar 2 AArch64/WASM straight-line algebraic binary lifter → `EGP3` → 16-byte `OMH01` → `.omz` catalog collapse. | `BINARY_LIFT_OMZ: PASS` (Noether `1018` & Discriminant `1019` bit-identical across AArch64+WASM, fail-closed `LDR`/`i64.load` `rc=81`). |
| `homotopy_discover.om` | Zero-pretrained Continuous Homotopy Bilinear Tensor Rank Solver (rediscovers rank-3 Karatsuba `F_{p^2}` from random flow). | `HOMOTOPY_BILINEAR_DISCOVERY: PASS` (`rank=3` in `2` restarts, `16/16` bit-exact, rank-2 `rc=91` & mutant `rc=92` rejected, Lean `HomotopyBilinear.lean` `5/5`). |
| `fp_ext_compiler.om` | Zero-saddle-point exact Goldilocks `F_p` Gauss-Jordan Vandermonde extension-field compiler (`F_{p^2}` 3-mul, `F_{p^3}` 5-mul, `F_{p^4}` 7-mul) with `--emit-fp4` pure-`OM-2` codegen. | `GOLDILOCKS_FP_EXT_COMPILER: PASS` + `EMITTED_FP4_MUL7_NATIVE: PASS` (`32/32` pairs bit-exact per degree, Lean `FpExtCompilerProofs.lean` `5/5`). |
| `omkc_fp8_stencils.om` | Fused Rung-4 Goldilocks `F_{p^4}` (`7 MUL+7 UMULH`) & `F_{p^8}` (`15 MUL+15 UMULH`) shift-root NTT + branchless ARMv8-A `MUL`+`UMULH` & SM121 `IMAD` stencil emitter + built-in ARMv8-A simulator. | `OMKC_FP8_STENCILS_RUNG4: PASS` (`a64_fp4_shift7` `14` hw muls `32/32`, `a64_fp8_shift15` `30` hw muls `32/32`, `62.5×` cliff, Lean `OmkcFp8Stencils.lean` `6/6`). |
| `nvfp4_omma_fp8.om` | Exact 64-bit Goldilocks `F_{p^8}` on SM121 `OMMA.SF.SP.168128` 2:4-sparse NVFP4 Tensor Cores (Balanced Radix-8 `E2M1`, negacyclic `8^32 ≡ -1`, `47,662`-MAC lazy FP32, telescoping carry fold). | `NVFP4_OMMA_FP8: PASS` (`64`-MAC batch-8 `peak_fp32=683` `24,564×` headroom, `8/8` `F_{p^8}` `64/64` words bit-exact, `rc=91/92/93`, Lean `Nvfp4OmmaFp8.lean` `7/7`). |
| `omega_stark_poseidon2_ntt.om` | Zero-Driver Tensor Core STARK Core: Poseidon2 native `E2M1` `{1,2,3}` circulant MDS + Radix-16 shift-root NTT + Blowup-8 Coset LDE + 128-bit soundness `F_{p^8}` FRI (`102`-bit proven / `204`-bit conjectured). | `OMEGA_STARK_POSEIDON2_NTT: PASS` (`domain=128`, `queries=68`, `rc=85/86/87` neg ctrls, Lean `OmegaStarkPoseidon2.lean` `6/6`). |
| `omkc_superopt_loop.om` | Closed-loop 512-bit `OMH08` (`F_{p^8}`, `<= 2^-494`) Rung-4 superoptimizer + `ATOMG.E.MIN.U64` Lattice CAS auto-promoter (`Slots 778..781`, `25→10` cyc, `5→1` `MUL`). | `OMKC_SUPEROPT_LOOP: PASS` (`stitch_778_779_live eval_100=6300`, `rc=81/82/83/64`, Lean `OmkcSuperopt.lean` `7/7`). |
| `homotopy_mm3_goldilocks.om` | Non-commutative `3×3` Goldilocks Rank-23 subspace hunter (`0/729` residual, `(-1,+1)` sign-dual gauge) + Pair-Motif CSE (`98→55` ops) + `Slots 782..783` promoter (`23 MUL+23 UMULH`). | `HOMOTOPY_MM3_GOLDILOCKS: PASS` (`72/72` `M_3(F_{p^8})` + `A*B!=B*A`, `16/16` A64 pairs `46` hw muls, `rc=91/92/93/64`, Lean `GoldilocksMm3.lean` `6/6` `729/729`). |

## Canonical Rung-4 Hardware Motif Slot Map (`768..783`, Frozen in `v0.4.0`)

All Rung-4 hardware motif slots are guarded by `Gate 64` (`SORT_SASS = 1`, `SORT_A64 = 2`) and promoted exclusively through `vmask = 7` + `ATOMG.E.MIN.U64`. Slots `784..895` remain reserved for `v0.4.1+` autonomous promotions.

| Slot | Token Name | Sort | Pop → Push | Hardware Stencil / Semantics | Owning Module & Lean Proof |
| ---: | --- | --- | :---: | --- | --- |
| **`768`** | `TOK_OMMA_SP` | `SASS (1)` | `0 → 1` | SM121 `OMMA.SF.SP.168128` 2:4-sparse NVFP4 Tensor Core (`0` Monk hazards) | `omkc_direct.om` (`OmkBaseProofs.lean`) |
| **`769`** | `TOK_STG_SYS` | `SASS (1)` | `1 → 0` | SM121 `STG.E.SYS` GPU-initiated RDMA / UAR doorbell write | `omkc_direct.om` (`OmkBaseProofs.lean`) |
| **`770`** | `TOK_SASS_EXT` | `SASS (1)` | `0 → 0` | SM121 `EXIT` clean warp retirement | `omkc_direct.om` (`OmkBaseProofs.lean`) |
| **`771`** | `TOK_A64_INC` | `A64 (2)` | `0 → 0` | AArch64 `ADD X0, X0, #1 ; RET` micro-stencil | `omkc_direct.om` (`OmkBaseProofs.lean`) |
| **`772`** | `TOK_A64_GL_ADD` | `A64 (2)` | `2 → 1` | Branchless 5-insn Goldilocks `F_p` addition (`0 MUL`) | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`773`** | `TOK_A64_GL_SUB` | `A64 (2)` | `2 → 1` | Branchless 4-insn Goldilocks `F_p` subtraction (`0 MUL`) | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`774`** | `TOK_A64_GL_SHL` | `A64 (2)` | `1 → 1` | Zero-`MUL` Goldilocks shift-root `2^s mod p` multiply (`w8=2^24, w16=2^12`) | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`775`** | `TOK_A64_GL_MUL` | `A64 (2)` | `2 → 1` | 12-insn branchless ARMv8-A `MUL`+`UMULH` Goldilocks `F_p` multiply (`0` 65-bit overflow) | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`776`** | `TOK_A64_GL_MUL7` | `A64 (2)` | `1 → 1` | Zero-`MUL` Goldilocks `×7` fold (`u^d = 7` reduction) | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`777`** | `TOK_SASS_GL_IMAD` | `SASS (1)` | `2 → 1` | SM121 `IMAD.WIDE / IMAD.HI.U32` 64-bit Goldilocks multiply stencil | `omkc_fp8_stencils.om` (`OmkcFp8Stencils.lean`) |
| **`778`** | `TOK_A64_SCALE9` | `A64 (2)` | `1 → 1` | Superoptimized `9*x` (`ADD X0, X0, X0, LSL #3`, `0x8b000c00`, `1 cyc / 0 MUL`) | `omkc_superopt_loop.om` (`OmkcSuperopt.lean`) |
| **`779`** | `TOK_A64_SCALE7` | `A64 (2)` | `1 → 1` | Superoptimized `7*x` (`LSL X9, X0, #3 ; SUB X0, X9, X0`, `2 cyc / 0 MUL`) | `omkc_superopt_loop.om` (`OmkcSuperopt.lean`) |
| **`780`** | `TOK_A64_H0_EPS` | `A64 (2)` | `1 → 1` | Superoptimized `h0*GL_EPS` (`LSL #32 ; SUB LSR #32`, `2 cyc / 0 MUL`) | `omkc_superopt_loop.om` (`OmkcSuperopt.lean`) |
| **`781`** | `TOK_A64_FUSED_BILIN` | `A64 (2)` | `3 → 1` | Superoptimized `a*x + b*x` (`ADD X9, X0, X1 ; MUL X0, X9, X2`, `5 cyc / 1 MUL`) | `omkc_superopt_loop.om` (`OmkcSuperopt.lean`) |
| **`782`** | `TOK_A64_MM3_FP` | `A64 (2)` | `2 → 1` | Non-commutative Rank-23 `M_3(F_p)` (`23 MUL + 23 UMULH = 46` hw muls, pair-CSE) | `homotopy_mm3_goldilocks.om` (`GoldilocksMm3.lean`) |
| **`783`** | `TOK_A64_MM3_FP8` | `A64 (2)` | `2 → 1` | Non-commutative Rank-23 `M_3(F_{p^8})` (`690` hw muls = `23 × 30`, `12.5×` cliff) | `homotopy_mm3_goldilocks.om` (`GoldilocksMm3.lean`) |
| `784..895` | *(reserved)* | — | — | Open for `v0.4.1+` autonomous `OMH08` + `ATOMG.E.MIN.U64` promotions | — |

## Full 5-Strand `.omk` Seed Helix Bootstrap Receipt (`2026-11-28`, DGX Spark AArch64)

Every strand of `omega-mv/seed/` was packed by native pure-OM-2 `omkc`, verified bit-exact, unpacked purely from `.omk`, and executed end-to-end (`seed0 → hex1 → asm2 → om4 → omc stage1 → stage2 → stage3`) with **zero C, zero `gcc`, zero `as`, zero `ld`, zero LLVM**:

| Strand | Source | Raw Bytes | `.omk` Bytes | Motifs | `basis_hash` | Birth Output | Tamper Neg Ctrl |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| **Strand 0** | `seed0.hex` | `7,903` | `4,469` | `472` | `0xaef20021d9008355` | `seed0.bin` (`408 B`, self-rebuilds) | `exit 61` |
| **Strand 1** | `hex1.hex` | `13,771` | `5,739` | `512` | `0x7f1969e2deb9c4b1` | `hex1.bin` (`776 B`, self-rebuilds) | `exit 61` |
| **Strand 2** | `asm2.hex1` | `43,122` | `12,534` | `512` | `0xa2780776c3b14a4f` | `asm2.bin` (`2,464 B`, bit-exact) | `exit 61` |
| **Strand 3** | `om4.s` + `tables.s2` | `101,166` | `41,133` | `512 + 361` | `0xe9c8fa9cf784d2fc` | `om4.bin` (`16,200 B`, bit-exact) | `exit 61` |
| **Strand 4** | `omc.om` | `621,789` | `303,689` | `512` | `0x7abeea74381dbce6` | `omc` (`stage1 == stage2 == stage3 == pinned`) | `exit 61` |
| **Total** | **Full Seed Helix** | **`787,751`** | **`367,564` (`2.14×`)** | — | — | `SHA-256 = 85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134` | **5/5 PASS** |
