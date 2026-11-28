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
