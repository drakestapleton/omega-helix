# `tools/omkc` — Pure Seeded-OM-2 `.omk` Self-Bootstrapping Compiler, Wire Firewall & Zero-Header Telepathy Fabric

100% pure seeded Omega (`om2`, zero C, zero `gcc`, zero Python, zero LLVM).

## What This Unlocks

Instead of shipping kilobytes of raw `.om` text or human JSON between droids and compilers, `.omk` (`OMK01`) compiles programs into compact 10-bit motif DAG streams (`2.03×` on raw `.om`, `19.84×` on `.omg` canonical ASTs), self-bootstraps to a bit-identical fixed point, enforces `O(1)` ingress gates before touching a GPU, and lowers hardware motifs (`768..895`) directly into native SM121 SASS (`OMMA.SF.SP.168128`, `STG.E.SYS`, `EXIT`) and AArch64 machine code without unpacking back to `.om`.

## Modules

| File | Role | Verified Receipt (`2026-11-28`) |
| --- | --- | --- |
| `omkc.om` | Self-bootstrapping `OMK01` Re-Pair motif-DAG compressor, bit-exact verifier, and `OMKP` 24-byte wire frame + `O(1)` ingress firewall (`Gate 62`/`63`). | Stage 0 = Stage 1 = Stage 2 pre-codesign Mach-O `SHA-256 = 9f4983b7aceac63a...df9675ce`; `omkc.om` (`11,675 B`) → `5,752 B` (`2,950` tokens, `512` motifs, `basis_hash=0x35456d2a49a494dc`); negative controls: 1-byte tamper `exit 61`, bad `basis_hash` `exit 62`, invalid verb `exit 63`. |
| `omkc_direct.om` | Rung-4 motif-native direct stencil compiler (`.omk` → SM121 SASS / AArch64 with zero `.om` unpack + `Gate 64` arity/sort drop). | `OMKC_DIRECT_RUNG4: PASS` (`sass_bytes=48`, `a64_bytes=8`, `omma_w0=0x0800747f`); unclosed tile & cross-sort injection dropped with `code=64`. |
| `telepathy.om` | Silicon-native zero-header address-encoded grammar (`raddr = Base \| (Verb_2b << 22) \| (TypeSort_4b << 18) \| (Slot_10b << 8)`), 4 MiB content-addressed holographic law blackboard (`16,384 × 256 B`), 64-bit lattice CAS, and live 2:4 sparse NVFP4 row graft. | `TELEPATHY_FABRIC: PASS` (`header_bytes=0`, `rkey_perm_neg_ctrl PASS`, `blackboard_cas PASS final_cost=19`, `nvfp4_weight_graft PASS row=712 ver=1 e8m0=127`). |

## Build & Verify (macOS Apple Silicon `omc`)

```sh
~/.local/bin/omc < tools/omkc/omkc.om > build/omkc/omkc_stage0
chmod +x build/omkc/omkc_stage0 && codesign -s - -f build/omkc/omkc_stage0
build/omkc/omkc_stage0 pack tools/omkc/omkc.om build/omkc/omkc_s0.omk
build/omkc/omkc_stage0 verify tools/omkc/omkc.om build/omkc/omkc_s0.omk
```
