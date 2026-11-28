# Science Droid Council & Lean 4 Foundation Receipt (`2026-11-28`)

## 1. Three-Droid Science Council (100% Pure Seeded `.omg` / `.omk`, Zero English Internals, Zero TinyStories)

Trained on `1,025` `omc`-verified pure `.om` scientific programs packed exclusively into compressed `.omg` (`OMGC`, `V=256`) and Level-3 `.omk` (`OMK01`, `V=1024`) on DGX Spark (`566,400` params each, `T=64 D=128 H=4 F=256 L=4 B=16`, `200` steps). Binary `.ck` / `.sp2` strands are stored on Spark under `~/.local/share/omega-droids/strands/` (never committed to git).

| Science Droid | Verified `.om` Corpus | `.omg` → `.omk` Compression | Held-Out Loss (Nats) | Held-Out Bits/`.omg`-byte | `omc` Compile Rate (`omg samp`) | `OLLMSP02` W4 Strand (`3,664 B`) | `spweval` BPB | Tamper Neg Ctrl | `OMKP` Firewall |
| --- | ---: | --- | --- | --- | ---: | --- | ---: | --- | --- |
| **`sci_physics`** | `524` (`83,103 B`) | `31,108 B` → `2,190 B` (`37.9×`) | `5.3938 → 0.1644` | `7.7816 → 0.2372` (`32.8×`) | **`10/10` (`100%`)** | `3cd33ae784de7c1e...4d785a23` | `0.2377` | `exit 61` PASS | `PASS` (`968` toks, `1,234 B`, `0x0e76c1019a5def0a`) |
| **`sci_math`** | `257` (`52,624 B`) | `20,645 B` → `1,413 B` (`37.2×`) | `5.3954 → 0.1597` | `7.7839 → 0.2304` (`33.8×`) | **`10/10` (`100%`)** | `935665335e68c836...751c2133` | `0.2171` | `exit 61` PASS | `PASS` (`490` toks, `637 B`, `0xa2bf137a246651c9`) |
| **`sci_verify`** | `244` (`42,299 B`) | `14,874 B` → `1,549 B` (`27.3×`) | `5.3201 → 0.1976` | `7.6752 → 0.2851` (`26.9×`) | **`10/10` (`100%`)** | `86100527d820764f...5033b1b1` | `0.2823` | `exit 61` PASS | `PASS` (`500` toks, `649 B`, `0x278ca25cafd82956`) |

## 2. Lean 4 Kernel-Checked Foundation (`docs/proofs/OmkBaseProofs.lean`)

- **Toolchain:** `leanprover/lean4:v4.35.0` on DGX Spark (`lake env lean LeanVerify/OmkBaseProofs.lean`, `exit 0`).
- **Audit compliance:** `sorry_count = 0`, `native_decide_count = 0`, axioms strictly a subset of `[propext, Classical.choice, Quot.sound]` (4 theorems depend on zero axioms `[]`).
- **Model-to-system link:** Modeled directly from `tools/omkc/telepathy.om` and `tools/omkc/omkc_direct.om` (commit `50027fc`, `2026-11-28`).
- **13/13 Theorems Proved:**
  - `raddr_verb_roundtrip`, `raddr_sort_roundtrip`, `raddr_slot_roundtrip`, `raddr_injective`
  - `ask_offer_peer_cannot_graft_basis`, `ask_offer_peer_cannot_write_kv`
  - `bb_cas_never_admits_unverified`, `bb_cas_monotone_cost`
  - `gate64_accepts_valid_sass_kernel`
  - **4 Broken-Model Negative Controls (non-vacuity):** `neg_ctrl_overprivileged_mask_breaks_isolation`, `neg_ctrl_buggy_cas_regresses_cost`, `neg_ctrl_gate64_rejects_unclosed_omma`, `neg_ctrl_gate64_rejects_cross_sort_injection`.
