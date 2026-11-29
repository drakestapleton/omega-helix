# `omega-helix` `v0.4.2` Evidence Receipt — OMKP v2 128-Bit $\mathbb{F}_{p^8}$ STARK Edge

- **Release:** `v0.4.2` (`OMKP v2` `flags = 0x05` 128-bit $\mathbb{F}_{p^8}$ STARK Prover + Raspberry Pi 5 Edge Verifier, preserving `v0.4.1` `flags = 0x03` compatibility)
- **Date:** `2026-11-28`
- **Pinned Basis Hash:** `0x949e18774e11f38e` (canonical Rung-4 Slots `768..783`)
- **Compiler:** Pure seeded `OM-2` (`$HOME/canon/omega-mv/seed/out/omc`, zero C, zero `libc`)
- **Hardware Scope:**
  - **Prover:** `spark-b87b` (`192.168.1.108`, Grace Cortex-X925 AArch64, `25 KB` static ELF)
  - **Verifier:** Raspberry Pi 5 (`192.168.1.192:9490`, Cortex-A76 AArch64, `50 KB` static ELF, LAN-only UFW `192.168.1.0/24 -> 9490/tcp`)
  - **GPU / Driver Safety:** `aien_gpu.ko` untouched (`RCCA-SPARK-DMA-UAF-20261126` quarantine honored), `XID_DELTA=0` (`XID_COUNT=0`), Spark UEFI NVRAM untouched (`efivarfs ro`), live Pi 5 `omega-edge.target` (`:80/:443`) untouched.

---

## 1. ZK-STARK Soundness & Parameter Floor (2026-11-28 Audit Standard)

| Parameter | Value | Audit Requirement |
| :--- | :--- | :--- |
| Base field | Goldilocks $p = 2^{64} - 2^{32} + 1$ | Exact 64-bit prime |
| `extension_degree` | `8` ($\mathbb{F}_{p^8} = \mathbb{F}_p[x]/(x^8 - 7)$, 512-bit challenge space) | `>= 2` ($\mathbb{F}_{p^2}+$) |
| Evaluation domain | $N = 128$, trace length $16$, `blowup = 8` ($\rho = 1/8$) | Full coset LDE ($g \cdot \omega_{128}^i$, $g = 7$) |
| FRI folding rounds | `4` ($128 \to 64 \to 32 \to 16 \to c_{\text{final}} \in \mathbb{F}_{p^8}$) | Evaluation-domain symmetric folding |
| Query count $q$ | `68` | `68` openings per proof |
| `proven_johnson_bits` | `102` ($\lfloor 68 \cdot 1.5 \rfloor = 102$ bits) | `>= 100` bits proven |
| `conjectured_soundness_bits` | `204` ($68 \cdot 3 = 204$ bits) | `>= 128` bits conjectured |
| Hash / Merkle commitment | 256-bit (`32 B`) Poseidon2-`E2M1` `{1, 2, 3}` (5 roots: `root_trace`, `root_fri[0..3]`) | 128-bit collision resistance |
| Fiat-Shamir binding | `OMKP header[0..24]` + `tokens[24..29]` + `Public IO[29..61]` + 5 roots + `c_final` | Full transcript binding |
| Raw `trace_c` transmitted | `0` bytes (never transmitted) | Zero-trace proof wire format |
| Total `OMKP v2` wire size | `100,381` bytes (`<= 131,072` `MAX_PKT_BYTES < 135,168` `REQ_CAP`) | Lean 4 proved |

---

## 2. Lean 4 Formal Verification (Spark Lean 4.36.0)

- **File:** `docs/proofs/OmkpV2StarkEdge.lean`
- sorry_count: 0
- native_decide_count: 0
- axioms: [propext, Classical.choice, Quot.sound]
- `broken_model_controls: 3/3` (`negative_controls: PASS` — `neg_ctrl_v2_gates_85_86_87`: Gate 85 Merkle/header, Gate 86 FRI colinearity, Gate 87 AIR quotient)
- **Theorems verified (`5/5 PASS`):**
  1. `omkp_v2_packet_fits_128k` — exact `100,381 B` packet fits within `131,072 B` `MAX_PKT_BYTES` and `135,168 B` `REQ_CAP`.
  2. `fri_eval_domain_colinearity_exact` — zero-inversion FRI colinearity identity $x_r (y_+ + y_-) + \alpha_r (y_+ - y_-) = 2 x_r y_{\text{next}}$.
  3. `air_transition_quotient_sound` — zero-inversion Fibonacci AIR quotient identity $(P_2 - P_1 - P_0)(x - \omega_{16}^{14})(x - \omega_{16}^{15}) = (x^{16} - 1) Q(x)$.
  4. `omkp_v2_128bit_soundness` — `proven_johnson_bits = 102 >= 100`, `conjectured_soundness_bits = 204 >= 128`, `extension_degree = 8 >= 2`.
  5. `neg_ctrl_v2_gates_85_86_87` — `broken_model_controls` proving distinct rejection codes `85` (Merkle/header), `86` (FRI colinearity), and `87` (AIR quotient) all map to `HTTP 403`.

---

## 3. Live Cross-LAN Execution (`192.168.1.108` → `192.168.1.192:9490`)

### 3.1 Spark Prover & Pi 5 Daemon Self-Test
- **Prover (`tools/omkc/omkp_v2_prover.om` → `/tmp/v042/omkp_v2_prover`, `25 KB`):**
  - `OMKP_V2_PROVER PASS bytes=100381 queries=68 proven_bits=102 conj_bits=204 root0=0x622e81806b54801e`
  - Wall-clock proving time on Grace Cortex-X925: **`16 ms`**
- **Pi 5 Verifier (`tools/omkc/omega_edge.om` → `/tmp/v042/omega_edge`, `50 KB`):**
  - Pi 5 Cortex-A76 `--selftest`: `OMEGA_EDGE_V041: PASS` (`accepted=3 dropped=5 tag0=0x4321bba25f7e3a76`)
  - Daemon live on `192.168.1.192:9490` (`PID 3311222`): `GET /healthz` → `HTTP 200` (`"version":"v0.4.2"`).

### 3.2 End-to-End Cross-LAN Matrix & Negative Controls

| # | Test Case | Payload | Expected | Observed HTTP / Gate | End-to-End Time |
| :- | :--- | :--- | :--- | :--- | :--- |
| 1 | `v0.4.1` backward compat (`flags=0x03`) | `61 B` sealed OMKP | `200 / 0` | `HTTP 200` (`code:0, accepted:1`) | `2.29 ms` |
| 2 | `v0.4.2` honest `OMKP v2` STARK (`flags=0x05`) | `100,381 B` STARK | `200 / 0` | `HTTP 200` (`code:0, accepted:2`) | `59.72 ms` |
| 3 | **NC1a** Header `msg_id` 1-bit tamper (`byte 16`) | `100,381 B` tampered | `403 / 85` | `HTTP 403` (`code:85, dropped:1`) | `7.99 ms` |
| 4 | **NC1b** Merkle path 1-bit tamper (`byte 350`) | `100,381 B` tampered | `403 / 85` | `HTTP 403` (`code:85, dropped:2`) | `9.83 ms` |
| 5 | **NC2** High-degree FRI forge (`c_final + 1`, valid Merkle & AIR) | `100,381 B` forged | `403 / 86` | `HTTP 403` (`code:86, dropped:3`) | `9.17 ms` |
| 6 | **NC3** AIR quotient forge (`Q[i] + 1`, valid `root_trace` Merkle) | `100,381 B` forged | `403 / 87` | `HTTP 403` (`code:87, dropped:4`) | `7.71 ms` |

- **Final Pi 5 `/healthz`:** `{"status":"ok","node":"omega-edge-pi5","version":"v0.4.2","basis_hash":"0x949e18774e11f38e","accepted":2,"dropped":4}`

---

## 4. Read-Only Spark ACPI IORT Audit (`omega-iort-audit`)

- **Command:** Read-only `omega-iort-audit` on `spark-b87b` (no reboot performed).
- verdict: BLOCKED_HARDWARE
- **Output:**
  - `OMEGA_IORT_AUDIT: table=/sys/firmware/acpi/tables/IORT len=3904 rev=6 nodes=68`
  - `RMR_NODE idx=50 flags=0x00000010 remap_permitted=0 mem_ranges=3`
  - `iort_status: NON_RELAXABLE_DIRECT_RMR_PRESENT`
- **Staged override readiness:** `/home/drakestapleton/work/omega-gpu-vfio/iort-stage/kernel/firmware/acpi/iort.aml` (`3,904 B`) confirmed present and staged for a future planned reboot.

---

## 5. Artifact SHA-256 Checksums

- `docs/proofs/OmkpV2StarkEdge.lean`: `32cbbdf88251a7f0e893c117db67d2e769300d38dcab67ad0785277e3627b629`
- `tools/omkc/omkp_v2_prover.om`: `05d929b29d0a64f87617df168f3bfa446deed4dfdee2c1aeee085ae01db69648`
- `tools/omkc/omega_edge.om`: `2eef569e8b1002bdaf66a538243a92f7f1b079642753505f2a09788a393b4f4b`
- `/tmp/v042/omkp_v2_prover` (Spark AArch64 ELF, `25 KB`): `94fc51c2320baed694083a138099143d84791f6b57684c0c9516a1e7ec84dec5`
- `/tmp/v042/omega_edge` (Pi 5 / Spark AArch64 ELF, `50 KB`): `c65609e166fba06fa1461b1af4ed4a1af2ce1cca230b34d8667223673e6e4251`
- `/tmp/v042/proof_v2.omkp` (`100,381 B` honest `OMKP v2` STARK): `e49408f646f9874b52dbc5c4bf9273d1a00e45d0d9eb35a7e663c7de481ad095`
