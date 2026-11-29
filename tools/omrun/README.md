# `tools/omrun` — Disposable, Instant Software (Refinery-Wired, Pure Seeded OM-2)

**What this unlocks:** You stop installing `800 MB` apps or waiting 30 seconds for fragile Python/`npm` scripts. State a job — your machine synthesizes a contract-checked pure-Omega program, verifies it through the **Omega Refinery** (`OMK01` motif-DAG + `OMKP` Gate 62/63 ingress firewall + Trickster CEGIS zero-waste teacher gating), compiles a **`1.4–33 KB` native binary** in milliseconds, runs it, and immediately deletes the binary from disk (`disposed=1`). On repeat jobs, the Refinery Atlas hits with **zero AI calls**.

## Architecture

| File | Role | Dependencies |
| --- | --- | --- |
| `omsynth.om` | Portable pure seeded OM-2 job synthesizer + bit-exact `OMK01` Re-Pair unpacker (`fib`, `primes`, `wc`, `hash`, `hex`, `stats`, `bench`, `omk`). Compiles identically for Apple Silicon macOS (`target a64macos`) and AArch64 Linux. | Zero C, zero Python, zero libc |
| `omrun_linux.om` | 100% pure seeded OM-2 autonomous disposable runner (`27 KB` static AArch64 ELF) for DGX Spark & Raspberry Pi 5. Includes raw TCP (`socknew`/`connect`) `--ai` synthesis against Spark `omega-router` (`:18090`, `qwen3.6-35b-a3b-w4-mtp`), `omc` compile, `execprog`, `unlink` + `stat` disposal proof, and receipt emission. | Zero shell, zero libc, zero Docker |
| `omrun.sh` | Apple Silicon macOS Refinery runner (`~/.local/bin/omrun`). Wires `omsynth-macos` + `omkc-macos` (`pack`/`verify`/`frame`/`gate`) + `~/.local/bin/omc` (embedded Mach-O ad-hoc signature, zero `codesign`) + Refinery Atlas (`~/.cache/omega-refinery/atlas`) + Spark `--ai` fallback with 1 automatic `omc` error self-heal retry. | Pinned `omc` + `omkc` |
| `gate.sh` | Reproducible cross-platform verification gate with 3 negative controls (`exit 109` OM-2 contract trap, `exit 61` invalid `OMK01`, `exit 62` tampered Atlas `OMKP` frame drop). | `omc` |

## Usage

```sh
# Local instant disposable runs (0 network, Refinery Atlas promotes ~800 B .omk, destroys 33 KB binary)
omrun fib 50
omrun primes 50000
omrun wc README.md
omrun hash sovereign-intelligence
omrun stats 10 -5 42 100 3
omrun bench 5000000

# Direct OMK01 motif-DAG disposable execution
omrun omk program.omk

# Live private AI synthesis via Spark omega-router (qwen3.6-35b-a3b-w4-mtp) + Trickster CEGIS gate
omrun --ai "print the first 10 powers of 2"
```

## Verified Hardware Receipts (`2026-11-29`)

| Hardware Plane | Target Binary | `fib 50` Size / Total | `primes 50000` Size / Total | Gate & Negative Controls |
| --- | --- | ---: | ---: | --- |
| **Apple Silicon MacBook** (`Darwin/arm64`) | Native Mach-O (embedded sig, `0` `codesign`) | `33,184 B` / `51 ms` (Atlas HIT, `9 ms` compile) | `33,184 B` / `69 ms` (`11 ms` compile) | `9/9 PASS` (`exit 109`, `exit 61`, `exit 62` Gate drop) |
| **DGX Spark GB10** (`Linux/aarch64`) | Static ELF (`0` libc, `27 KB` runner) | `1,436 B` / `0 ms` (`< 1 ms`) | `1,656 B` / `2 ms` | `7/7 PASS` (`exit 109`, `exit 61`, `disposed=1`) |
| **Raspberry Pi 5** (`hub`, `Linux/aarch64`) | Static ELF (`0` libc) | `1,436 B` / `1 ms` | `1,656 B` / `3 ms` | Verified live (`disposed=1`, `exit=0`) |

> Note: `--ai` live `q36-35b` synthesis is implemented in both `omrun_linux.om` and `omrun.sh` (`NOT_RUN` in this gate to avoid cold-booting the 35B GPU model during offline CI).
