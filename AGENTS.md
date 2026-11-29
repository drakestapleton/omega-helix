# Omega Helix Agent Contract

Every automated and interactive CLI agent operating in `omega-helix` **MUST** read and obey [`docs/V1-FREEZE-CONTRACT.md`](docs/V1-FREEZE-CONTRACT.md).

Key binding rules:
1. **No unsolicited follow-up scope:** Report the verified receipt for the requested task and stop. Do not append speculative menus or unrequested side-quests.
2. **Closed substrate scope:** Only **M2 (`v0.5.0`)** and **M3 (`v1.0.0`)** in `docs/V1-FREEZE-CONTRACT.md` remain before full substrate freeze.
3. **Frozen invariants:** `Slots 768..783` (`RUNG4_BASIS_HASH = 0x949e18774e11f38e`), `OMKP` `flags = 0x03` / `0x05`, pure seeded `OM-2` (`omc`, zero C/Python/`libc`/CUDA/`nvidia.ko`), `aien_gpu.ko` permanently quarantined (`chmod 000`), Spark `efivarfs ro` / no `0x06000000`–`0x0600FFFF` MMIO / no unapproved reboots, and Pi 5 `:9490` LAN-only isolation.
