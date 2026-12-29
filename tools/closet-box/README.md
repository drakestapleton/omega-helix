# `tools/closet-box` — The `$0/Month` "Fire AWS, Cloudflare, and OpenAI" Sovereign Appliance

**What this unlocks:** One `$60` Raspberry Pi 5 (`omega-edge.target`: pure-OM-2 TLS 1.3 SNI router, static web edge, private Git Forge, online `omc`, Strand Exchange, Fleet Watch) paired with one quiet DGX Spark box (`omega-router` private AI + 64 GiB driverless GB10 VFIO + direct PCIe reflex doorbell + `omrun` disposable software) — running web hosting, Git, security, and private AI with **zero AWS bill, zero Cloudflare, zero Docker on edge, and zero data leaving the building**.

## Modules

| File | Role | Dependencies |
| --- | --- | --- |
| `closet_audit.om` | `9.0 KB` pure seeded OM-2 sovereignty auditor (compiles for AArch64 Linux on Pi 5 & Spark). Probes all 11 Pi 5 edge services + Spark AI/VFIO over raw TCP (`socknew`/`connect`), enforces strict RFC1918/loopback zero-egress firewalling (`rc=52` on any public IP), and verifies closed-port negative control (`rc=51`). | Zero C, zero libc, zero Python, zero Docker |
| `closet-box.sh` | One-command unified 3-pillar verifier (`~/.local/bin/closet-box`): audits Spark Compute/AI + Pi 5 Edge (`11/11` services) + public `HTTP 200` checks (`www.aienos.com`, `github.com`, `hopbot.org`) + `omrun` disposable native binary execution. | Pinned `omc` |

## Usage

```sh
# Run unified 3-pillar Closet Box audit from MacBook (probes Spark + Pi 5 + public edge + omrun)
closet-box

# Or run the 9 KB pure-OM-2 static ELF directly on Pi 5 or Spark:
/tmp/closet-audit selftest
/tmp/closet-audit pi5
/tmp/closet-audit spark
/tmp/closet-audit lan
```

## Verified Pi 5 Edge Receipt (`2026-11-29`, `hub` `Linux/aarch64`)
- Binary: `9.0 KB` static AArch64 ELF (`0` libc, compiled locally on Pi 5 with pinned `omc`)
- Selftest: `CLOSET_BOX_SELFTEST: PASS (2/2 neg_ctrls, zero_cloud_egress=1)` (`rc=51` closed port, `rc=52` blocked public IP `8.8.8.8`)
- Live Pi 5 Edge: `CLOSET_BOX_AUDIT: PASS plane=pi5-edge services_up=11/11 cloud_bill_usd=0 docker_edge=0 egress_blocked=1` (`36–187 µs` connect latency across all 11 services)
- Public domains: `https://www.aienos.com/` (`HTTP 200`), `https://github.com/drakestapleton` (`HTTP 200`), `https://hopbot.org/` (`HTTP 200`)
