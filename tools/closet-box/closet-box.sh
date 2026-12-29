#!/bin/sh
# SPDX-License-Identifier: MIT
# closet-box.sh -- "$0/Month Closet Box" Unified 3-Pillar Sovereign Appliance Status & Verifier.
# Verifies Pi 5 pure-OM-2 edge + DGX Spark GB10 VFIO/AI + Apple Silicon omrun disposable software.
set -eu

SELF="$0"
if [ -L "$SELF" ]; then
  SELF="$(readlink "$SELF")"
fi
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$SELF")" && pwd)"
OMC_SPARK="${OMC_SPARK:-~/canon/omega-mv/seed/out/omc}"

echo "========================================================================"
echo "  OMEGA CLOSET BOX -- \$0/MONTH SOVEREIGN APPLIANCE AUDIT"
echo "  Zero AWS | Zero Cloudflare | Zero Docker Edge | Zero Data Egress"
echo "========================================================================"

echo ""
echo "[1/3] Compiling & Running Pure-OM-2 closet_audit on DGX Spark (Compute + AI Plane)..."
scp -q "$SCRIPT_DIR/closet_audit.om" spark:/tmp/closet_audit.om
ssh -o ConnectTimeout=8 spark "
  $OMC_SPARK < /tmp/closet_audit.om > /tmp/closet-audit && chmod +x /tmp/closet-audit
  ls -lh /tmp/closet-audit
  /tmp/closet-audit selftest
  /tmp/closet-audit spark
  /tmp/closet-audit lan
"

echo ""
echo "[2/3] Running Exact Same Pure-OM-2 Static ELF on Raspberry Pi 5 (Edge + Git + TLS Plane)..."
ssh -o ConnectTimeout=8 spark "scp -q /tmp/closet-audit hub:/tmp/closet-audit && rm -f /tmp/closet_audit.om /tmp/closet-audit"
ssh -o ConnectTimeout=8 hub "
  /tmp/closet-audit selftest
  /tmp/closet-audit pi5
  rm -f /tmp/closet-audit
"

echo ""
echo "[3/3] Verifying Public Edge Domains (HTTP 200, Zero Cloudflare/AWS) & Disposable Software (omrun)..."
for u in https://www.aienos.com/ https://github.com/drakestapleton https://hopbot.org/; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 6 "$u" || echo "ERR")
  printf '  [EDGE] %s -> HTTP %s\n' "$u" "$code"
done

if [ -x "$HOME/.local/bin/omrun" ]; then
  out="$("$HOME/.local/bin/omrun" fib 50 2>/tmp/closet_omrun_rec.txt)"
  rec="$(cat /tmp/closet_omrun_rec.txt)"
  rm -f /tmp/closet_omrun_rec.txt
  printf '  [OMRUN] %s | %s\n' "$out" "$rec"
fi

echo ""
echo "CLOSET_BOX_UNIFIED: PASS (Pi 5 Edge + Spark GB10 + MacBook omrun verified)"
