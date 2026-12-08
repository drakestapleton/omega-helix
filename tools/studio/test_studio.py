#!/usr/bin/env python3
"""Comprehensive stdlib unittest suite for Omega Studio backend, server, and CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent
TOOLS_DIR = STUDIO_DIR.parent
REPO_ROOT = TOOLS_DIR.parent
OPENWALDO_DIR = TOOLS_DIR / "openwaldo"

for _p in (str(STUDIO_DIR), str(OPENWALDO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalog as studio_catalog  # noqa: E402
import chain_runner as runner  # noqa: E402
import cli as studio_cli  # noqa: E402
import openwaldo_bridge as ow_bridge  # noqa: E402
import server as studio_server  # noqa: E402


class StudioTestCase(unittest.TestCase):
    bin_dir: Path
    tmp_root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="omega-studio-test-")).resolve()
        # Resolve or build binaries once for the entire test suite
        resolved = runner.ensure_binaries(["ollm", "ollm_univ", "ollm_interchange", "ollm_waldo"])
        cls.bin_dir = resolved["ollm"].parent
        cls.bins = resolved

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------ 1. Catalog

    def test_catalog_load_search_and_spdx_normalization(self) -> None:
        res = studio_catalog.search_catalog()
        self.assertTrue(res["ok"])
        self.assertEqual(res["total"], 73)
        self.assertEqual(res["count"], 73)
        self.assertGreaterEqual(len(res["facets"]["categories"]), 5)
        self.assertGreaterEqual(len(res["facets"]["licenses"]), 5)
        self.assertGreaterEqual(len(res["facets"]["prog_languages"]), 2)
        self.assertIn("local_presets", res)

        # SPDX normalization on stack-v2-edu (huge composite license list)
        s_res = studio_catalog.search_catalog(q="stack-v2-edu")
        self.assertGreaterEqual(s_res["count"], 1)
        edu = s_res["corpora"][0]
        self.assertEqual(edu["name"], "stack-v2-edu")
        self.assertGreater(edu["license_count"], 4)
        self.assertIn("more (", edu["license_summary"])
        self.assertIn("Apache-2.0", edu["license_tags"])
        self.assertIn("MIT", edu["license_tags"])

        # Category & license filtering
        code_res = studio_catalog.search_catalog(category="code")
        self.assertGreater(code_res["count"], 0)
        self.assertTrue(all(c["category"] == "code" for c in code_res["corpora"]))

        mit_res = studio_catalog.search_catalog(license="MIT")
        self.assertGreater(mit_res["count"], 0)
        self.assertTrue(all("MIT" in c["license_tags"] for c in mit_res["corpora"]))

        go_res = studio_catalog.search_catalog(prog="Go")
        self.assertGreater(go_res["count"], 0)

    def test_materialize_waldo_without_cli_returns_guidance(self) -> None:
        if shutil.which("waldo"):
            self.skipTest("waldo CLI is installed on this host")
        out = self.tmp_root / "waldo_mat"
        res = studio_catalog.materialize_waldo("code/permissive", out)
        self.assertFalse(res["ok"])
        self.assertFalse(res["installed"])
        self.assertTrue(res["guidance"])

    # ------------------------------------------------------------------ 2. Local Dataset Prep

    def test_prepare_local_dataset_preset_and_folder_verified_by_ollm_waldo(self) -> None:
        # Starter preset -> EXPORT.json -> openwaldo_bridge + ollm-waldo
        out_preset = self.tmp_root / "ds_preset"
        res = studio_catalog.prepare_local_dataset(
            "omega-starter",
            out_preset,
            name="starter",
            ollm_waldo=self.bins["ollm_waldo"],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["kind"], "preset")
        self.assertGreater(res["total_docs"], 10)
        self.assertTrue(res["waldo_summary"].startswith("W "))
        self.assertTrue((out_preset / "EXPORT.json").is_file())

        # Inspect generated EXPORT.json dir
        insp = studio_catalog.inspect_dataset(path=str(out_preset))
        self.assertTrue(insp["ok"])
        self.assertEqual(insp["kind"], "export_dir")
        self.assertTrue(insp["export_verified"])

        # Re-ingest existing EXPORT.json dir
        res2 = studio_catalog.prepare_local_dataset(
            out_preset,
            self.tmp_root / "ds_reexport",
            ollm_waldo=self.bins["ollm_waldo"],
        )
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["kind"], "export_dir")

        # Raw local folder with .md + .om + .py files
        raw_dir = self.tmp_root / "raw_corpus"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            (raw_dir / f"doc_{i:02d}.md").write_text(
                f"# Omega Helix Doc {i}\nSovereign intelligence runs cleanly on owned hardware.\n" * 6,
                encoding="utf-8",
            )
        out_local = self.tmp_root / "ds_local"
        res3 = studio_catalog.prepare_local_dataset(
            raw_dir,
            out_local,
            name="raw",
            ollm_waldo=self.bins["ollm_waldo"],
        )
        self.assertTrue(res3["ok"])
        self.assertEqual(res3["total_docs"], 12)
        self.assertTrue(res3["waldo_summary"].startswith("W 12 "))

    # ------------------------------------------------------------------ 3. Estimation & Validation

    def test_estimate_chain_exact_params_and_validation(self) -> None:
        # Legacy DNA exact formula: V*D + T*D + L*(4*D^2 + 2*D*F + 2*D) + D
        # For V=256, T=16, D=16, H=2, F=32, L=2 -> 256*16 + 16*16 + 2*(1024+1024+32) + 16 = 4096+256+4160+16 = 8528
        est_dna = runner.estimate_chain({
            "name": "est-dna",
            "mode": "hybrid",
            "arch": "gpt",
            "tokenizer": "byte",
            "V": 256, "T": 16, "D": 16, "H": 2, "F": 32, "L": 2, "B": 2,
            "base_steps": 10, "lr_micro": 3000,
            "strands": [
                {"id": "a", "name": "Code", "add_layers": 1, "steps": 6},
                {"id": "b", "name": "Docs", "add_layers": 1, "steps": 6},
            ],
            "export_hf": True, "export_gguf": True,
        })
        self.assertTrue(est_dna["valid"], est_dna["error"])
        self.assertEqual(est_dna["base_params"], 8528)
        self.assertEqual(est_dna["params"], 8528 + 2 * (4 * 256 + 2 * 16 * 32 + 32))
        self.assertEqual(est_dna["tok_bytes"], 1)
        node_ids = {n["id"] for n in est_dna["dag"]["nodes"]}
        self.assertTrue({"base-data", "base-model", "merkle-lock", "strand-a", "strand-b", "spclip", "ck04-upgrade", "export-hf", "export-gguf", "bom"}.issubset(node_ids))

        # Universal Qwen3 u32 vocab
        est_u = runner.estimate_chain({
            "name": "est-qwen3",
            "mode": "universal",
            "arch": "qwen3",
            "tokenizer": "u32",
            "V": 70000, "T": 32, "D": 32, "H": 4, "H_KV": 2, "F": 64, "L": 2, "B": 2,
        })
        self.assertTrue(est_u["valid"], est_u["error"])
        self.assertEqual(est_u["tok_bytes"], 4)
        self.assertGreater(est_u["params"], 4_000_000)

        # Invalid: looped core + DNA strands refused before launch
        bad = runner.estimate_chain({
            "mode": "dna", "V": 256, "T": 16, "D": 16, "H": 2, "F": 32, "L": 4, "B": 2,
            "LP": 1, "LC": 2, "NP": 2,
            "strands": [{"id": "s1", "name": "S1", "add_layers": 1, "steps": 5}],
        })
        self.assertFalse(bad["valid"])
        self.assertIn("Looped core", bad["error"])

    def test_estimate_chain_120m_multi_strand_dna_bf16(self) -> None:
        est = runner.estimate_chain({
            "name": "code-dna120m",
            "mode": "dna",
            "arch": "custom",
            "tokenizer": "bpe",
            "V": 4096, "T": 256, "D": 768, "H": 12, "H_KV": 12, "F": 3072, "L": 16, "B": 16,
            "base_steps": 2000, "lr_micro": 1500,
            "use_gpu": True, "gpu_precision": "bf16", "save_every": 250,
            "strands": [
                {"id": "strand-code", "name": "Code", "add_layers": 1, "steps": 500, "lr_micro": 2000, "weight": 500, "use_fcachem": False},
                {"id": "strand-agentic", "name": "Agentic Coordination", "add_layers": 1, "steps": 500, "lr_micro": 2000, "weight": 500, "use_fcachem": False},
            ],
        })
        self.assertTrue(est["valid"], est["error"])
        self.assertGreaterEqual(est["base_params"], 116_000_000)
        self.assertGreaterEqual(est["params"], 130_000_000)
        self.assertEqual(est["tok_bytes"], 2)
        cmds = est["resolved_cmd_preview"]
        self.assertTrue(any("gtrainb base.ck train.tok 2000 250" in c for c in cmds), cmds)
        self.assertTrue(any("gtrainb strand-code.ck strand-code.tok 500 250 16" in c for c in cmds), cmds)
        self.assertTrue(any("gtrainb strand-agentic.ck strand-agentic.tok 500 250 16" in c for c in cmds), cmds)

        # Verify UI exposes 120M DNA scale tier and Code + Agentic Coordination card
        html = (STUDIO_DIR / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('value="dna120m"', html)
        self.assertIn("Code + Agentic Coordination", html)

    def test_spiral_weave_plan_presets_pillars_and_api(self) -> None:
        import spiral as studio_spiral

        pres = studio_spiral.list_presets_and_pillars()
        self.assertTrue(pres["ok"])
        self.assertEqual(pres["pillar_count"], 8)
        self.assertEqual(pres["strand_catalog_count"], 64)
        preset_ids = {p["id"] for p in pres["presets"]}
        self.assertEqual(preset_ids, {"mini64", "mid256", "flagship2048"})

        p_mini = studio_spiral.plan_spiral({"preset": "mini64"})
        self.assertTrue(p_mini["valid"], p_mini["error"])
        self.assertEqual(p_mini["n_strands"], 64)
        self.assertEqual(p_mini["effective_layers"], 32)
        self.assertGreaterEqual(p_mini["total_params"], 1_000_000_000)

        p_mid = studio_spiral.plan_spiral({"preset": "mid256"})
        self.assertTrue(p_mid["valid"], p_mid["error"])
        self.assertEqual(p_mid["n_strands"], 256)
        self.assertGreaterEqual(p_mid["total_params"], 4_000_000_000)

        p_flag = studio_spiral.plan_spiral({"preset": "flagship2048"})
        self.assertTrue(p_flag["valid"], p_flag["error"])
        self.assertEqual(p_flag["n_strands"], 2048)
        self.assertGreaterEqual(p_flag["total_params"], 32_000_000_000)
        self.assertLessEqual(p_flag["w4_gib"], 16.5)
        self.assertTrue(any("spcryst" in c for c in p_flag["resolved_cmd_preview"]))
        self.assertTrue(any("spweval" in c for c in p_flag["resolved_cmd_preview"]))
        self.assertTrue(any("spsamp" in c for c in p_flag["resolved_cmd_preview"]))
        self.assertIn("omega-router", p_flag["omega_router_config"]["serve_cmd"])

        # Live HTTP server check for /api/spiral/*
        srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=self.tmp_root / "ws_spiral", bin_dir=self.bin_dir)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/spiral/presets", timeout=5.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(doc["strand_catalog_count"], 64)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/plan",
                data=json.dumps({"preset": "flagship2048"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                pl = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pl["valid"])
            self.assertEqual(pl["n_strands"], 2048)

            # Fail-closed 400 on missing required fields for /api/spiral/cryst
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/cryst",
                data=json.dumps({}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(bad_req, timeout=5.0)
                self.fail("expected 400 for missing spiral/cryst params")
            except urllib.error.HTTPError as e:
                try:
                    self.assertEqual(e.code, 400)
                finally:
                    e.close()

            # End-to-end live spcryst -> spweval -> spsamp against native ollm
            sp_dir = self.tmp_root / "spiral_e2e"
            sp_dir.mkdir(parents=True, exist_ok=True)
            seed_ck = sp_dir / "seed.ck"
            dom_tok = sp_dir / "dom.bin"
            sp2_out = sp_dir / "s01.sp2"
            dom_tok.write_bytes((b"fn main to int ret 0 end\n" * 80))
            r_init = subprocess.run(
                [str(self.bins["ollm"]), "init", str(seed_ck), "256", "16", "16", "2", "32", "2", "2", "1", "4", "3000"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_init.returncode, 0, r_init.stderr)

            c_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/cryst",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "domain_tok": str(dom_tok),
                    "out_sp2": str(sp2_out),
                    "f_exp": 16,
                    "lambda_milli": 1000,
                    "max_toks": 512,
                    "strand_id": 1,
                    "quant_bits": 4,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(c_req, timeout=15.0) as resp:
                cr = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(cr["ok"])
            self.assertTrue(cr["pack"]["valid_magic"])
            self.assertEqual(cr["pack"]["quant_bits"], 4)

            e_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/eval",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "eval_tok": str(dom_tok),
                    "strands": [str(sp2_out)],
                    "top_k": 1,
                    "windows": 4,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(e_req, timeout=15.0) as resp:
                ev = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(ev["ok"])
            self.assertIsNotNone(ev["loss"])
            self.assertIsNotNone(ev["base_loss"])

            s_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/sample",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "strands": [str(sp2_out)],
                    "prompt": "42",
                    "max_tok": 12,
                    "top_k": 1,
                    "temp_milli": 0,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(s_req, timeout=15.0) as resp:
                sm = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(sm["ok"])
            self.assertGreater(len(sm["stdout"]), 0)

            # End-to-end live Full-APU apuweave against native ollm (with stale-pack & worker-clamp checks)
            dom2 = sp_dir / "dom2.bin"
            dom2.write_bytes((b"struct RingDesc seq ulong flags uint end\n" * 80))
            apu_out = sp_dir / "apu_out"
            apu_out.mkdir(parents=True, exist_ok=True)
            stale_sp2 = apu_out / "stale_old.sp2"
            stale_sp2.write_bytes(b"STALE")
            a_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/apuweave",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "shards": [str(dom_tok), str(dom2)],
                    "out_dir": str(apu_out),
                    "f_exp": 16,
                    "lambda_milli": 100,
                    "max_toks": 128,
                    "quant_bits": 4,
                    "workers": 99,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(a_req, timeout=20.0) as resp:
                aw = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(aw["ok"])
            self.assertEqual(aw["n_shards"], 2)
            self.assertEqual(aw["tamper_ok"], 2)
            self.assertEqual(aw["workers"], 16)
            self.assertEqual(len(aw["out_packs"]), 2)
            self.assertNotIn(str(stale_sp2), aw["out_packs"])
            self.assertGreaterEqual(aw["wall_ms"], 0)
            self.assertGreater(aw["w4_bytes"], 160)

            # Directory-path shards_dir works on macOS too (synthesizes shards.list, skips dotfiles & *.tok/ subdirs)
            sh_dir = sp_dir / "tok_dir"
            sh_dir.mkdir(parents=True, exist_ok=True)
            (sh_dir / "s00.tok").write_bytes(dom_tok.read_bytes())
            (sh_dir / "s01.tok").write_bytes(dom2.read_bytes())
            (sh_dir / "._appledouble.tok").write_bytes(b"junk")
            (sh_dir / "nested.tok").mkdir(exist_ok=True)
            apu_dir_out = sp_dir / "apu_dir_out"
            d_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/apuweave",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "shards_dir": str(sh_dir),
                    "out_dir": str(apu_dir_out),
                    "f_exp": 16,
                    "lambda_milli": 100,
                    "max_toks": 128,
                    "quant_bits": 4,
                    "workers": 1,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(d_req, timeout=20.0) as resp:
                ad = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(ad["ok"])
            self.assertEqual(ad["n_shards"], 2)
            self.assertEqual(ad["tamper_ok"], 2)
            self.assertEqual(len(ad["out_packs"]), 2)

            # Bounded manifest reads (DRA-1021 + Issue #25): 3-col (ignored 3rd col) + 2-col <sid> <path>
            normal_manifest = sp_dir / "normal.list"
            normal_manifest.write_text(
                f"# header\n1 {dom_tok} /ignored/custom_out.sp2\n2 {dom2}\n",
                encoding="utf-8",
            )
            manifest_out = sp_dir / "apu_manifest_out"
            m_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/apuweave",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "shards_list": str(normal_manifest),
                    "out_dir": str(manifest_out),
                    "f_exp": 16,
                    "lambda_milli": 100,
                    "max_toks": 128,
                    "quant_bits": 4,
                    "workers": 1,
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(m_req, timeout=20.0) as resp:
                am = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(am["ok"])
            self.assertEqual(am["n_shards"], 2)
            self.assertEqual(
                am["out_packs"],
                [str(manifest_out / f"{dom_tok.name}.sp2"), str(manifest_out / f"{dom2.name}.sp2")],
            )

            big_manifest = sp_dir / "oversized.list"
            big_manifest.write_bytes(b"a" * (studio_spiral.MAX_MANIFEST_BYTES + 16))
            big_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/apuweave",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "shards_list": str(big_manifest),
                    "out_dir": str(sp_dir / "apu_big_out"),
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(big_req, timeout=5.0)
                self.fail("expected 400 for oversized manifest")
            except urllib.error.HTTPError as e:
                try:
                    self.assertEqual(e.code, 400)
                    body_err = json.loads(e.read().decode("utf-8"))
                    self.assertIn("byte limit", body_err["error"])
                finally:
                    e.close()

            many_manifest = sp_dir / "many.list"
            many_manifest.write_text(
                "\n".join(f"/tmp/s{i:04d}.tok" for i in range(studio_spiral.MAX_MANIFEST_ENTRIES + 1)) + "\n",
                encoding="utf-8",
            )
            many_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/spiral/apuweave",
                data=json.dumps({
                    "base_ck": str(seed_ck),
                    "shards_list": str(many_manifest),
                    "out_dir": str(sp_dir / "apu_many_out"),
                    "use_gpu": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(many_req, timeout=5.0)
                self.fail("expected 400 for >2048 entries manifest")
            except urllib.error.HTTPError as e:
                try:
                    self.assertEqual(e.code, 400)
                    body_err = json.loads(e.read().decode("utf-8"))
                    self.assertIn("entries limit", body_err["error"])
                finally:
                    e.close()

            if hasattr(os, "mkfifo"):
                fifo_p = sp_dir / "nonreg.fifo"
                os.mkfifo(fifo_p)
                with self.assertRaises(ValueError) as ctx:
                    studio_spiral._read_bounded_manifest(fifo_p, sp_dir)
                self.assertIn("regular file", str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3.0)

        html = (STUDIO_DIR / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-spiral="flagship2048"', html)
        self.assertIn('id="spiral-pillars"', html)
        self.assertIn('id="spiral-meter-block"', html)
        self.assertIn('id="pm-spiral"', html)
        self.assertIn('id="btn-qt-apuweave"', html)
        self.assertIn('id="btn-sp-apuweave"', html)

    # ------------------------------------------------------------------ 4. Full DNA Merkle + Hybrid Forge

    def test_full_dna_merkle_chain_forge_and_spclip_sample(self) -> None:
        runs_dir = self.tmp_root / "runs_dna"
        mgr = runner.ChainManager(runs_dir=runs_dir, bin_dir=self.bin_dir)

        spec = {
            "name": "test-dna-hybrid",
            "mode": "hybrid",
            "arch": "gpt",
            "tokenizer": "byte",
            "V": 256, "T": 16, "D": 16, "H": 2, "H_KV": 2, "F": 32, "L": 2, "B": 2,
            "base_steps": 10, "lr_micro": 4000,
            "base_dataset": {"kind": "preset", "value": "omega-docs"},
            "strands": [
                {
                    "id": "strand-code",
                    "name": "Code",
                    "color": "#22d3ee",
                    "add_layers": 1,
                    "growth": "growpro",
                    "use_fcachem": True,
                    "steps": 6,
                    "lr_micro": 2000,
                    "weight": 600,
                    "dataset": {"kind": "preset", "value": "omega-native"},
                },
                {
                    "id": "strand-docs",
                    "name": "Docs",
                    "color": "#a78bfa",
                    "add_layers": 1,
                    "growth": "growpro",
                    "use_fcachem": False,
                    "steps": 6,
                    "lr_micro": 2000,
                    "weight": 400,
                    "dataset": {"kind": "preset", "value": "omega-docs"},
                },
            ],
            "spclip_mode": 1,
            "export_hf": True,
            "hf_dtype": "bf16",
            "export_gguf": True,
        }

        run = mgr.start_chain(spec, wait=True)
        self.assertEqual(run.status, "done", f"DNA chain failed: {run.error}")
        self.assertEqual(len(run.strands), 2)
        for s in run.strands:
            self.assertTrue(Path(s["pack_path"]).is_file())
            self.assertEqual(len(s["pack_sha256"]), 64)
            self.assertEqual(len(s["base_hash"]), 16)
            self.assertEqual(len(s["pack_hash"]), 16)

        # Verify unified BOM + exports exist
        bom_path = run.run_dir / "openwaldo-helix-bom.json"
        self.assertTrue(bom_path.is_file())
        bom = json.loads(bom_path.read_text(encoding="utf-8"))
        self.assertEqual(len(bom["specialist_packs"]), 2)
        self.assertTrue((run.run_dir / "model_v4.ck").is_file())
        self.assertTrue((run.run_dir / "export-hf" / "model.safetensors").is_file())
        self.assertTrue((run.run_dir / "export-hf" / "config.json").is_file())
        gguf = run.run_dir / "model.gguf"
        self.assertTrue(gguf.is_file())
        self.assertEqual(gguf.read_bytes()[:4], b"GGUF")

        # Sample via spclip (both entropy-gated and prior-weighted)
        samp1 = mgr.sample_chain(
            run.run_id,
            prompt="Omega ",
            n_tokens=24,
            temp_milli=800,
            seed=42,
            spclip_mode=1,
            strand_weights={"strand-code": 700, "strand-docs": 300},
        )
        self.assertTrue(samp1["ok"])
        self.assertEqual(samp1["mode_used"], "spclip")
        self.assertGreater(len(samp1["text"]), 0)
        self.assertEqual(samp1["telemetry"]["strand_weights"]["strand-code"], 700)

        samp0 = mgr.sample_chain(run.run_id, prompt="Omega ", n_tokens=16, temp_milli=800, seed=42, spclip_mode=0)
        self.assertTrue(samp0["ok"])
        self.assertEqual(samp0["mode_used"], "spclip")

    # ------------------------------------------------------------------ 5. Full Universal Qwen3 Forge

    def test_full_universal_qwen3_chain_forge_and_sample(self) -> None:
        runs_dir = self.tmp_root / "runs_univ"
        mgr = runner.ChainManager(runs_dir=runs_dir, bin_dir=self.bin_dir)

        spec = {
            "name": "test-qwen3-univ",
            "mode": "universal",
            "arch": "qwen3",
            "tokenizer": "byte",
            "V": 256, "T": 16, "D": 32, "H": 4, "H_KV": 2, "F": 64, "L": 2, "B": 2,
            "base_steps": 10, "lr_micro": 3000,
            "base_dataset": {"kind": "preset", "value": "omega-docs"},
            "strands": [],
            "export_hf": True,
            "hf_dtype": "f32",
            "export_gguf": True,
        }
        run = mgr.start_chain(spec, wait=True)
        self.assertEqual(run.status, "done", f"Universal Qwen3 failed: {run.error}")
        self.assertTrue((run.run_dir / "openwaldo-helix-bom.json").is_file())
        self.assertTrue((run.run_dir / "universal" / "model.ck").is_file())
        self.assertTrue((run.run_dir / "universal" / "export-hf" / "model.safetensors").is_file())
        self.assertTrue((run.run_dir / "universal" / "model.gguf").is_file())
        self.assertGreaterEqual(len(run.metrics), 2)

        samp = mgr.sample_chain(run.run_id, prompt="Omega ", n_tokens=12, temp_milli=0, seed=7)
        self.assertTrue(samp["ok"])
        self.assertEqual(samp["mode_used"], "ollm-univ")
        self.assertEqual(len(samp["telemetry"]["tokens"]), 12)

    # ------------------------------------------------------------------ 6. Live HTTP + SSE + /sample Server

    def test_http_server_api_sse_and_sample(self) -> None:
        runs_dir = self.tmp_root / "runs_http"
        srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=runs_dir, bin_dir=self.bin_dir)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        th.start()

        def _req(method: str, path: str, body: dict | None = None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            r = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), json.loads(resp.read().decode("utf-8"))

        try:
            # Static index.html
            with urllib.request.urlopen(f"{base}/", timeout=10) as r_idx:
                self.assertEqual(r_idx.status, 200)
                html = r_idx.read().decode("utf-8")
                self.assertIn("<html", html.lower())

            # /api/system
            st, _, sys_doc = _req("GET", "/api/system")
            self.assertEqual(st, 200)
            self.assertTrue(sys_doc["ok"])
            self.assertTrue(sys_doc["binaries"]["ollm"])

            # /api/catalog
            st, _, cat_doc = _req("GET", "/api/catalog?q=shakespeare&cat=core")
            self.assertEqual(st, 200)
            self.assertEqual(cat_doc["total"], 73)
            self.assertGreaterEqual(cat_doc["count"], 1)

            # /api/dataset/inspect
            st, _, insp = _req("POST", "/api/dataset/inspect", {"preset": "omega-starter"})
            self.assertEqual(st, 200)
            self.assertTrue(insp["ok"])
            self.assertGreater(insp["total_files"], 5)

            # /api/chains/estimate
            spec = {
                "name": "http-smoke",
                "mode": "dna",
                "arch": "gpt",
                "tokenizer": "byte",
                "V": 256, "T": 16, "D": 16, "H": 2, "F": 32, "L": 2, "B": 2,
                "base_steps": 6, "lr_micro": 3000,
                "base_dataset": {"kind": "preset", "value": "omega-docs"},
                "strands": [
                    {"id": "s1", "name": "Native", "add_layers": 1, "steps": 4, "dataset": {"kind": "preset", "value": "omega-native"}}
                ],
                "export_hf": False, "export_gguf": False,
            }
            st, _, est = _req("POST", "/api/chains/estimate", spec)
            self.assertEqual(st, 200)
            self.assertTrue(est["valid"])

            # /api/chains/start
            st, _, started = _req("POST", "/api/chains/start", spec)
            self.assertEqual(st, 200)
            self.assertTrue(started["ok"])
            run_id = started["run_id"]

            # /api/chains/<run_id>/events (SSE)
            sse_events = []
            with urllib.request.urlopen(f"{base}/api/chains/{run_id}/events", timeout=60) as sse_resp:
                self.assertIn("text/event-stream", sse_resp.headers.get("Content-Type", ""))
                for raw_line in sse_resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("data: "):
                        ev = json.loads(line[6:])
                        sse_events.append(ev)
                        if ev.get("kind") in ("done", "error"):
                            break

            kinds = {e["kind"] for e in sse_events}
            self.assertIn("stage", kinds)
            self.assertIn("metric", kinds)
            self.assertIn("artifact", kinds)
            self.assertIn("done", kinds)

            # /api/chains & /api/chains/<run_id>
            st, _, runs_list = _req("GET", "/api/chains")
            self.assertEqual(st, 200)
            self.assertTrue(any(r["run_id"] == run_id for r in runs_list["runs"]))

            st, _, detail = _req("GET", f"/api/chains/{run_id}")
            self.assertEqual(st, 200)
            self.assertEqual(detail["run"]["status"], "done")

            # /api/chains/<run_id>/sample
            st, _, samp = _req("POST", f"/api/chains/{run_id}/sample", {
                "prompt": "Omega ", "n_tokens": 16, "temp_milli": 800, "seed": 42,
            })
            self.assertEqual(st, 200)
            self.assertTrue(samp["ok"])
            self.assertEqual(samp["mode_used"], "spsamp")
            self.assertGreater(len(samp["text"]), 0)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3.0)

    # ------------------------------------------------------------------ 7. CLI Checks

    def test_cli_doctor_and_catalog_json(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(TOOLS_DIR)
        env["OMEGA_HELIX_BIN_DIR"] = str(self.bin_dir)

        p1 = subprocess.run(
            [sys.executable, "-m", "studio.cli", "doctor", "--json"],
            capture_output=True, text=True, env=env, check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        doc = json.loads(p1.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["catalog_count"], 73)

        p2 = subprocess.run(
            [sys.executable, "-m", "studio.cli", "catalog", "--search", "mathlib", "--json"],
            capture_output=True, text=True, env=env, check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        cat = json.loads(p2.stdout)
        self.assertTrue(cat["ok"])
        self.assertGreaterEqual(cat["count"], 1)
        self.assertEqual(cat["corpora"][0]["name"], "mathlib")

    # ------------------------------------------------------------------ 8. Orca-Style SSH Remote & Pairing

    def test_orca_ssh_remote_pairing_and_ui_routes(self) -> None:
        import ssh_remote

        self.assertEqual(ssh_remote.classify_client_ip("127.0.0.1"), "loopback")
        self.assertEqual(ssh_remote.classify_client_ip("100.64.1.20"), "tailscale")
        self.assertEqual(ssh_remote.classify_client_ip("192.168.1.10"), "lan")
        self.assertEqual(ssh_remote.classify_client_ip("8.8.8.8"), "public")

        pol = ssh_remote.StudioAccessPolicy(require_pairing=True, pairing_code="secret-pair-tok")
        self.assertEqual(pol.ip_allowed("100.64.1.20"), (True, "tailscale"))
        self.assertEqual(pol.ip_allowed("8.8.8.8"), (False, "public-denied"))
        self.assertTrue(pol.verify_token("secret-pair-tok"))
        self.assertFalse(pol.verify_token("wrong"))

        cfg_dir = self.tmp_root / "cfg"
        state_dir = self.tmp_root / "state"
        old_cfg = os.environ.get("OMEGA_HELIX_CONFIG_DIR")
        old_st = os.environ.get("OMEGA_HELIX_STATE_DIR")
        os.environ["OMEGA_HELIX_CONFIG_DIR"] = str(cfg_dir)
        os.environ["OMEGA_HELIX_STATE_DIR"] = str(state_dir)
        try:
            ssh_cfg = self.tmp_root / "ssh_config"
            ssh_cfg.write_text("Host *\n  ServerAliveInterval 15\n\nHost spark\n  HostName 10.0.0.42\n  User drake\n  Port 2222\n", encoding="utf-8")
            parsed = ssh_remote.parse_ssh_config(ssh_cfg)
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["name"], "spark")
            self.assertEqual(parsed[0]["port"], 2222)

            ssh_remote.add_saved_host("gpu-box", "drake@192.168.1.99", port=22)
            self.assertTrue(any(h["name"] == "gpu-box" for h in ssh_remote.load_saved_hosts()))
            self.assertTrue(ssh_remote.remove_saved_host("gpu-box"))

            lock = ssh_remote.InstanceLock(19999, lock_dir=state_dir)
            lock.acquire()
            lock.release()
            self.assertEqual(ssh_remote.reclaim_stale_lock(19999, lock_dir=state_dir)["status"], "none")

            srv = studio_server.create_server(
                host="127.0.0.1",
                port=0,
                workspace_dir=self.tmp_root / "ws_ssh",
                bin_dir=self.bin_dir,
                access_policy=pol,
            )
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            th.start()
            try:
                # Unpaired request rejected (401)
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/remotes", timeout=3.0)
                    self.fail("expected 401 without pairing token")
                except urllib.error.HTTPError as e:
                    try:
                        self.assertEqual(e.code, 401)
                    finally:
                        e.close()

                # Paired Bearer request succeeds
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/remotes", headers={"Authorization": "Bearer secret-pair-tok"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    rem = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rem["ok"])
                self.assertIn("server_pairing", rem)

                # Hostile SSH target rejected fail-closed
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/remotes/probe",
                    data=json.dumps({"host": "-oProxyCommand=evil"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret-pair-tok"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(bad_req, timeout=3.0)
                    self.fail("expected 400 for invalid ssh target")
                except urllib.error.HTTPError as e:
                    try:
                        self.assertEqual(e.code, 400)
                    finally:
                        e.close()

                # Pair save + remove + clean UI HTML with starry dark/light + dialog
                pair_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/remotes/pair",
                    data=json.dumps({"pairing": f"http://127.0.0.1:{port}/?pair=secret-pair-tok", "id": "spark-tun"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret-pair-tok"},
                    method="POST",
                )
                with urllib.request.urlopen(pair_req, timeout=3.0) as resp:
                    pr = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(pr["ok"])
                self.assertEqual(pr["remote"]["id"], "spark-tun")

                ui_req = urllib.request.Request(f"http://127.0.0.1:{port}/?pair=secret-pair-tok")
                with urllib.request.urlopen(ui_req, timeout=3.0) as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn('meta name="color-scheme" content="light dark"', html)
                self.assertIn('id="remote-ssh-dialog"', html)
                self.assertIn('class="uni-sky-bg"', html)
                self.assertIn('id="btn-verify-locks"', html)
                self.assertIn('id="pm-arb"', html)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)
        finally:
            if old_cfg is None:
                os.environ.pop("OMEGA_HELIX_CONFIG_DIR", None)
            else:
                os.environ["OMEGA_HELIX_CONFIG_DIR"] = old_cfg
            if old_st is None:
                os.environ.pop("OMEGA_HELIX_STATE_DIR", None)
            else:
                os.environ["OMEGA_HELIX_STATE_DIR"] = old_st

    def test_eight_pillar_runtime_api_and_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-8p-studio-") as td:
            srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=Path(td) / "runs-8p", bin_dir=self.bin_dir)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1. GET /api/runtime/locks
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runtime/locks", timeout=20.0) as resp:
                    lk = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(lk["ok"])
                self.assertTrue(lk["omg_pass"])
                self.assertTrue(lk["arboris_pass"])
                self.assertTrue(lk["rev_pass"])

                # 2. POST /api/runtime/omg (pack + samp with omc compile check)
                req_pk = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/runtime/omg",
                    data=json.dumps({"action": "pack"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_pk, timeout=20.0) as resp:
                    pk = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(pk["ok"])
                self.assertGreater(pk["ntok"], 0)

                req_s = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/runtime/omg",
                    data=json.dumps({"action": "samp", "seed": 42, "budget": 48, "temp_milli": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_s, timeout=20.0) as resp:
                    sm = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(sm["ok"])
                self.assertTrue(sm["omc_compiled"], f"omg samp failed omc rc={sm.get('omc_rc')}")

                # 3. POST /api/runtime/arbsamp (3-layer guided decode)
                req_a = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/runtime/arbsamp",
                    data=json.dumps({"seed": 42, "budget": 48, "temp_milli": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_a, timeout=20.0) as resp:
                    ag = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(ag["ok"])
                self.assertTrue(ag["omc_compiled"], f"arbsamp failed omc rc={ag.get('omc_rc')}")
                self.assertGreaterEqual(ag["bypass_hits"] + ag["ltp0_calls"], 1)

                # 4. CLI `omega-helix pillars --json`
                r_cli = subprocess.run(
                    [sys.executable, str(STUDIO_DIR / "cli.py"), "--bin-dir", str(self.bin_dir), "pillars", "--steps", "4", "--json"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
                cli_doc = json.loads(r_cli.stdout)
                self.assertTrue(cli_doc["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)

    def test_bpe_hybrid_dna_strands_eval_and_exports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-bpe-dna-") as td:
            mgr = runner.ChainManager(runs_dir=td, bin_dir=self.bin_dir)
            spec = {
                "name": "bpe-hybrid-test",
                "mode": "hybrid",
                "arch": "gpt",
                "tokenizer": "bpe",
                "V": 300,
                "T": 32,
                "D": 32,
                "H": 4,
                "F": 64,
                "L": 2,
                "B": 2,
                "base_steps": 8,
                "lr_micro": 3000,
                "base_dataset": {"kind": "preset", "value": "omega-starter"},
                "strands": [
                    {"id": "s-code", "name": "Code", "add_layers": 1, "steps": 6, "dataset": {"kind": "preset", "value": "omega-native"}},
                    {"id": "s-docs", "name": "Docs", "add_layers": 1, "steps": 6, "dataset": {"kind": "preset", "value": "omega-docs"}},
                ],
                "export_hf": True,
                "hf_dtype": "bf16",
                "export_gguf": True,
            }
            run = mgr.start_chain(spec, wait=True)
            self.assertEqual(run.status, "done", run.error)
            self.assertEqual(len(run.strands), 2)
            for s in run.strands:
                self.assertIsNotNone(s.get("eval_loss"))
                self.assertTrue(Path(s["pack_path"]).is_file())
            self.assertTrue((run.run_dir / "export-hf" / "model.safetensors").is_file())
            self.assertTrue((run.run_dir / "model.gguf").is_file())
            samp = mgr.sample_chain(run.run_id, prompt="Omega ", n_tokens=8, temp_milli=0, seed=42)
            self.assertEqual(samp["mode_used"], "spclip")
            self.assertTrue(samp["ok"])

    def test_spforge_strand_and_omg_tokenizer(self) -> None:
        est_omg = runner.estimate_chain({"name": "omg-ok", "mode": "dna", "tokenizer": "omg", "strands": []})
        self.assertTrue(est_omg["valid"], est_omg.get("error"))
        self.assertEqual(est_omg["spec"]["V"], 256)
        with tempfile.TemporaryDirectory(prefix="helix-spforge-chain-") as td:
            mgr = runner.ChainManager(runs_dir=td, bin_dir=self.bin_dir)
            spec = {
                "name": "spforge-dna",
                "mode": "dna",
                "tokenizer": "bpe",
                "V": 300,
                "T": 32,
                "D": 32,
                "H": 4,
                "F": 64,
                "L": 2,
                "B": 2,
                "base_steps": 8,
                "use_spforge": True,
                "base_dataset": {"kind": "preset", "value": "omega-starter"},
                "strands": [
                    {"id": "sf-code", "name": "Code", "add_layers": 1, "steps": 1, "dataset": {"kind": "preset", "value": "omega-native"}},
                ],
            }
            run = mgr.start_chain(spec, wait=True)
            self.assertEqual(run.status, "done", run.error)
            self.assertEqual(len(run.strands), 1)
            self.assertTrue(Path(run.strands[0]["pack_path"]).is_file())

    def test_ai_driver_cli_and_ui_sanity(self) -> None:
        cli_py = str(STUDIO_DIR / "cli.py")
        r_ag = subprocess.run(
            [sys.executable, cli_py, "--bin-dir", str(self.bin_dir), "agent", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ag.returncode, 0, r_ag.stderr)
        ag_doc = json.loads(r_ag.stdout)
        self.assertTrue(ag_doc["ok"])
        self.assertIn("2_non_interactive_setup_and_forge", ag_doc["recipes"])

        r_cat = subprocess.run(
            [sys.executable, cli_py, "--bin-dir", str(self.bin_dir), "catalog", "--query", "python", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_cat.returncode, 0, r_cat.stderr)
        self.assertGreaterEqual(json.loads(r_cat.stdout)["count"], 1)

        with tempfile.TemporaryDirectory(prefix="helix-ai-cli-") as td:
            spec_p = Path(td) / "spec.json"
            ws_dir = Path(td) / "runs"
            r_set = subprocess.run(
                [
                    sys.executable, cli_py, "--workspace-dir", str(ws_dir), "--bin-dir", str(self.bin_dir),
                    "setup", "--non-interactive", "--out", str(spec_p),
                    "--name", "ai-strands", "--mode", "dna", "--tokenizer", "bpe", "--V", "300",
                    "--T", "32", "--D", "32", "--H", "4", "--L", "2", "--steps", "6",
                    "--strand", "Code:omega-native:1:6", "--strand", "Docs:omega-docs:1:6",
                    "--spforge", "--forge", "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_set.returncode, 0, r_set.stderr or r_set.stdout)
            forge_doc = json.loads(r_set.stdout)
            self.assertEqual(forge_doc["status"], "done")
            run_id = forge_doc["run_id"]
            run_dir = Path(forge_doc["run_dir"])

            r_runs = subprocess.run(
                [sys.executable, cli_py, "--workspace-dir", str(ws_dir), "--bin-dir", str(self.bin_dir), "runs", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_runs.returncode, 0)
            self.assertEqual(json.loads(r_runs.stdout)["count"], 1)

            r_insp = subprocess.run(
                [sys.executable, cli_py, "--workspace-dir", str(ws_dir), "--bin-dir", str(self.bin_dir), "inspect", run_id, "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_insp.returncode, 0)
            self.assertEqual(json.loads(r_insp.stdout)["run"]["run_id"], run_id)

            r_spf = subprocess.run(
                [
                    sys.executable, cli_py, "--bin-dir", str(self.bin_dir),
                    "spforge", str(run_dir / "base.ck"),
                    str(run_dir / "data" / "base" / "train.tok"),
                    str(Path(td) / "spf_out"), "--windows", "4", "--merges",
                    str(run_dir / "data" / "base" / "merges300.bin"), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_spf.returncode, 0, r_spf.stderr)
            self.assertTrue(json.loads(r_spf.stdout)["ok"])

            strands = forge_doc["strands"]
            self.assertEqual(len(strands), 2)

            # Verify trailing --json works on spclip (REMAINDER) and multi-strand parallel verify passes
            spclip_out = Path(td) / "test.spclip"
            r_spc = subprocess.run(
                [
                    sys.executable, cli_py, "--bin-dir", str(self.bin_dir),
                    "spclip", "create", str(spclip_out), str(run_dir / "base.ck"),
                    "--strand", str(strands[0]["pack_path"]),
                    "--strand", str(strands[1]["pack_path"]),
                    "--weights", "650,350", "--mode", "1", "--tau", "1000", "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_spc.returncode, 0, r_spc.stderr or r_spc.stdout)
            self.assertTrue(json.loads(r_spc.stdout)["ok"])
            self.assertTrue(spclip_out.is_file())

            r_ver = subprocess.run(
                [
                    sys.executable, cli_py, "--bin-dir", str(self.bin_dir),
                    "verify", "--base-ck", str(run_dir / "base.ck"),
                    "--pack", str(strands[0]["pack_path"]),
                    "--pack", str(strands[1]["pack_path"]),
                    "--bom", str(run_dir / "openwaldo-helix-bom.json"),
                    "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_ver.returncode, 0, r_ver.stdout or r_ver.stderr)
            ver_doc = json.loads(r_ver.stdout)
            self.assertTrue(ver_doc["ok"], ver_doc)
            merkle_chk = next(c for c in ver_doc["checks"] if c["name"] == "merkle_sp_chain")
            self.assertTrue(merkle_chk["detail"].startswith("parallel fork:"), merkle_chk)

            merges_p = run_dir / "data" / "base" / "merges300.bin"
            train_tok = run_dir / "data" / "base" / "train.tok"
            r_slp = subprocess.run(
                [
                    sys.executable, cli_py, "--bin-dir", str(self.bin_dir),
                    "sleep", str(run_dir / "base.ck"), "--held", str(train_tok),
                    "--interaction", "fn pure_add x ulong y ulong to ulong\n  ret add x y\nend\n" * 16,
                    "--out-dir", str(Path(td) / "sleep_bpe"), "--steps", "4",
                    "--max-regression", "2.0", "--merges", str(merges_p), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_slp.returncode, 0, r_slp.stderr or r_slp.stdout)
            self.assertTrue(json.loads(r_slp.stdout)["accepted"])

            r_grn = subprocess.run(
                [
                    sys.executable, cli_py, "--bin-dir", str(self.bin_dir),
                    "green", str(run_dir / "base.ck"), "--prompt", "fn ",
                    "--verifier", "nonempty", "--max-attempts", "2", "--temp-milli", "800",
                    "--out-dir", str(Path(td) / "green_bpe"), "--merges", str(merges_p), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_grn.returncode, 0, r_grn.stderr or r_grn.stdout)
            self.assertTrue(json.loads(r_grn.stdout)["passed"])

            r_err = subprocess.run(
                [sys.executable, cli_py, "--workspace-dir", str(ws_dir), "--bin-dir", str(self.bin_dir), "sample", "no-such-run", "--prompt", "hi", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_err.returncode, 1)
            err_doc = json.loads(r_err.stdout)
            self.assertFalse(err_doc["ok"])
            self.assertIn("no-such-run", err_doc["error"])

        app_js = (STUDIO_DIR / "ui" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn('el("button", {', app_js)
        self.assertNotIn('el("option", {', app_js)
        self.assertNotIn('body: { ', app_js)
        idx_html = (STUDIO_DIR / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="f-rev"', idx_html)

    def test_science_mode_api_capsule_tamper_and_profiler(self) -> None:
        import science as studio_science

        # 1. Exact 4D CCGV nuisance profiler + null control
        p_h4l = studio_science.profile_likelihood_4d(obs=36.0, bg=16.0)
        self.assertTrue(p_h4l["ok"])
        self.assertGreater(p_h4l["z_stat"], 4.2)
        self.assertLess(p_h4l["z_prof"], p_h4l["z_stat"])
        self.assertGreater(p_h4l["z_prof"], 3.9)
        p_null = studio_science.profile_likelihood_4d(obs=160.0, bg=160.0)
        self.assertEqual(p_null["q0_stat"], 0.0)
        self.assertEqual(p_null["q0_prof"], 0.0)

        # 2. Bit-exact 672-byte OMSC01 capsule verification + all 4 fault controls
        clean = studio_science.verify_capsule_request("cern_open_discovery", "clean")
        self.assertTrue(clean["ok"], clean)
        self.assertEqual(clean["rc"], 0)
        self.assertEqual(clean["x0"], "0x5f58f88441cd7d85")
        self.assertEqual(clean["root"], "0x68444ca0b6d725bb")
        self.assertEqual(len(clean["stages"]), 10)

        tamper = studio_science.verify_capsule_request("cern_open_discovery", "tamper_bit")
        self.assertFalse(tamper["ok"])
        self.assertEqual(tamper["rc"], 61)

        no_nc = studio_science.verify_capsule_request("cern_open_discovery", "drop_neg_ctrl")
        self.assertFalse(no_nc["ok"])
        self.assertEqual(no_nc["rc"], 63)

        sorry = studio_science.verify_capsule_request("cern_open_discovery", "inject_sorry")
        self.assertFalse(sorry["ok"])
        self.assertEqual(sorry["rc"], 64)

        unsealed = studio_science.verify_capsule_request("cern_open_discovery", "unsealed")
        self.assertFalse(unsealed["ok"])
        self.assertEqual(unsealed["rc"], 66)

        # 3. Live HTTP server endpoints + UI markup check
        with tempfile.TemporaryDirectory(prefix="helix-sci-studio-") as td:
            srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=Path(td) / "runs-sci", bin_dir=self.bin_dir)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/science/overview", timeout=5.0) as resp:
                    ov = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(ov["ok"])
                self.assertEqual(len(ov["presets"]), 5)
                self.assertGreaterEqual(ov["headline"]["total_real_events"], 1_609_254)
                self.assertTrue(ov["active_capsule"]["ok"])

                req_p = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/science/profile",
                    data=json.dumps({"obs": 36, "bg": 16, "sigma_escale": 0.05}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_p, timeout=5.0) as resp:
                    pr = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(pr["ok"])
                self.assertLess(pr["z_prof"], pr["z_stat"])

                req_c = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/science/verify-capsule",
                    data=json.dumps({"capsule_id": "cern_open_discovery", "fault": "tamper_bit"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_c, timeout=5.0) as resp:
                    cr = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(cr["ok"])
                self.assertEqual(cr["rc"], 61)

                # Reject path-traversal capsule_id fail-closed (400)
                bad_c = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/science/verify-capsule",
                    data=json.dumps({"capsule_id": "../../etc/passwd", "fault": "clean"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(bad_c, timeout=5.0)
                    self.fail("expected 400 for invalid capsule_id")
                except urllib.error.HTTPError as e:
                    try:
                        self.assertEqual(e.code, 400)
                    finally:
                        e.close()

                # Local pure-OM witness verification run
                req_r = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/science/run",
                    data=json.dumps({"action": "verify_local"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_r, timeout=25.0) as resp:
                    rr = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rr["ok"], rr)
                self.assertIn("OMSC01_CERN_OPEN_DISCOVERY_PASS", rr["stdout"])

                # UI includes Science Mode tab, extended tutorial dialog, plain-English default, and jargon switches
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn('id="tab-science"', html)
                self.assertIn('id="panel-science"', html)
                self.assertIn('id="science-help-dialog"', html)
                self.assertIn('id="btn-science-mode"', html)
                self.assertIn('id="btn-studio-tutorial"', html)
                self.assertIn('id="jargon-toggle" switch', html)
                self.assertIn('id="jargon-toggle-tut" switch', html)
                self.assertIn('id="tut-steps-nav"', html)
                self.assertIn('id="tut-glossary-grid"', html)
                self.assertIn('class="lang-plain"', html)
                self.assertIn('class="lang-tech"', html)
                theme_js = (STUDIO_DIR / "ui" / "theme-init.js").read_text(encoding="utf-8")
                self.assertIn('lang === "technical" ? "technical" : "plain"', theme_js)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)

    def test_conversational_agent_raw_omtn01_droids_and_trainable_cern_strands(self) -> None:
        import agent_droids as studio_agent
        import science as studio_science

        # 1. All 4 CERN Science presets prepare real ollm-waldo-verified OpenWALDO exports
        for pid in studio_science.SCIENCE_PRESET_IDS:
            insp = studio_catalog.inspect_dataset(preset=pid)
            self.assertTrue(insp["ok"], f"inspect failed for {pid}: {insp}")
            self.assertGreater(insp["total_docs"], 0)
            prep = studio_catalog.prepare_local_dataset(
                pid,
                self.tmp_root / f"prep_{pid}",
                name=pid,
                ollm_waldo=self.bins["ollm_waldo"],
            )
            self.assertTrue(prep["ok"], f"prepare failed for {pid}: {prep}")
            self.assertTrue(prep["waldo_summary"].startswith("W "), prep["waldo_summary"])

        # 2. Raw 128-byte OMTN01 tensor tamper control (fail-closed rc=61)
        raw_t = studio_agent.encode_omtn01_intent(
            flags=1,
            domain_mask=studio_agent.DOM_SCIENCE,
            vec16=[0.2, 0.2, 1.0, 0.2, 1.0, 0.9, 0.8, 0.7, 0.0, 0.1, 0.1, 0.0, 0.3, 0.2, 0.1, 1.0],
            ctrl8=[0, 2, 4, 4, 0, 0, 0, 0],
        )
        self.assertEqual(len(raw_t), 128)
        dec = studio_agent.decode_omtn01_intent(raw_t)
        self.assertEqual(dec["magic"], "OMTN01")
        tampered = bytearray(raw_t)
        tampered[40] ^= 1
        with self.assertRaises(ValueError) as cm:
            studio_agent.decode_omtn01_intent(bytes(tampered))
        self.assertIn("rc=61", str(cm.exception))

        # 3. End-to-end HTTP: Agent chat -> raw OMTN01 -> Droids train real CERN strands -> reset memory
        old_state = os.environ.get("OMEGA_STUDIO_STATE_DIR")
        os.environ["OMEGA_STUDIO_STATE_DIR"] = str(self.tmp_root / "agent_state")
        try:
            with tempfile.TemporaryDirectory(prefix="helix-agent-cern-") as td:
                srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=Path(td) / "runs", bin_dir=self.bin_dir)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/agent/state", timeout=5.0) as resp:
                        st = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(st["ok"])
                    self.assertEqual(len(st["science_summary"]["presets"]), 4)

                    chat_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/agent/chat",
                        data=json.dumps({"message": "Train a fast nano 2 strand CERN physics model", "auto_pilot": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(chat_req, timeout=8.0) as resp:
                        chat = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(chat["ok"])
                    self.assertEqual(chat["mode"], "plan")
                    plan = chat["plan"]
                    self.assertEqual(plan["omtn01_in"]["bytes"], 128)
                    self.assertEqual(plan["omtn01_ack"]["bytes"], 64)
                    self.assertTrue(plan["includes_cern_science"])
                    self.assertEqual(len(plan["spec"]["strands"]), 2)
                    self.assertIn("cern-science", chat["profile"]["preferred_domains"])

                    spec = dict(plan["spec"])
                    spec["base_steps"] = 4
                    for s in spec["strands"]:
                        s["steps"] = 3
                    exec_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/agent/execute",
                        data=json.dumps({"omtn01_hex": plan["omtn01_in"]["raw_hex"], "spec": spec}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(exec_req, timeout=8.0) as resp:
                        ex = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ex["ok"])
                    rid = ex["run_id"]
                    deadline = time.monotonic() + 25.0
                    status = "running"
                    rdoc: dict = {}
                    while time.monotonic() < deadline:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/chains/{rid}", timeout=5.0) as resp:
                            rdoc = json.loads(resp.read().decode("utf-8"))["run"]
                        status = rdoc["status"]
                        if status in ("done", "error", "stopped"):
                            break
                        time.sleep(0.15)
                    self.assertEqual(status, "done", rdoc.get("error"))
                    self.assertEqual(len(rdoc["strands"]), 2)

                    rst_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/agent/profile",
                        data=json.dumps({"action": "reset"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(rst_req, timeout=5.0) as resp:
                        rst = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(rst["ok"])
                    self.assertEqual(rst["profile"]["preferred_domains"], [])

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as resp:
                        html = resp.read().decode("utf-8")
                    self.assertIn('id="conv-studio"', html)
                    self.assertIn('id="btn-tinkerer-mode"', html)
                    self.assertIn('id="tinkerer-workbench"', html)
                    self.assertIn('id="omtn-bars"', html)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=3.0)
        finally:
            if old_state is None:
                os.environ.pop("OMEGA_STUDIO_STATE_DIR", None)
            else:
                os.environ["OMEGA_STUDIO_STATE_DIR"] = old_state

    def test_agent_plain_english_start_now_cached_probe_and_server_time_import(self) -> None:
        from unittest import mock
        import agent_droids as studio_agent

        # 1. server.py imports time (regression guard for /api/runtime/import-hf-bf16 default out_path)
        self.assertTrue(hasattr(studio_server, "time"))
        self.assertGreater(studio_server.time.time(), 0)

        # 2. probe_local_agents uses 15s TTL cache and supports force_refresh
        calls: list[str] = []

        def fake_probe(candidate: tuple[str, str, str], timeout: float):
            calls.append(candidate[0])
            if candidate[0] == "ollama":
                return {
                    "name": "ollama",
                    "base_url": candidate[2],
                    "models": ["llama3"],
                    "default_model": "llama3",
                    "reachable": True,
                }
            return None

        with mock.patch.object(studio_agent, "_probe_single_agent", side_effect=fake_probe):
            res1 = studio_agent.probe_local_agents(force_refresh=True)
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(res1), 1)
            self.assertEqual(res1[0]["name"], "ollama")

            # Cached call within TTL must not re-probe
            res2 = studio_agent.probe_local_agents()
            self.assertEqual(len(calls), 4)
            self.assertEqual(res2[0]["name"], "ollama")

            # force_refresh bypasses TTL cache
            res3 = studio_agent.probe_local_agents(force_refresh=True)
            self.assertEqual(len(calls), 8)
            self.assertEqual(res3[0]["name"], "ollama")

        # 3. Domain-matched suggested_prompt across science / code / docs / qwen3 / default
        self.assertIn("Higgs", studio_agent.suggest_prompt_for_domain(studio_agent.DOM_SCIENCE))
        self.assertIn("fn main", studio_agent.suggest_prompt_for_domain(studio_agent.DOM_CODE))
        self.assertIn("Architecture", studio_agent.suggest_prompt_for_domain(studio_agent.DOM_DOCS))
        self.assertIn("model", studio_agent.suggest_prompt_for_domain(studio_agent.DOM_QWEN3))

        # 4. HTTP /api/agent/state starters + /api/agent/chat start_now=True & plain-English replies
        old_state = os.environ.get("OMEGA_STUDIO_STATE_DIR")
        os.environ["OMEGA_STUDIO_STATE_DIR"] = str(self.tmp_root / "agent_plain_state")
        try:
            with tempfile.TemporaryDirectory(prefix="helix-agent-plain-") as td:
                srv = studio_server.create_server(host="127.0.0.1", port=0, workspace_dir=Path(td) / "runs", bin_dir=self.bin_dir)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
                th.start()
                try:
                    with mock.patch.object(studio_agent, "probe_local_agents", return_value=[]):
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/agent/state", timeout=5.0) as resp:
                            st = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(st["ok"])
                        self.assertEqual(len(st["starters"]), 4)
                        for card in st["starters"]:
                            self.assertTrue(card.get("eta"), card)
                            self.assertTrue(card.get("suggested_prompt"), card)
                            for bad_tok in ("OMTN01", "spclip", "spforge", "Merkle"):
                                self.assertNotIn(bad_tok, card["title"])
                                self.assertNotIn(bad_tok, card["subtitle"])

                        # start_now=True sets auto_launch=True without mutating persisted auto_pilot
                        req_code = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/agent/chat",
                            data=json.dumps({
                                "message": "Train a fast code assistant",
                                "auto_pilot": False,
                                "start_now": True,
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_code, timeout=5.0) as resp:
                            ch_code = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(ch_code["ok"])
                        self.assertEqual(ch_code["mode"], "plan")
                        self.assertTrue(ch_code["auto_launch"])
                        self.assertFalse(ch_code["profile"]["auto_pilot"])
                        self.assertIn("fn main", ch_code["suggested_prompt"])
                        self.assertEqual(ch_code["suggested_prompt"], ch_code["plan"]["suggested_prompt"])
                        for bad_tok in ("OMTN01", "spclip", "spforge", "Merkle"):
                            self.assertNotIn(bad_tok, ch_code["reply"])

                        # Local folder starter with start_now=True stays in interview mode cleanly
                        req_dir = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/agent/chat",
                            data=json.dumps({
                                "message": "I want to train a specialist strand on my own local folder.",
                                "start_now": True,
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_dir, timeout=5.0) as resp:
                            ch_dir = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(ch_dir["ok"])
                        self.assertEqual(ch_dir["mode"], "interview")
                        self.assertFalse(ch_dir["auto_launch"])
                        self.assertNotIn("OMTN01", ch_dir["reply"])

                        # /api/runtime/import-hf-bf16 without out_path fails on missing hf_dir, never NameError on time
                        req_bf = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/runtime/import-hf-bf16",
                            data=json.dumps({"hf_dir": str(Path(td) / "missing_hf")}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            urllib.request.urlopen(req_bf, timeout=5.0)
                            self.fail("expected 400 for missing hf_dir")
                        except urllib.error.HTTPError as e:
                            try:
                                self.assertEqual(e.code, 400)
                                err_doc = json.loads(e.read().decode("utf-8"))
                                self.assertNotIn("name 'time' is not defined", err_doc.get("error", ""))
                            finally:
                                e.close()
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=3.0)
        finally:
            if old_state is None:
                os.environ.pop("OMEGA_STUDIO_STATE_DIR", None)
            else:
                os.environ["OMEGA_STUDIO_STATE_DIR"] = old_state


if __name__ == "__main__":
    unittest.main()
