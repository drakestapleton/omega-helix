#!/usr/bin/env python3
"""Omega Studio — Conversational Local AI Agent & Raw-Tensor-Only (OMTN01) Droid Bridge.

Architecture (strictly zero external dependencies, zero telemetry):
  Human  <-- plain English -->  Local AI Agent (localhost :18090 / Ollama / deterministic offline)
  Local AI Agent  -- 128-byte raw binary OMTN01 tensor (ZERO English) -->  Omega Droids
  Omega Droids    -- 64-byte raw binary OMTN01 ACK + verified Helix spec -->  ChainManager / ollm
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import catalog as studio_catalog
import chain_runner as runner
import science as studio_science

OMTN_MAGIC = b"OMTN01\x00\x01"
OMTN_LEN = 128
OMTN_ACK_LEN = 64

# Domain mask bits inside OMTN01 raw binary header
DOM_CODE = 1 << 0
DOM_DOCS = 1 << 1
DOM_SCIENCE = 1 << 2
DOM_AGENTIC = 1 << 3
DOM_MATH = 1 << 4
DOM_QWEN3 = 1 << 5
DOM_SPIRAL = 1 << 6
DOM_LOCAL = 1 << 7

STRAND_COLORS = ["#22d3ee", "#a78bfa", "#34d399", "#fbbf24"]


# ---------------------------------------------------------------------------
# Local Persistent Human Preference Profile (~/.omega-studio/profile.json)
# ---------------------------------------------------------------------------

def _profile_path() -> Path:
    base = os.environ.get("OMEGA_STUDIO_STATE_DIR")
    if base:
        return Path(base).expanduser().resolve() / "profile.json"
    return (Path.home() / ".omega-studio" / "profile.json").resolve()


def _default_profile() -> dict[str, Any]:
    return {
        "schema": "omega-studio-profile-v1",
        "preferred_scale": "nano",
        "preferred_domains": [],
        "preferred_agent_url": "",
        "preferred_agent_model": "",
        "auto_pilot": False,
        "tinkerer_mode": False,
        "turns": 0,
        "recent_goals": [],
        "updated_utc": "",
    }


def load_profile() -> dict[str, Any]:
    p = _profile_path()
    base = _default_profile()
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                base.update(doc)
        except (OSError, ValueError):
            pass
    return base


def save_profile(patch: dict[str, Any], reset: bool = False) -> dict[str, Any]:
    p = _profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    prof = _default_profile() if reset else load_profile()
    if not reset and isinstance(patch, dict):
        for k in (
            "preferred_scale",
            "preferred_domains",
            "preferred_agent_url",
            "preferred_agent_model",
            "auto_pilot",
            "tinkerer_mode",
            "turns",
            "recent_goals",
        ):
            if k in patch:
                prof[k] = patch[k]
    prof["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    return prof


# ---------------------------------------------------------------------------
# Local AI Agent Discovery (Strictly localhost, short timeout, zero telemetry)
# ---------------------------------------------------------------------------

_AGENT_PROBE_TTL_S = 15.0
_AGENT_PROBE_TIMEOUT_S = 0.15
_AGENT_PROBE_LOCK = threading.Lock()
_AGENT_PROBE_CACHE: dict[str, Any] = {"ts": 0.0, "agents": None}


def _probe_single_agent(candidate: tuple[str, str, str], timeout: float) -> dict[str, Any] | None:
    name, probe_url, base_url = candidate
    try:
        req = urllib.request.Request(probe_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                doc = json.loads(resp.read().decode("utf-8", errors="replace"))
                models = [
                    str(m.get("id", ""))
                    for m in (doc.get("data") or [])
                    if isinstance(m, dict) and m.get("id")
                ]
                return {
                    "name": name,
                    "base_url": base_url,
                    "models": models[:8],
                    "default_model": models[0] if models else ("q36-35b" if "1809" in base_url else ""),
                    "reachable": True,
                }
    except Exception:
        return None
    return None


def probe_local_agents(*, force_refresh: bool = False, timeout: float = _AGENT_PROBE_TIMEOUT_S) -> list[dict[str, Any]]:
    now = time.monotonic()
    if not force_refresh:
        with _AGENT_PROBE_LOCK:
            cached = _AGENT_PROBE_CACHE["agents"]
            if cached is not None and (now - float(_AGENT_PROBE_CACHE["ts"])) < _AGENT_PROBE_TTL_S:
                return [dict(a) for a in cached]

    candidates = [
        ("omega-router", "http://127.0.0.1:18090/v1/models", "http://127.0.0.1:18090/v1"),
        ("q36-serve", "http://127.0.0.1:18091/v1/models", "http://127.0.0.1:18091/v1"),
        ("ollama", "http://127.0.0.1:11434/v1/models", "http://127.0.0.1:11434/v1"),
        ("vllm-local", "http://127.0.0.1:8000/v1/models", "http://127.0.0.1:8000/v1"),
    ]
    found: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates)) as pool:
        results = list(pool.map(lambda c: _probe_single_agent(c, timeout), candidates))
    for item in results:
        if item is not None:
            found.append(item)

    with _AGENT_PROBE_LOCK:
        _AGENT_PROBE_CACHE["ts"] = time.monotonic()
        _AGENT_PROBE_CACHE["agents"] = [dict(a) for a in found]
    return found


def suggest_prompt_for_domain(domain_mask: int, local_path: str | None = None) -> str:
    """Pick a domain-appropriate test prompt so Try Your AI works immediately."""
    if domain_mask & DOM_SCIENCE:
        return "Q: What Higgs boson mass did ATLAS measure? A:"
    if (domain_mask & DOM_LOCAL) and local_path:
        return "Summarize the key ideas from my files:"
    if domain_mask & DOM_CODE:
        return "fn main to int\n"
    if domain_mask & DOM_DOCS:
        return "# Omega Architecture\n"
    if domain_mask & DOM_QWEN3:
        return "Explain how this model works:"
    return "Omega "


def _call_local_agent_llm(
    base_url: str,
    model: str,
    user_msg: str,
    plan_summary: str,
    profile: dict[str, Any],
) -> str | None:
    """Ask a live localhost AI Agent to phrase a warm plain-English reply around the Droid plan."""
    if not base_url or not (base_url.startswith("http://127.0.0.1:") or base_url.startswith("http://localhost:")):
        return None
    url = base_url.rstrip("/") + "/chat/completions"
    sys_prompt = (
        "You are a helpful local assistant inside Omega Studio. "
        "Speak in 2 calm, plain-English sentences explaining what this model will learn "
        "and what the user can do with it next. Avoid internal jargon or acronyms, and "
        "never invent numbers outside the provided plan summary."
    )
    payload = {
        "model": model or "q36-35b",
        "temperature": 0.3,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"User said: {user_msg}\n"
                    f"Known preferences: scale={profile.get('preferred_scale')}, domains={profile.get('preferred_domains')}\n"
                    f"Droid OMTN01 Plan Summary: {plan_summary}\n"
                    "Reply directly to the user in plain English."
                ),
            },
        ],
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = doc.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = (choices[0].get("message") or {}).get("content")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Strict 128-Byte Binary OMTN01 Raw Intent Tensor Codec (ZERO English!)
# ---------------------------------------------------------------------------

def _fnv1a32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def encode_omtn01_intent(
    *,
    flags: int,
    domain_mask: int,
    vec16: list[float],
    ctrl8: list[int],
) -> bytes:
    """Encode a 128-byte raw binary OMTN01 tensor (zero English text inside)."""
    if len(vec16) != 16 or len(ctrl8) != 8:
        raise ValueError("OMTN01 requires 16 float32 + 8 uint32 slots")
    clamped_f = [max(0.0, min(1.0, float(v))) for v in vec16]
    clamped_u = [max(0, min(0xFFFFFFFF, int(v))) for v in ctrl8]
    body = struct.pack(
        "<8sII16f8I",
        OMTN_MAGIC,
        flags & 0xFFFFFFFF,
        domain_mask & 0xFFFFFFFF,
        *clamped_f,
        *clamped_u,
    )
    assert len(body) == 112
    tag = hashlib.sha256(body).digest()[:16]
    return body + tag


def decode_omtn01_intent(raw: bytes) -> dict[str, Any]:
    """Fail-closed binary OMTN01 tensor decoder used by the Droids."""
    if len(raw) != OMTN_LEN:
        raise ValueError(f"OMTN01 invalid length: {len(raw)} (expected {OMTN_LEN})")
    body, tag = raw[:112], raw[112:]
    if hashlib.sha256(body).digest()[:16] != tag:
        raise ValueError("OMTN01_ERR_TAMPER (rc=61): tensor integrity digest mismatch")
    unpacked = struct.unpack("<8sII16f8I", body)
    magic = unpacked[0]
    if magic != OMTN_MAGIC:
        raise ValueError("OMTN01_ERR_TAMPER (rc=61): invalid tensor magic")
    flags = unpacked[1]
    domain_mask = unpacked[2]
    vec16 = list(unpacked[3:19])
    ctrl8 = list(unpacked[19:27])
    return {
        "magic": "OMTN01",
        "flags": flags,
        "domain_mask": domain_mask,
        "vec16": [round(v, 4) for v in vec16],
        "ctrl8": ctrl8,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }


def _encode_omtn01_ack(
    *,
    valid: bool,
    params: int,
    footprint_bytes: int,
    n_strands: int,
    cern_events: int,
    omsc01_ok: bool,
    intent_tag8: bytes,
) -> bytes:
    body = struct.pack(
        "<8sIIQQQQ8s",
        b"OMTN01AK",
        1 if valid else 0,
        (n_strands & 0xFFFF) | ((1 if omsc01_ok else 0) << 16),
        max(0, int(params)),
        max(0, int(footprint_bytes)),
        max(0, int(cern_events)),
        int(datetime.datetime.now(datetime.timezone.utc).timestamp()),
        intent_tag8[:8],
    )
    # 8 + 4 + 4 + 8 + 8 + 8 + 8 + 8 = 56 bytes + 8 byte sha256 tag = 64 bytes
    tag8 = hashlib.sha256(body).digest()[:8]
    return body + tag8


# ---------------------------------------------------------------------------
# Raw-Tensor-Only Droid Decider (Curator Droid + Forge Droid + Verifier Droid)
# ---------------------------------------------------------------------------

def dispatch_omtn01_to_droids(
    raw_tensor: bytes,
    *,
    local_path: str | None = None,
    has_gb10: bool = False,
) -> dict[str, Any]:
    """Droids accept ONLY the 128-byte raw OMTN01 binary tensor (zero English)."""
    t = decode_omtn01_intent(raw_tensor)
    dm = t["domain_mask"]
    v = t["vec16"]
    c = t["ctrl8"]

    scale_enum = c[0]  # 0=nano, 1=medium, 2=full15m, 3=dna120m
    use_gpu = bool(c[4]) and has_gb10
    use_spforge = bool(c[5])
    export_hf = bool(c[6] & 1)
    export_gguf = bool(c[6] & 2)
    deep_train = bool(t["flags"] & 8)

    # 1. Curator Droid: maps raw tensor weights v[0..7] -> verified datasets & strands
    strands: list[dict[str, Any]] = []
    base_dataset = {"kind": "preset", "value": "omega-starter", "label": "Omega Starter Corpus"}
    name = "droid-helix"

    if dm & DOM_LOCAL and local_path:
        p = Path(local_path).expanduser().resolve()
        lbl = p.name or str(p)
        base_dataset = {"kind": "local", "value": str(p), "label": lbl}
        name = f"local-{re.sub(r'[^a-z0-9]+', '-', lbl.lower()).strip('-')[:18] or 'data'}"
        strands.append({
            "id": "strand-local",
            "name": lbl[:16] or "My Data",
            "color": STRAND_COLORS[0],
            "add_layers": 1,
            "growth": "growpro",
            "use_fcachem": not use_gpu,
            "steps": c[3] or 10,
            "lr_micro": 2000,
            "weight": 600,
            "dataset": {"kind": "local", "value": str(p), "label": lbl},
        })
        if dm & DOM_SCIENCE:
            strands.append({
                "id": "strand-cern-col",
                "name": "CERN Collisions",
                "color": STRAND_COLORS[1],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 10,
                "lr_micro": 2000,
                "weight": 400,
                "dataset": {"kind": "preset", "value": "cern-collisions", "label": "CERN Real Collision Spectra & Events"},
            })
    elif dm & DOM_SCIENCE:
        name = "cern-science-helix"
        base_dataset = {"kind": "preset", "value": "cern-collisions", "label": "CERN Real Collision Spectra & Events"}
        # Rank the 4 CERN specialist strands directly by raw float32 tensor weights v[4..7]
        cern_pool = [
            (v[4], "strand-cern-col", "CERN Collisions", "cern-collisions", "CERN Real Collision Spectra & Events"),
            (v[5], "strand-cern-om2", "OM-2 Kernels", "cern-om2-kernels", "Pure-OM-2 Collider Kernels & SM121 SASS"),
            (v[6], "strand-cern-stat", "Discovery Stats", "cern-discovery-stats", "Discovery Statistics, 4D Nuisance & CLs Math"),
            (v[7], "strand-cern-lean", "Lean 4 & OMSC01", "cern-lean-capsules", "Lean 4 Collider Proofs & OMSC01 Capsules"),
        ]
        cern_pool.sort(key=lambda x: -x[0])
        want_n = max(1, min(4, c[1] or 4))
        total_w = sum(max(0.1, x[0]) for x in cern_pool[:want_n])
        for idx, (wt, sid, sname, pid, plbl) in enumerate(cern_pool[:want_n]):
            strands.append({
                "id": sid,
                "name": sname,
                "color": STRAND_COLORS[idx % len(STRAND_COLORS)],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or (550 if deep_train else 10),
                "lr_micro": 8000 if deep_train else 2000,
                "weight": max(100, int(round(1000 * max(0.1, wt) / total_w))),
                "dataset": {"kind": "preset", "value": pid, "label": plbl},
            })
    elif dm & DOM_CODE:
        name = "code-agentic-helix"
        base_dataset = {"kind": "preset", "value": "omega-starter", "label": "Omega Starter Corpus"}
        strands = [
            {
                "id": "strand-code",
                "name": "Pure-OM Code",
                "color": STRAND_COLORS[0],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 12,
                "lr_micro": 2000,
                "weight": 550,
                "dataset": {"kind": "preset", "value": "omega-native", "label": "Pure-Omega (.om) Engine Sources"},
            },
            {
                "id": "strand-agent",
                "name": "Agentic Docs",
                "color": STRAND_COLORS[1],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 12,
                "lr_micro": 2000,
                "weight": 450,
                "dataset": {"kind": "preset", "value": "omega-docs", "label": "Omega Architecture Docs"},
            },
        ]
    elif dm & DOM_DOCS:
        name = "docs-architect-helix"
        base_dataset = {"kind": "preset", "value": "omega-docs", "label": "Omega Architecture Docs"}
        strands = [
            {
                "id": "strand-docs",
                "name": "Architecture",
                "color": STRAND_COLORS[0],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 12,
                "lr_micro": 2000,
                "weight": 1000,
                "dataset": {"kind": "preset", "value": "omega-docs", "label": "Omega Architecture Docs"},
            },
        ]
    else:
        name = "starter-helix"
        strands = [
            {
                "id": "strand-code",
                "name": "Code",
                "color": STRAND_COLORS[0],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 10,
                "lr_micro": 2000,
                "weight": 500,
                "dataset": {"kind": "preset", "value": "omega-native", "label": "Pure-Omega (.om) Engine Sources"},
            },
            {
                "id": "strand-science",
                "name": "CERN Science",
                "color": STRAND_COLORS[1],
                "add_layers": 1,
                "growth": "growpro",
                "use_fcachem": not use_gpu,
                "steps": c[3] or 10,
                "lr_micro": 2000,
                "weight": 500,
                "dataset": {"kind": "preset", "value": "cern-collisions", "label": "CERN Real Collision Spectra & Events"},
            },
        ]

    # 2. Forge Droid: maps scale_enum + architecture vector -> exact Helix spec
    is_qwen3 = bool(dm & DOM_QWEN3)
    mode = "universal" if (is_qwen3 and not (dm & DOM_SCIENCE)) else ("hybrid" if (export_hf or export_gguf) else "dna")
    if mode == "universal":
        strands = []

    if scale_enum == 3 and use_gpu:
        geo = {"V": 4096, "T": 256, "D": 768, "H": 12, "H_KV": 12, "F": 3072, "L": 16, "B": 16, "tokenizer": "bpe"}
        base_steps = c[2] or 2000
    elif scale_enum == 2 and use_gpu:
        geo = {"V": 2048, "T": 128, "D": 384, "H": 6, "H_KV": 6, "F": 1024, "L": 8, "B": 4, "tokenizer": "bpe"}
        base_steps = c[2] or 500
    elif scale_enum == 1:
        if deep_train:
            geo = {"V": 512, "T": 96, "D": 64, "H": 4, "H_KV": 2 if is_qwen3 else 4, "F": 128, "L": 3, "B": 4, "tokenizer": "bpe"}
            base_steps = c[2] or 1200
        else:
            geo = {"V": 512, "T": 32, "D": 64, "H": 4, "H_KV": 2 if is_qwen3 else 4, "F": 128, "L": 4, "B": 2, "tokenizer": "bpe"}
            base_steps = c[2] or 24
    else:
        # Fast Nano CPU/Laptop run (~8-15s)
        geo = {"V": 256 if not is_qwen3 else 300, "T": 16 if not is_qwen3 else 32, "D": 32, "H": 2 if not is_qwen3 else 4, "H_KV": 2, "F": 64, "L": 2, "B": 2, "tokenizer": "byte" if not is_qwen3 else "bpe"}
        base_steps = c[2] or 12

    spec: dict[str, Any] = {
        "name": name,
        "mode": mode,
        "arch": "qwen3" if is_qwen3 else "custom",
        "tokenizer": geo["tokenizer"],
        "V": geo["V"],
        "T": geo["T"],
        "D": geo["D"],
        "H": geo["H"],
        "H_KV": geo["H_KV"],
        "F": geo["F"],
        "L": geo["L"],
        "B": geo["B"],
        "LP": 0,
        "LC": 0,
        "NP": 1,
        "adapt_thresh_micro": 0,
        "msg_gain_micro": 0,
        "use_gpu": use_gpu,
        "gpu_precision": "bf16",
        "use_spforge": use_spforge,
        "base_steps": base_steps,
        "lr_micro": 10000 if deep_train else (3000 if scale_enum == 0 else 2000),
        "spclip_mode": 1,
        "export_hf": export_hf,
        "hf_dtype": "bf16" if is_qwen3 else "f32",
        "export_gguf": export_gguf,
        "base_dataset": base_dataset,
        "strands": strands,
    }

    est = runner.estimate_chain(spec)

    # 3. Verifier Droid: checks live CERN OMSC01 capsule & emits 64-byte raw OMTN01 ACK tensor
    sci_ov = studio_science.get_science_overview()
    cern_events = int(sci_ov["headline"]["total_real_events"])
    omsc_ok = bool(sci_ov["active_capsule"].get("ok"))
    ack_raw = _encode_omtn01_ack(
        valid=bool(est.get("valid")),
        params=int(est.get("params", 0)),
        footprint_bytes=int(est.get("footprint_bytes", 0)),
        n_strands=len(strands),
        cern_events=cern_events,
        omsc01_ok=omsc_ok,
        intent_tag8=raw_tensor[112:120],
    )

    return {
        "ok": bool(est.get("valid")),
        "omtn01_in": {
            "bytes": len(raw_tensor),
            "hex_head": raw_tensor[:24].hex(),
            "sha256": t["sha256"],
            "domain_mask": dm,
            "vec16": t["vec16"],
            "ctrl8": t["ctrl8"],
            "raw_hex": raw_tensor.hex(),
        },
        "omtn01_ack": {
            "bytes": len(ack_raw),
            "hex_head": ack_raw[:24].hex(),
            "sha256": hashlib.sha256(ack_raw).hexdigest(),
        },
        "spec": spec,
        "estimate": est,
        "suggested_prompt": suggest_prompt_for_domain(dm, local_path=local_path),
        "includes_cern_science": bool(dm & DOM_SCIENCE),
        "cern_live_events": cern_events,
        "cern_higgs_z": sci_ov["headline"]["higgs_comb_z"],
        "omsc01_verified": omsc_ok,
    }


# ---------------------------------------------------------------------------
# Human <-> Local AI Agent Conversational Planner
# ---------------------------------------------------------------------------

_PATH_RE = re.compile(r"(?:~|/[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._-]+)+")


def _extract_intent_from_message(msg: str, profile: dict[str, Any], has_gb10: bool) -> dict[str, Any]:
    low = (msg or "").strip().lower()
    m_path = _PATH_RE.search(msg or "")
    local_path = m_path.group(0) if m_path else None

    is_greeting = bool(
        re.fullmatch(r"(hi|hello|hey|yo|sup|start|help|what can you do\??)", low)
    ) or not low

    wants_science = any(k in low for k in (
        "cern", "higgs", "physics", "particle", "science", "atlas", "cms",
        "dark photon", "dimuon", "collider", "cls", "cwola", "lean", "omsc01",
    ))
    wants_code = any(k in low for k in ("code", "omega", ".om", "kernel", "compiler", "programming", "agentic", "droid"))
    wants_docs = any(k in low for k in ("doc", "readme", "architecture", "spec", "notes", "write"))
    wants_qwen = any(k in low for k in ("qwen", "gguf", "safetensors", "huggingface", "hf", "export"))
    wants_spiral = any(k in low for k in ("spiral", "moe", "2048", "razor", "crystalliz", "apu"))
    wants_spforge = any(k in low for k in ("spforge", "closed-form", "ridge", "one-shot", "instant"))
    wants_deep = any(k in low for k in ("long", "deep", "useable", "usable", "thorough", "converge", "real model", "really train"))

    scale_enum = 0
    if any(k in low for k in ("120m", "huge", "large", "full gpu", "big")):
        scale_enum = 3 if has_gb10 else 1
    elif any(k in low for k in ("15m", "15.8m", "serious")):
        scale_enum = 2 if has_gb10 else 1
    elif wants_deep or any(k in low for k in ("medium", "mid", "2m", "bpe")):
        scale_enum = 1
    elif any(k in low for k in ("fast", "quick", "nano", "tiny", "laptop")):
        scale_enum = 0
    else:
        ps = profile.get("preferred_scale", "nano")
        scale_enum = {"nano": 0, "medium": 1, "full15m": 2, "dna120m": 3}.get(ps, 0)

    dm = 0
    if wants_code:
        dm |= DOM_CODE
    if wants_docs:
        dm |= DOM_DOCS
    if wants_science:
        dm |= DOM_SCIENCE
    if "agent" in low or "swarm" in low or "droid" in low:
        dm |= DOM_AGENTIC
    if "lean" in low or "proof" in low or "math" in low:
        dm |= DOM_MATH
    if wants_qwen:
        dm |= DOM_QWEN3
    if wants_spiral:
        dm |= DOM_SPIRAL
    if local_path:
        dm |= DOM_LOCAL

    # If user gave a concrete non-greeting goal with no explicit keywords, infer starter + science
    if not is_greeting and dm == 0:
        dm = DOM_CODE | DOM_SCIENCE

    # 16 continuous float32 intent weights (ZERO English)
    vec16 = [
        0.95 if (dm & DOM_CODE) else 0.25,
        0.90 if (dm & DOM_DOCS) else 0.20,
        0.98 if (dm & DOM_SCIENCE) else 0.15,
        0.85 if (dm & DOM_AGENTIC) else 0.20,
        # 4 CERN specialist strand weights
        0.98 if any(k in low for k in ("higgs", "cms", "atlas", "collision", "spectrum", "dark", "cern", "physics", "science")) else 0.45,
        0.94 if any(k in low for k in ("kernel", "om2", "sass", "gb10", "code", "cern", "physics", "science")) else 0.40,
        0.92 if any(k in low for k in ("stat", "nuisance", "cls", "cwola", "anomaly", "discovery", "cern", "science")) else 0.35,
        0.90 if any(k in low for k in ("lean", "proof", "capsule", "omsc01", "verify", "cern", "science")) else 0.35,
        # Scale & engine weights
        min(1.0, scale_enum / 3.0),
        0.95 if wants_spiral else 0.10,
        0.95 if wants_qwen else 0.10,
        1.0 if has_gb10 else 0.0,
        # Training & verification weights
        0.35 if scale_enum == 0 else 0.75,
        0.95 if wants_spforge else 0.20,
        0.95 if wants_qwen else 0.10,
        1.0,  # always verify SHA-256 + OpenWALDO + OMSC01
    ]

    n_strands = 4 if (dm & DOM_SCIENCE) else 2
    if "1 strand" in low or "single strand" in low:
        n_strands = 1
    elif "2 strand" in low:
        n_strands = 2

    export_flags = (1 if wants_qwen else 0) | (2 if wants_qwen else 0)
    ctrl8 = [
        scale_enum,
        n_strands,
        1200 if wants_deep else (12 if scale_enum == 0 else (24 if scale_enum == 1 else 500)),
        550 if wants_deep else (10 if scale_enum == 0 else 16),
        1 if has_gb10 else 0,
        1 if wants_spforge else 0,
        export_flags,
        _fnv1a32(local_path.encode("utf-8")) if local_path else 0,
    ]
    return {
        "is_greeting": is_greeting,
        "local_path": local_path,
        "domain_mask": dm,
        "scale_enum": scale_enum,
        "wants_deep": wants_deep,
        "vec16": vec16,
        "ctrl8": ctrl8,
    }


def get_agent_initial_state(bin_dir: Path | None = None, runs_dir: Path | None = None) -> dict[str, Any]:
    sys_info = runner.detect_system(bin_dir=bin_dir, runs_dir=runs_dir)
    profile = load_profile()
    agents = probe_local_agents()
    sci = studio_science.get_science_overview()

    starters = [
        {
            "id": "cern-4strand",
            "tag": f"Physics · {sci['headline']['total_real_events']:,} real events",
            "accent": "c6",
            "eta": "~15 sec",
            "title": "Particle Physics Expert",
            "subtitle": "Trains 4 focused physics skills on real CERN collision data, discovery statistics, and verified proofs.",
            "prompt": "Train a 4-strand CERN particle physics specialist model on our real ATLAS Higgs & CMS collisions, pure-OM-2 kernels, discovery stats, and Lean 4 capsules.",
            "suggested_prompt": "Q: What Higgs boson mass did ATLAS measure? A:",
        },
        {
            "id": "code-agent",
            "tag": "Coding & Docs",
            "accent": "c1",
            "eta": "~10 sec",
            "title": "Code & Architecture Helper",
            "subtitle": "Builds a fast local coding model with separate Code and Architecture skills you can mix or switch between.",
            "prompt": "Train a fast Nano DNA Merkle chain for Pure-Omega code and agentic architecture docs.",
            "suggested_prompt": "fn main to int\n",
        },
        {
            "id": "local-folder",
            "tag": "Private & Offline",
            "accent": "c3",
            "eta": "Your files",
            "title": "Train on Your Own Folder",
            "subtitle": "Point at any folder of notes, docs, or code on your computer — nothing ever leaves your machine.",
            "prompt": "I want to train a specialist strand on my own local folder.",
            "suggested_prompt": "Summarize the key ideas from my files:",
        },
        {
            "id": "qwen-export",
            "tag": "Standard Export",
            "accent": "c4",
            "eta": "~20 sec",
            "title": "Exportable Qwen3 Model",
            "subtitle": "Trains a compact Qwen3 model and exports standard Safetensors and GGUF files ready for other tools.",
            "prompt": "Train a Qwen3 model with BPE tokenizer and export HF Safetensors and GGUF v3.",
            "suggested_prompt": "Explain how this model works:",
        },
    ]

    return {
        "ok": True,
        "system": sys_info,
        "profile": profile,
        "local_agents": agents,
        "active_agent": agents[0] if agents else None,
        "science_summary": {
            "total_real_events": sci["headline"]["total_real_events"],
            "higgs_comb_z": sci["headline"]["higgs_comb_z"],
            "live_mode": sci["live_mode"],
            "omsc01_ok": bool(sci["active_capsule"].get("ok")),
            "x0": sci["active_capsule"].get("x0", ""),
            "presets": [
                {"id": pid, **meta} for pid, meta in studio_science.SCIENCE_PRESET_META.items()
            ],
        },
        "starters": starters,
    }


def handle_agent_chat(
    message: str,
    *,
    auto_pilot: bool = False,
    start_now: bool = False,
    agent_url: str = "",
    agent_model: str = "",
    bin_dir: Path | None = None,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Human talks in English -> Local AI Agent encodes raw 128B OMTN01 tensor -> Droids decide."""
    sys_info = runner.detect_system(bin_dir=bin_dir, runs_dir=runs_dir)
    has_gb10 = bool(sys_info.get("has_gb10"))
    profile = load_profile()
    msg_clean = (message or "").strip()

    parsed = _extract_intent_from_message(msg_clean, profile, has_gb10)

    # Greeting / discovery turn: get to know the human first!
    if parsed["is_greeting"] or (
        "local folder" in msg_clean.lower() and not parsed["local_path"]
    ):
        is_folder_ask = "local folder" in msg_clean.lower()
        reply = (
            "Paste the path to a folder on your computer (for example `/Users/you/notes`), "
            "and say if you want a quick test (~10s) or a deeper run. Everything stays 100% offline on your machine."
            if is_folder_ask
            else (
                "Tell me what you want your AI to learn — particle physics, coding, your own local files, "
                "or an exportable Qwen3 model — and I'll pick the right datasets and training setup for you."
            )
        )
        return {
            "ok": True,
            "mode": "interview",
            "agent_engine": "local-deterministic",
            "reply": reply,
            "auto_launch": False,
            "suggested_prompt": "Summarize the key ideas from my files:" if is_folder_ask else "Omega ",
            "quick_replies": [
                "Train a particle physics expert",
                "Train a code & docs helper",
                "Build an exportable Qwen3 model",
                "Run a quick 10-second test",
            ],
            "profile": profile,
            "plan": None,
        }

    # Compile strict 128-byte raw binary OMTN01 intent tensor (ZERO English!)
    raw_tensor = encode_omtn01_intent(
        flags=1 | (8 if parsed.get("wants_deep") else 0),
        domain_mask=parsed["domain_mask"],
        vec16=parsed["vec16"],
        ctrl8=parsed["ctrl8"],
    )

    # Dispatch strictly raw binary OMTN01 tensor to the Droids
    droid_out = dispatch_omtn01_to_droids(
        raw_tensor,
        local_path=parsed["local_path"],
        has_gb10=has_gb10,
    )

    # Update local human preference profile (zero telemetry)
    scale_names = {0: "nano", 1: "medium", 2: "full15m", 3: "dna120m"}
    dom_tags = []
    if parsed["domain_mask"] & DOM_SCIENCE:
        dom_tags.append("cern-science")
    if parsed["domain_mask"] & DOM_CODE:
        dom_tags.append("pure-om-code")
    if parsed["domain_mask"] & DOM_DOCS:
        dom_tags.append("docs")
    if parsed["domain_mask"] & DOM_QWEN3:
        dom_tags.append("qwen3")
    if parsed["domain_mask"] & DOM_LOCAL:
        dom_tags.append("local-data")

    recent = [msg_clean[:120]] + [g for g in (profile.get("recent_goals") or []) if g != msg_clean[:120]]
    merged_doms = list(dict.fromkeys(dom_tags + (profile.get("preferred_domains") or [])))[:6]
    profile = save_profile({
        "preferred_scale": scale_names.get(parsed["scale_enum"], "nano"),
        "preferred_domains": merged_doms,
        "auto_pilot": bool(auto_pilot),
        "turns": int(profile.get("turns", 0)) + 1,
        "recent_goals": recent[:6],
    })

    spec = droid_out["spec"]
    est = droid_out["estimate"]
    strand_names = [s["name"] for s in spec.get("strands", [])]
    strand_str = ", ".join(strand_names) if strand_names else "a single unified model"
    should_launch = bool((auto_pilot or start_now) and droid_out["ok"])
    plan_summary = (
        f"Model '{spec['name']}' ({est.get('params', 0):,} parameters, "
        f"{spec['base_steps']} training steps, dataset='{spec['base_dataset']['label']}', "
        f"skills=[{strand_str}])."
    )

    # Optionally phrase reply with live localhost AI Agent (:18090 / Ollama) if connected
    agent_engine = "local-deterministic"
    llm_reply = None
    chosen_url = (agent_url or profile.get("preferred_agent_url") or "").strip()
    chosen_model = (agent_model or profile.get("preferred_agent_model") or "").strip()
    if not chosen_url:
        live_eps = probe_local_agents()
        if live_eps:
            chosen_url = live_eps[0]["base_url"]
            chosen_model = chosen_model or live_eps[0]["default_model"]
    if chosen_url:
        llm_reply = _call_local_agent_llm(chosen_url, chosen_model, msg_clean, plan_summary, profile)
        if llm_reply:
            agent_engine = f"local-llm ({chosen_model or chosen_url})"

    if llm_reply:
        reply = llm_reply
    elif droid_out["includes_cern_science"]:
        reply = (
            f"Ready to train {spec['name']} on {droid_out['cern_live_events']:,} real CERN collision events "
            f"across {len(strand_names)} focused skills ({strand_str}) — {est.get('params', 0):,} parameters total. "
            f"{'Starting training now!' if should_launch else 'Click Start Training below, or tell me what to adjust.'}"
        )
    else:
        reply = (
            f"Ready to train {spec['name']} ({est.get('params', 0):,} parameters, {spec['base_steps']} steps) "
            f"using {spec['base_dataset']['label']} with {strand_str}. "
            f"{'Starting training now!' if should_launch else 'Click Start Training below, or ask me to change the size or data.'}"
        )

    return {
        "ok": True,
        "mode": "plan",
        "agent_engine": agent_engine,
        "reply": reply,
        "auto_launch": should_launch,
        "suggested_prompt": droid_out["suggested_prompt"],
        "quick_replies": [
            "Make it faster (~10s)",
            "Add particle physics skills",
            "Train deeper for better quality",
            "Include Safetensors & GGUF export",
        ],
        "profile": profile,
        "plan": droid_out,
    }
