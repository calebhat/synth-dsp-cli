#!/usr/bin/env python3
"""3-Stage De-FX Timbre Verification & Mono-Collapse Phase Auditor (`synth-timbre-audit`).

Implements a 3-stage objective mastering & sound-design QA pipeline:
  Stage 1 — Dry-Core Bypass QA (`--dry-core` headless flag when available, with automatic
            Python spatial/time/pump bypass fallback, or direct `--wav` + `--dry-wav` comparison):
            measures dry oscillator/wavetable/filter RMS, harmonic richness, `3–6 kHz` harsh
            resonance spike, attack rise time (`ms`), and flags `fx_carried` patches whose dry
            core collapses without reverb/wash.
  Stage 2 — True-Peak Headroom, Loudness & Role/Snapshot Invariants: 4x FFT-interpolated
            True Peak (`<= 0.05 dBTP`), digital clip sample count (`0`), `Bass / Sub`
            HPF invariant (`<= 35 Hz`), and embedded `snapshots: {A, B, C}` inspection.
  Stage 3 — `(L+R)*0.5` Mono-Collapse Phase & Transient Crest Survival Gate:
            - `>200 Hz` mono-collapse loss `<= 2.5 dB`
            - `>200 Hz` stereo phase correlation `>= +0.25` (or mono)
            - `<120 Hz` sub phase correlation `>= 0.99` on `Bass / Sub` (`width <= 0.05`)
            - Dry-to-wet crest factor survival `|wet_crest - dry_crest| <= 3.0 dB` (role-aware)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import soundfile as sf  # type: ignore[import-not-found]
except ImportError:
    sf = None  # type: ignore[assignment]

EPS = 1e-12

# Spatial / time / wash / pump keys zeroed during Dry-Core verification
DRY_CORE_ZERO_KEYS: dict[str, float] = {
    "reverb_on": 0.0,
    "reverb_dry_wet": 0.0,
    "delay_on": 0.0,
    "delay_dry_wet": 0.0,
    "chorus_on": 0.0,
    "chorus_dry_wet": 0.0,
    "phaser_on": 0.0,
    "phaser_dry_wet": 0.0,
    "flanger_on": 0.0,
    "flanger_dry_wet": 0.0,
    "nova_shimmer_mix": 0.0,
    "nova_granular_mix": 0.0,
    "nova_stutter_mode": 0.0,
    "nova_stutter_mix": 0.0,
    "nova_pump_depth": 0.0,
    "nova_sc_low_db": 0.0,
    "nova_vocal_pocket_db": 0.0,
    "nova_fx_duck": 0.0,
}

_DRY_CORE_FLAG_CACHE: dict[str, bool] = {}


def get_synth_headless_bin(override: str | Path | None = None) -> Path:
    """Resolve headless synth binary from override, SYNTH_HEADLESS_BIN, or PATH."""
    if override:
        return Path(override).expanduser()
    env = os.environ.get("SYNTH_HEADLESS_BIN", "").strip()
    if env:
        return Path(env).expanduser()
    found = shutil.which("synth-headless")
    return Path(found) if found else Path("synth-headless")


def get_fx_headless_bin(override: str | Path | None = None) -> Path:
    """Resolve headless FX binary from override, SYNTH_FX_HEADLESS_BIN, or SYNTH_HEADLESS_BIN."""
    if override:
        return Path(override).expanduser()
    env = os.environ.get("SYNTH_FX_HEADLESS_BIN", "").strip()
    if env:
        return Path(env).expanduser()
    found = shutil.which("synth-fx-headless")
    if found:
        return Path(found)
    return get_synth_headless_bin()


def headless_supports_dry_core(bin_path: Path) -> bool:
    key = str(bin_path)
    if key in _DRY_CORE_FLAG_CACHE:
        return _DRY_CORE_FLAG_CACHE[key]
    if not bin_path.exists() and shutil.which(key) is None:
        _DRY_CORE_FLAG_CACHE[key] = False
        return False
    try:
        r = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, timeout=3.0, check=False)
        txt = f"{r.stdout}\n{r.stderr}"
        ok = "--dry-core" in txt
    except Exception:
        ok = False
    _DRY_CORE_FLAG_CACHE[key] = ok
    return ok


def make_dry_core_patch(patch_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `patch_dict` with spatial/time/pump FX zeroed while keeping raw core intact."""
    out = copy.deepcopy(patch_dict)
    st = out.setdefault("settings", {})
    for k, v in DRY_CORE_ZERO_KEYS.items():
        if k in st or k.startswith("nova_") or k.endswith("_on") or k.endswith("_dry_wet"):
            st[k] = v
    return out


def load_patch_from_any(path: Path) -> tuple[dict[str, Any], bool] | None:
    """Load `(patch_dict, is_fx)` from `.vital`, `.json`, `.novasynth`, `.novasynthfx`, or VST3 `.bwpreset`."""
    suf = path.suffix.lower()
    if suf in (".vital", ".novasynth", ".json"):
        return json.loads(path.read_text(encoding="utf-8")), False
    if suf in (".novasynthfx", ".fxjson"):
        return json.loads(path.read_text(encoding="utf-8")), True
    if suf == ".bwpreset":
        raw = path.read_bytes()
        pk = raw.find(b"PK\x03\x04")
        if pk < 0:
            return None
        with zipfile.ZipFile(io.BytesIO(raw[pk:])) as zf:
            vp_names = [n for n in zf.namelist() if n.endswith(".vstpreset")]
            if not vp_names:
                return None
            vp = zf.read(vp_names[0])
        if len(vp) < 64 or vp[:4] != b"VST3":
            return None
        uid = vp[8:40].decode("ascii", "ignore").strip()
        nul = vp.find(b"\x00", 48)
        if nul <= 48:
            return None
        try:
            payload = json.loads(vp[48:nul].decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        return payload, uid.endswith("4E564658")
    return None


def infer_patch_role(path: Path, meta: dict[str, Any], is_fx: bool) -> str:
    style = str(meta.get("preset_style") or "").strip()
    low_nm = f"{path.stem} {meta.get('preset_name', '')}".lower()
    if is_fx:
        if any(w in low_nm or w in style.lower() for w in ("pump", "bus", "halftime", "quarter")):
            return "Bus / Pump FX"
        return "Vocal FX"
    if style in ("Bass / Sub", "Supersaw", "Pad", "Pluck / Keys", "Lead", "Wub / FX Hit", "Vocal Chop"):
        return style
    if "chop" in low_nm or "vox" in low_nm or "vocal" in style.lower():
        return "Vocal Chop"
    if any(w in low_nm for w in ("wub", "fxhit", "donk", "impact", "braam", "turnaround", "stutter hit", "chime hit")):
        return "Wub / FX Hit"
    if any(w in low_nm or w in style.lower() for w in ("bass", "sub", "808", "reese")):
        return "Bass / Sub"
    if "supersaw" in style.lower() or "supersaw" in low_nm or "chords" in low_nm:
        return "Supersaw"
    if "pad" in style.lower() or "pad" in low_nm or "velvet" in low_nm:
        return "Pad"
    if any(w in low_nm or w in style.lower() for w in ("pluck", "arp", "bell", "keys", "rhodes", "organ")):
        return "Pluck / Keys"
    return "Lead"


def build_vocal_test_input_wav(out_wav: Path, sr: int = 48000, dur_sec: float = 1.0) -> None:
    """Write a deterministic -12 dBFS stereo sung-vowel + 6.5 kHz sibilant burst test WAV for audio-FX auditing."""
    t = np.arange(int(sr * dur_sec), dtype=np.float64) / sr
    vib = np.sin(2.0 * np.pi * 5.2 * t) * 0.003
    sig = np.zeros_like(t)
    for h, amp in ((1, 1.0), (2, 0.62), (3, 0.42), (4, 0.28), (5, 0.18), (6, 0.11)):
        sig += amp * np.sin(2.0 * np.pi * (220.0 * h) * (t + vib))
    sig += np.where((t >= 0.08) & (t <= 0.22), 0.16, 0.0) * np.sin(2.0 * np.pi * 6500.0 * t)
    sig = (sig / max(float(np.max(np.abs(sig))), 1e-9) * (10.0 ** (-12.0 / 20.0))).astype(np.float32)
    pcm = np.clip(np.column_stack([sig, sig]) * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_wav_stereo_f32(wp: Path) -> tuple[np.ndarray, int]:
    """Read an audio file as float32 stereo `(N, 2)` and integer sample rate."""
    if not wp.is_file():
        return np.zeros((0, 2), dtype=np.float32), 48000
    if sf is not None:
        arr, sr = sf.read(str(wp), dtype="float32", always_2d=True)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        return arr, int(sr)
    with wave.open(str(wp), "rb") as wf:
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        a = v.astype(np.float32) / 8388608.0
    else:
        a = np.frombuffer(raw, dtype=np.float32)
    out = a.reshape(-1, nch)[:, :2] if nch >= 2 else np.column_stack([a, a])
    return out, int(sr)


def compute_stereo_timbre_metrics(audio: np.ndarray, sr: int = 48000) -> dict[str, Any]:
    """Compute RMS, Crest, 4x True Peak, >200 Hz mono-collapse loss & correlation, <120 Hz corr, attack rise, & 3–6 kHz spike."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    else:
        arr = arr[:, :2]
    n = arr.shape[0]
    if n < 256:
        return {
            "silent": True,
            "rms_dbfs": -120.0,
            "sample_peak_dbfs": -120.0,
            "true_peak_dbfs": -120.0,
            "clip_samples": 0,
            "crest_db": 0.0,
            "mono_collapse_loss_db": 0.0,
            "hi_phase_corr_200hz": 1.0,
            "sub120_corr": 1.0,
            "sub120_width": 0.0,
            "attack_rise_ms": 0.0,
            "harsh_3_6khz_spike_db": 0.0,
            "harmonic_richness": 0.0,
        }

    left = arr[:, 0]
    right = arr[:, 1]
    rms = float(np.sqrt(np.mean(0.5 * (left * left + right * right)) + EPS))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    sp = float(np.max(np.abs(arr)))
    sample_peak_dbfs = 20.0 * math.log10(max(sp, 1e-9))
    clip_samples = int(np.sum(np.abs(arr) >= 0.999))
    crest_db = sample_peak_dbfs - rms_dbfs

    # 4x FFT-interpolated True Peak
    n_tp = min(n, sr)
    up_l = np.fft.irfft(np.fft.rfft(left[:n_tp]), n=n_tp * 4) * 4.0
    up_r = np.fft.irfft(np.fft.rfft(right[:n_tp]), n=n_tp * 4) * 4.0
    tp = float(max(np.max(np.abs(up_l)), np.max(np.abs(up_r))))
    true_peak_dbfs = 20.0 * math.log10(max(tp, 1e-9))

    # Frequency-split >200 Hz (Mono-Collapse & Stereo Phase) and <=120 Hz (Sub-Mono Lock)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec_l = np.fft.rfft(left)
    spec_r = np.fft.rfft(right)

    hi_mask = freqs >= 200.0
    l_hi = np.fft.irfft(spec_l * hi_mask, n=n)
    r_hi = np.fft.irfft(spec_r * hi_mask, n=n)
    m_hi = 0.5 * (l_hi + r_hi)
    st_hi_rms = float(np.sqrt(0.5 * (np.mean(l_hi ** 2) + np.mean(r_hi ** 2)) + EPS))
    mo_hi_rms = float(np.sqrt(np.mean(m_hi ** 2) + EPS))
    if 20.0 * math.log10(max(st_hi_rms, 1e-9)) > -58.0:
        mono_collapse_loss_db = max(0.0, 20.0 * math.log10(st_hi_rms / max(mo_hi_rms, 1e-9)))
        hi_denom = float(np.sqrt(np.sum(l_hi ** 2) * np.sum(r_hi ** 2)))
        hi_corr = float(np.sum(l_hi * r_hi) / hi_denom) if hi_denom > 1e-9 else 1.0
    else:
        mono_collapse_loss_db = 0.0
        hi_corr = 1.0

    sub_mask = (freqs >= 18.0) & (freqs <= 120.0)
    l_sub = np.fft.irfft(spec_l * sub_mask, n=n)
    r_sub = np.fft.irfft(spec_r * sub_mask, n=n)
    m_sub = 0.5 * (l_sub + r_sub)
    s_sub = 0.5 * (l_sub - r_sub)
    m_sub_rms = float(np.sqrt(np.mean(m_sub ** 2)))
    s_sub_rms = float(np.sqrt(np.mean(s_sub ** 2)))
    if 20.0 * math.log10(max(m_sub_rms + s_sub_rms, 1e-9)) > -60.0:
        sub120_width = s_sub_rms / max(m_sub_rms, 1e-9)
        sub_denom = float(np.sqrt(np.sum(l_sub ** 2) * np.sum(r_sub ** 2)))
        sub120_corr = float(np.sum(l_sub * r_sub) / sub_denom) if sub_denom > 1e-9 else 1.0
    else:
        sub120_width = 0.0
        sub120_corr = 1.0

    # Attack rise time (10% -> 90% of peak 2ms RMS envelope within first 350 ms)
    hop = max(1, int(sr * 0.002))
    max_att_n = min(n, int(sr * 0.35))
    n_env = max_att_n // hop
    if n_env >= 3:
        mono_att = 0.5 * (np.abs(left[: n_env * hop]) + np.abs(right[: n_env * hop]))
        env = np.sqrt(np.mean(mono_att.reshape(n_env, hop) ** 2, axis=1))
        pk_idx = int(np.argmax(env))
        pk_val = float(env[pk_idx])
        if pk_val > 1e-5:
            i10 = next((i for i in range(pk_idx + 1) if env[i] >= 0.10 * pk_val), 0)
            i90 = next((i for i in range(i10, pk_idx + 1) if env[i] >= 0.90 * pk_val), pk_idx)
            attack_rise_ms = max(0.5, (i90 - i10) * 2.0)
        else:
            attack_rise_ms = 0.0
    else:
        attack_rise_ms = 0.0

    # 3–6 kHz harsh narrowband resonance spike over local 1.5–9 kHz median + harmonic richness
    pow_spec = 0.5 * (np.abs(spec_l) ** 2 + np.abs(spec_r) ** 2) + EPS
    ctx_mask = (freqs >= 1500.0) & (freqs <= 9000.0)
    h_mask = (freqs >= 3000.0) & (freqs <= 6000.0)
    if np.any(ctx_mask) and np.any(h_mask):
        b_sz = max(1, int(round(35.0 / max(freqs[1] - freqs[0], 0.5))))
        h_vals = pow_spec[h_mask]
        if h_vals.size >= b_sz * 2:
            k_len = (h_vals.size // b_sz) * b_sz
            h_buckets = 10.0 * np.log10(h_vals[:k_len].reshape(-1, b_sz).mean(axis=1) + EPS)
            ctx_db = 10.0 * np.log10(float(np.median(pow_spec[ctx_mask])) + EPS)
            harsh_spike_db = max(0.0, float(np.percentile(h_buckets, 98)) - ctx_db)
        else:
            harsh_spike_db = 0.0
    else:
        harsh_spike_db = 0.0

    tot_band = float(np.sum(pow_spec[(freqs >= 40.0) & (freqs <= 12000.0)]) + EPS)
    upper_harm = float(np.sum(pow_spec[(freqs >= 180.0) & (freqs <= 8000.0)]))
    harmonic_richness = min(1.0, upper_harm / tot_band)

    return {
        "silent": rms_dbfs < -58.0,
        "rms_dbfs": round(rms_dbfs, 2),
        "sample_peak_dbfs": round(sample_peak_dbfs, 2),
        "true_peak_dbfs": round(true_peak_dbfs, 2),
        "clip_samples": clip_samples,
        "crest_db": round(crest_db, 2),
        "mono_collapse_loss_db": round(mono_collapse_loss_db, 3),
        "hi_phase_corr_200hz": round(hi_corr, 4),
        "sub120_corr": round(sub120_corr, 5),
        "sub120_width": round(sub120_width, 5),
        "attack_rise_ms": round(attack_rise_ms, 1),
        "harsh_3_6khz_spike_db": round(harsh_spike_db, 2),
        "harmonic_richness": round(harmonic_richness, 4),
    }


def evaluate_timbre_gates(
    wet_m: dict[str, Any],
    dry_m: dict[str, Any] | None = None,
    *,
    role: str = "Lead",
    pocket_hpf_hz: float = 0.0,
) -> dict[str, Any]:
    """Evaluate 3-stage De-FX, True-Peak, and Mono-Collapse QA gates from computed metrics."""
    eff_dry = dry_m if dry_m is not None else wet_m
    dry_score = 100.0
    issues: list[str] = []

    wet_minus_dry_db = round(float(wet_m["rms_dbfs"]) - float(eff_dry["rms_dbfs"]), 2)
    fx_carried = bool(
        dry_m is not None
        and ((eff_dry["silent"] and not wet_m["silent"]) or (not wet_m["silent"] and wet_minus_dry_db > 10.5))
    )
    if eff_dry["silent"]:
        dry_score -= 60.0
        issues.append(f"Dry core silent ({eff_dry['rms_dbfs']} dBFS)")
    elif fx_carried:
        dry_score -= 22.0
        issues.append(f"FX-carried timbre (wet exceeds dry core by +{wet_minus_dry_db} dB)")

    if eff_dry["harsh_3_6khz_spike_db"] > 14.0:
        pen = min(20.0, (eff_dry["harsh_3_6khz_spike_db"] - 14.0) * 2.5)
        dry_score -= pen
        issues.append(f"Harsh 3-6 kHz dry resonance (+{eff_dry['harsh_3_6khz_spike_db']} dB)")

    tp_ok = not wet_m["silent"] and float(wet_m["true_peak_dbfs"]) <= 0.05 and int(wet_m["clip_samples"]) == 0
    if not tp_ok:
        dry_score -= 18.0
        issues.append(f"True-peak/clipping over ({wet_m['true_peak_dbfs']} dBTP, clips={wet_m['clip_samples']})")

    role_hpf_ok = True
    if role == "Bass / Sub" and pocket_hpf_hz > 35.0:
        role_hpf_ok = False
        dry_score -= 25.0
        issues.append(f"Bass pocket_hpf_hz={pocket_hpf_hz:.1f} Hz (> 35 Hz)")

    mono_loss_ok = float(wet_m["mono_collapse_loss_db"]) <= 2.5
    if not mono_loss_ok:
        dry_score -= 20.0
        issues.append(f"Mono-collapse loss {wet_m['mono_collapse_loss_db']:.2f} dB (> 2.5 dB)")

    hi_corr_ok = float(wet_m["hi_phase_corr_200hz"]) >= 0.25
    if not hi_corr_ok:
        dry_score -= 15.0
        issues.append(f">200 Hz phase correlation {wet_m['hi_phase_corr_200hz']:.2f} (< +0.25)")

    sub_mono_ok = True
    if role == "Bass / Sub":
        sub_mono_ok = float(wet_m["sub120_corr"]) >= 0.99 and float(wet_m["sub120_width"]) <= 0.05
        if not sub_mono_ok:
            dry_score -= 20.0
            issues.append(f"Bass <120 Hz stereo leak (corr={wet_m['sub120_corr']}, width={wet_m['sub120_width']})")

    crest_delta_db = round(abs(float(wet_m["crest_db"]) - float(eff_dry["crest_db"])), 2)
    crest_cap = 5.5 if role in ("Pad", "Vocal FX", "Wub / FX Hit", "Bus / Pump FX") else 3.0
    crest_ok = crest_delta_db <= crest_cap
    if not crest_ok:
        dry_score -= 10.0
        issues.append(f"Crest survival delta {crest_delta_db:.2f} dB (> {crest_cap:.1f} dB)")

    passed = bool(
        not wet_m["silent"]
        and not eff_dry["silent"]
        and not fx_carried
        and tp_ok
        and role_hpf_ok
        and mono_loss_ok
        and hi_corr_ok
        and sub_mono_ok
        and crest_ok
    )

    return {
        "passed": passed,
        "dry_core_score": max(0, min(100, int(round(dry_score)))),
        "fx_carried": fx_carried,
        "wet_minus_dry_db": wet_minus_dry_db,
        "crest_survival_delta_db": crest_delta_db,
        "crest_survival_ok": crest_ok,
        "mono_collapse_ok": mono_loss_ok,
        "hi_phase_ok": hi_corr_ok,
        "sub_mono_ok": sub_mono_ok,
        "true_peak_ok": tp_ok,
        "role_hpf_ok": role_hpf_ok,
        "issues": issues,
    }


def audit_wav_file(
    wav_path: Path,
    *,
    dry_wav_path: Path | None = None,
    role: str = "Lead",
) -> dict[str, Any]:
    """Directly audit a stereo/mono WAV file (and optional dry WAV) without requiring a headless synth binary."""
    wet_audio, wet_sr = read_wav_stereo_f32(wav_path)
    wet_m = compute_stereo_timbre_metrics(wet_audio, wet_sr)
    dry_m: dict[str, Any] | None = None
    if dry_wav_path is not None:
        dry_audio, dry_sr = read_wav_stereo_f32(dry_wav_path)
        dry_m = compute_stereo_timbre_metrics(dry_audio, dry_sr)

    gates = evaluate_timbre_gates(wet_m, dry_m, role=role)
    return {
        "file": str(wav_path),
        "name": wav_path.name,
        "role": role,
        "is_fx": False,
        "dry_core_mode": "wav_pair" if dry_m is not None else "wav_single",
        "snapshots_embedded": [],
        "dry_metrics": dry_m if dry_m is not None else wet_m,
        "wet_metrics": wet_m,
        **gates,
    }


def audit_single_preset(
    path: Path,
    tmpdir: Path,
    fx_in_wav: Path,
    idx: int = 0,
    dur_sec: float = 1.0,
    *,
    synth_headless: Path | None = None,
    fx_headless: Path | None = None,
) -> dict[str, Any] | None:
    loaded = load_patch_from_any(path)
    if loaded is None:
        return None
    patch_dict, is_fx = loaded
    role = infer_patch_role(path, patch_dict, is_fx)
    st = patch_dict.get("settings") or {}
    bin_exe = (fx_headless or get_fx_headless_bin()) if is_fx else (synth_headless or get_synth_headless_bin())
    use_native_dry = headless_supports_dry_core(bin_exe)

    midi_arg = "60,64,67"
    if role == "Bass / Sub":
        midi_arg = "36"
    elif role == "Vocal Chop":
        s_root = int((st.get("sample") or {}).get("slice_root") or 36) if isinstance(st.get("sample"), dict) else 60
        midi_arg = str(s_root)
    elif role == "Wub / FX Hit":
        midi_arg = "48"
    elif role == "Lead":
        midi_arg = "64"

    wet_patch_p = tmpdir / f"wet_{idx}.json"
    wet_wav_p = tmpdir / f"wet_{idx}.wav"
    dry_wav_p = tmpdir / f"dry_{idx}.wav"
    wet_patch_p.write_text(json.dumps(patch_dict, separators=(",", ":")), encoding="utf-8")

    base_args = ["nice", "-n", "10", str(bin_exe), "-l", f"{dur_sec:.2f}", "--sr", "48000", "--json"]
    trig_args = ["--audio-in", str(fx_in_wav)] if is_fx else ["-m", midi_arg]

    # 1. Wet render
    subprocess.run(
        [*base_args, "--patch", str(wet_patch_p), "-o", str(wet_wav_p), *trig_args],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )

    # 2. Dry-core render (native `--dry-core` when available, else Python dry-core bypass clone)
    if use_native_dry:
        subprocess.run(
            [*base_args, "--dry-core", "--patch", str(wet_patch_p), "-o", str(dry_wav_p), *trig_args],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    else:
        dry_patch_p = tmpdir / f"dry_{idx}.json"
        dry_patch_p.write_text(json.dumps(make_dry_core_patch(patch_dict), separators=(",", ":")), encoding="utf-8")
        subprocess.run(
            [*base_args, "--patch", str(dry_patch_p), "-o", str(dry_wav_p), *trig_args],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        dry_patch_p.unlink(missing_ok=True)

    wet_audio, wet_sr = read_wav_stereo_f32(wet_wav_p)
    dry_audio, dry_sr = read_wav_stereo_f32(dry_wav_p)
    wet_patch_p.unlink(missing_ok=True)
    wet_wav_p.unlink(missing_ok=True)
    dry_wav_p.unlink(missing_ok=True)

    wet_m = compute_stereo_timbre_metrics(wet_audio, wet_sr)
    dry_m = compute_stereo_timbre_metrics(dry_audio, dry_sr)
    hpf_hz = float(st.get("nova_pocket_hpf_hz") or 0.0)
    gates = evaluate_timbre_gates(wet_m, dry_m, role=role, pocket_hpf_hz=hpf_hz)

    snaps = patch_dict.get("snapshots") if isinstance(patch_dict.get("snapshots"), dict) else {}
    snap_keys = sorted(k for k in ("A", "B", "C") if k in snaps)

    return {
        "file": str(path),
        "name": path.name,
        "role": role,
        "is_fx": is_fx,
        "dry_core_mode": "native_flag" if use_native_dry else "python_bypass_fallback",
        "snapshots_embedded": snap_keys,
        "dry_metrics": dry_m,
        "wet_metrics": wet_m,
        **gates,
    }


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="3-Stage De-FX Timbre & Mono-Collapse Phase Auditor")
    ap.add_argument("--wav", default=None, help="Audit a stereo/mono WAV file directly (no headless synth binary needed)")
    ap.add_argument("--dry-wav", default=None, help="Optional dry-core reference WAV to compare against --wav")
    ap.add_argument("--role", default="Lead", help="Role label for --wav gate thresholds (e.g. 'Bass / Sub', 'Supersaw', 'Lead')")
    ap.add_argument("--patch", default=None, help="Single .vital, .json, .novasynth, .novasynthfx, or VST3 .bwpreset file to audit")
    ap.add_argument("--dir", default=None, help="Folder of presets to audit recursively")
    ap.add_argument("--headless-bin", default=None, help="Path to headless synth binary (default: $SYNTH_HEADLESS_BIN)")
    ap.add_argument("--fx-headless-bin", default=None, help="Path to headless FX binary (default: $SYNTH_FX_HEADLESS_BIN)")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4), help="Parallel worker threads (default: 6)")
    ap.add_argument("--dur", type=float, default=1.0, help="Render duration per stage in seconds (default: 1.0)")
    ap.add_argument("--out", default=None, help="Optional JSON report path to write")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any audited target fails a gate")
    ap.add_argument("--json", action="store_true", help="Print JSON report (default)")
    args = ap.parse_args(argv)

    results: list[dict[str, Any]] = []
    if args.wav:
        wp = Path(args.wav).expanduser().resolve()
        if not wp.is_file():
            print(json.dumps({"ok": False, "error": f"File not found: {wp}"}))
            return 1
        dwp = Path(args.dry_wav).expanduser().resolve() if args.dry_wav else None
        if dwp is not None and not dwp.is_file():
            print(json.dumps({"ok": False, "error": f"Dry WAV not found: {dwp}"}))
            return 1
        results.append(audit_wav_file(wp, dry_wav_path=dwp, role=args.role))
    else:
        targets: list[Path] = []
        if args.patch:
            p = Path(args.patch).expanduser().resolve()
            if not p.is_file():
                print(json.dumps({"ok": False, "error": f"File not found: {p}"}))
                return 1
            targets.append(p)
        elif args.dir:
            d = Path(args.dir).expanduser().resolve()
            if not d.is_dir():
                print(json.dumps({"ok": False, "error": f"Directory not found: {d}"}))
                return 1
            for ext in ("*.vital", "*.novasynth", "*.novasynthfx", "*.bwpreset"):
                targets.extend(sorted(d.rglob(ext)))
        else:
            ap.error("Provide --wav <file>, --patch <file>, or --dir <folder>")
            return 2

        synth_bin = get_synth_headless_bin(args.headless_bin)
        fx_bin = get_fx_headless_bin(args.fx_headless_bin)

        with tempfile.TemporaryDirectory(prefix="synth_timbre_audit_") as td:
            tmpdir = Path(td)
            fx_in = tmpdir / "fx_test_in.wav"
            build_vocal_test_input_wav(fx_in, sr=48000, dur_sec=max(0.5, float(args.dur)))

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                futs = [
                    pool.submit(
                        audit_single_preset,
                        p,
                        tmpdir,
                        fx_in,
                        i,
                        float(args.dur),
                        synth_headless=synth_bin,
                        fx_headless=fx_bin,
                    )
                    for i, p in enumerate(targets)
                ]
                for f in futs:
                    r = f.result()
                    if r is not None:
                        results.append(r)

    passed_cnt = sum(1 for r in results if r["passed"])
    summary = {
        "ok": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "audited_count": len(results),
        "passed_count": passed_cnt,
        "failed_count": len(results) - passed_cnt,
        "all_passed": passed_cnt == len(results),
        "fx_carried_count": sum(1 for r in results if r["fx_carried"]),
        "mono_collapse_fail_count": sum(1 for r in results if not r["mono_collapse_ok"]),
        "true_peak_fail_count": sum(1 for r in results if not r["true_peak_ok"]),
        "snapshots_abc_count": sum(1 for r in results if len(r["snapshots_embedded"]) == 3),
        "results": results,
    }
    if args.out:
        op = Path(args.out).expanduser().resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.strict and not summary["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
