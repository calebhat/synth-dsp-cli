#!/usr/bin/env python3
"""Multi-threaded parallel evolutionary synth patch optimizer (`synth-patch-opt`).

Mutates Vital-compatible JSON synth patches across oscillator, filter, unison,
envelope, FX, and output-bus parameters, renders candidates in parallel across
CPU worker threads via a headless synth CLI (`SYNTH_HEADLESS_BIN`), scores each
candidate against a target reference stem WAV (6-band spectral contour, 32-bin
log-frequency similarity, temporal envelope groove, stereo width, crest factor,
and optional CLAP audio embeddings), and writes/pushes the winning patch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import soundfile as sf  # type: ignore[import-not-found]
except ImportError:
    sf = None  # type: ignore[assignment]

try:
    import laion_clap  # type: ignore[import-not-found]
except ImportError:
    laion_clap = None  # type: ignore[assignment]


BANDS_6 = [
    ("sub", 20.0, 60.0),
    ("bass", 60.0, 200.0),
    ("low_mid", 200.0, 500.0),
    ("mid", 500.0, 2000.0),
    ("high_mid", 2000.0, 6000.0),
    ("air", 6000.0, 16000.0),
]

# Role-targeted parameter search spaces: (param_name, min_val, max_val, step_sigma, is_int)
ROLE_PARAM_SPACES: dict[str, list[tuple[str, float, float, float, bool]]] = {
    "bass": [
        ("osc_1_level", 0.45, 0.95, 0.12, False),
        ("osc_1_unison_voices", 1, 7, 2.0, True),
        ("osc_1_unison_detune", 0.0, 3.2, 0.6, False),
        ("osc_1_wave_frame", 0.0, 256.0, 35.0, False),
        ("osc_1_distortion_amount", 0.0, 0.75, 0.15, False),
        ("osc_2_level", 0.0, 0.85, 0.18, False),
        ("osc_2_unison_voices", 1, 5, 2.0, True),
        ("filter_1_cutoff", 24.0, 110.0, 14.0, False),
        ("filter_1_resonance", 0.0, 0.65, 0.14, False),
        ("filter_1_drive", 0.0, 14.0, 3.0, False),
        ("distortion_drive", 0.0, 22.0, 4.5, False),
        ("distortion_mix", 0.0, 0.85, 0.18, False),
        ("compressor_mix", 0.0, 0.85, 0.2, False),
        ("env_1_decay", 0.2, 2.2, 0.4, False),
        ("env_1_sustain", 0.35, 1.0, 0.18, False),
        ("env_1_release", 0.05, 0.8, 0.15, False),
        ("nova_sub_mono_hz", 90.0, 160.0, 20.0, False),
        ("nova_pump_depth", 0.0, 0.75, 0.15, False),
    ],
    "chords": [
        ("osc_1_unison_voices", 4, 16, 3.0, True),
        ("osc_1_unison_detune", 1.2, 5.5, 0.8, False),
        ("osc_1_stereo_spread", 0.45, 1.0, 0.15, False),
        ("osc_1_wave_frame", 0.0, 256.0, 35.0, False),
        ("osc_2_level", 0.25, 0.90, 0.15, False),
        ("osc_2_unison_voices", 3, 12, 3.0, True),
        ("osc_2_unison_detune", 1.2, 5.5, 0.8, False),
        ("filter_1_cutoff", 48.0, 128.0, 14.0, False),
        ("filter_1_resonance", 0.0, 0.45, 0.1, False),
        ("filter_1_drive", 0.0, 8.0, 2.0, False),
        ("chorus_dry_wet", 0.0, 0.65, 0.15, False),
        ("reverb_dry_wet", 0.05, 0.55, 0.12, False),
        ("reverb_decay_time", 0.5, 4.5, 0.8, False),
        ("compressor_mix", 0.0, 0.85, 0.2, False),
        ("env_1_attack", 0.01, 0.85, 0.18, False),
        ("env_1_release", 0.2, 2.0, 0.35, False),
        ("nova_pocket_hpf_hz", 120.0, 240.0, 25.0, False),
        ("nova_pump_depth", 0.0, 0.85, 0.18, False),
    ],
    "lead": [
        ("osc_1_unison_voices", 1, 9, 2.0, True),
        ("osc_1_unison_detune", 0.2, 4.2, 0.7, False),
        ("osc_1_wave_frame", 0.0, 256.0, 38.0, False),
        ("osc_1_distortion_amount", 0.0, 0.8, 0.15, False),
        ("osc_2_level", 0.0, 0.85, 0.18, False),
        ("filter_1_cutoff", 52.0, 132.0, 14.0, False),
        ("filter_1_resonance", 0.0, 0.55, 0.12, False),
        ("distortion_drive", 0.0, 16.0, 3.5, False),
        ("distortion_mix", 0.0, 0.75, 0.16, False),
        ("delay_dry_wet", 0.0, 0.45, 0.1, False),
        ("reverb_dry_wet", 0.05, 0.45, 0.1, False),
        ("env_1_attack", 0.0, 0.35, 0.08, False),
        ("env_1_decay", 0.12, 1.8, 0.3, False),
        ("env_1_sustain", 0.1, 1.0, 0.2, False),
        ("env_1_release", 0.08, 1.2, 0.2, False),
        ("nova_pocket_hpf_hz", 130.0, 260.0, 30.0, False),
    ],
}
ROLE_PARAM_SPACES["pad"] = ROLE_PARAM_SPACES["chords"]
ROLE_PARAM_SPACES["pluck"] = ROLE_PARAM_SPACES["lead"]
ROLE_PARAM_SPACES["synth"] = ROLE_PARAM_SPACES["chords"]
ROLE_PARAM_SPACES["fx"] = [
    ("nova_pitch_snap", 0.0, 1.0, 0.2, False),
    ("nova_pitch_speed", 0.1, 1.0, 0.2, False),
    ("nova_formant_shift", -4.0, 4.0, 1.2, False),
    ("nova_vocal_double", 0.0, 0.8, 0.18, False),
    ("filter_fx_cutoff", 48.0, 132.0, 14.0, False),
    ("filter_fx_resonance", 0.0, 0.45, 0.1, False),
    ("compressor_mix", 0.0, 0.9, 0.18, False),
    ("distortion_drive", 0.0, 18.0, 3.5, False),
    ("distortion_mix", 0.0, 0.75, 0.15, False),
    ("chorus_dry_wet", 0.0, 0.65, 0.14, False),
    ("delay_dry_wet", 0.0, 0.45, 0.10, False),
    ("reverb_dry_wet", 0.0, 0.55, 0.12, False),
    ("reverb_decay_time", 0.5, 4.5, 0.8, False),
    ("eq_high_gain", -6.0, 9.0, 2.5, False),
    ("eq_band_gain", -6.0, 6.0, 2.0, False),
    ("nova_pocket_hpf_hz", 60.0, 320.0, 35.0, False),
    ("nova_pump_depth", 0.0, 0.85, 0.18, False),
]
ROLE_PARAM_SPACES["vocal"] = ROLE_PARAM_SPACES["fx"]

# 2-Pass De-FX Optimizer: separate dry-core vs wet-spatial parameter sets
WET_FX_PARAM_NAMES: set[str] = {
    "chorus_dry_wet",
    "reverb_dry_wet",
    "reverb_decay_time",
    "delay_dry_wet",
    "nova_shimmer_mix",
    "nova_granular_mix",
    "nova_stutter_mode",
    "nova_stutter_mix",
    "nova_pump_depth",
    "nova_fx_duck",
}

WET_TAIL_PARAM_SPACE: list[tuple[str, float, float, float, bool]] = [
    ("chorus_dry_wet", 0.0, 0.55, 0.14, False),
    ("reverb_dry_wet", 0.0, 0.50, 0.12, False),
    ("reverb_decay_time", 0.4, 4.2, 0.75, False),
    ("delay_dry_wet", 0.0, 0.40, 0.10, False),
    ("nova_shimmer_mix", 0.0, 0.45, 0.10, False),
    ("nova_granular_mix", 0.0, 0.40, 0.10, False),
    ("nova_tape_warmth", 0.0, 0.55, 0.12, False),
    ("nova_air_exciter", 0.0, 0.55, 0.12, False),
    ("nova_fx_duck", 0.15, 0.85, 0.15, False),
    ("nova_pump_depth", 0.0, 0.80, 0.16, False),
    ("nova_soft_clip", 0.5, 1.0, 0.15, False),
]

DRY_CORE_BYPASS_OVERRIDES: dict[str, float] = {
    "reverb_on": 0.0,
    "reverb_dry_wet": 0.0,
    "delay_on": 0.0,
    "delay_dry_wet": 0.0,
    "chorus_on": 0.0,
    "chorus_dry_wet": 0.0,
    "phaser_on": 0.0,
    "flanger_on": 0.0,
    "nova_shimmer_mix": 0.0,
    "nova_granular_mix": 0.0,
    "nova_stutter_mode": 0.0,
    "nova_stutter_mix": 0.0,
    "nova_pump_depth": 0.0,
    "nova_sc_low_db": 0.0,
    "nova_vocal_pocket_db": 0.0,
    "nova_fx_duck": 0.0,
}

_DRY_CORE_SUPPORT_CACHE: dict[str, bool] = {}


def get_headless_bin(override: str | Path | None = None, is_fx: bool = False) -> Path:
    """Resolve headless synth renderer path from override, env vars, or PATH."""
    if override:
        return Path(override).expanduser()
    if is_fx:
        fx_env = os.environ.get("SYNTH_FX_HEADLESS_BIN", "").strip()
        if fx_env:
            return Path(fx_env).expanduser()
    env = os.environ.get("SYNTH_HEADLESS_BIN", "").strip()
    if env:
        return Path(env).expanduser()
    found = shutil.which("synth-fx-headless" if is_fx else "synth-headless")
    if found:
        return Path(found)
    return Path("synth-fx-headless" if is_fx else "synth-headless")


def _headless_supports_dry_core(headless_bin: Path) -> bool:
    key = str(headless_bin)
    if key in _DRY_CORE_SUPPORT_CACHE:
        return _DRY_CORE_SUPPORT_CACHE[key]
    try:
        r = subprocess.run([str(headless_bin), "--help"], capture_output=True, text=True, timeout=3.0, check=False)
        ok = "--dry-core" in f"{r.stdout}\n{r.stderr}"
    except Exception:
        ok = False
    _DRY_CORE_SUPPORT_CACHE[key] = ok
    return ok


def slice_onset_attack_and_tail(
    audio: np.ndarray,
    sr: int = 48000,
    attack_gate_ms: float = 60.0,
    tail_end_ms: float = 600.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Isolate `0..attack_gate_ms` post-onset attack windows vs `attack_gate_ms..tail_end_ms` wet-tail windows."""
    n = len(audio)
    att_n = max(512, int(round(sr * (attack_gate_ms / 1000.0))))
    tail_n = max(att_n + 1024, int(round(sr * (tail_end_ms / 1000.0))))
    if n <= att_n * 2:
        return audio, audio

    mono = 0.5 * (audio[:, 0].astype(np.float64) + audio[:, 1].astype(np.float64))
    hop = max(64, int(sr * 0.005))
    n_fr = n // hop
    env = np.sqrt(np.mean(mono[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
    diff = np.maximum(0.0, np.diff(env, prepend=0.0))
    thresh = max(1e-4, float(np.max(diff)) * 0.22)

    onset_samples: list[int] = []
    min_gap = max(att_n, int(sr * 0.14))
    for fi in range(n_fr):
        if diff[fi] >= thresh:
            s_idx = fi * hop
            if not onset_samples or (s_idx - onset_samples[-1]) >= min_gap:
                onset_samples.append(s_idx)
    if not onset_samples:
        onset_samples = [0]

    att_chunks: list[np.ndarray] = []
    tail_chunks: list[np.ndarray] = []
    for s0 in onset_samples[:12]:
        s_att_end = min(n, s0 + att_n)
        if s_att_end - s0 >= 256:
            att_chunks.append(audio[s0:s_att_end])
        s_tail_end = min(n, s0 + tail_n)
        if s_tail_end - s_att_end >= 512:
            tail_chunks.append(audio[s_att_end:s_tail_end])

    att_out = np.concatenate(att_chunks, axis=0) if att_chunks else audio[: min(n, att_n * 2)]
    tail_out = np.concatenate(tail_chunks, axis=0) if tail_chunks else audio[min(n // 2, att_n) :]
    return att_out, tail_out


def compute_mono_collapse_loss_db(audio: np.ndarray, sr: int = 48000) -> float:
    """Measure >200 Hz mid-energy loss (dB) when stereo `(L, R)` is collapsed to `(L+R)*0.5`."""
    if len(audio) < 512:
        return 0.0
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    freqs = np.fft.rfftfreq(len(left), d=1.0 / sr)
    hi = freqs >= 200.0
    lh = np.fft.irfft(np.fft.rfft(left) * hi, n=len(left))
    rh = np.fft.irfft(np.fft.rfft(right) * hi, n=len(right))
    mh = 0.5 * (lh + rh)
    st_rms = math.sqrt(0.5 * (float(np.mean(lh * lh)) + float(np.mean(rh * rh))) + 1e-12)
    mo_rms = math.sqrt(float(np.mean(mh * mh)) + 1e-12)
    if 20.0 * math.log10(max(st_rms, 1e-9)) < -58.0:
        return 0.0
    return max(0.0, 20.0 * math.log10(st_rms / max(mo_rms, 1e-9)))


def load_stereo_48k(path: Path, start_sec: float = 0.0, dur_sec: float | None = None) -> np.ndarray:
    """Load an audio file as float32 stereo at 48 kHz."""
    if sf is not None:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    else:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
            v = np.where(v & 0x800000, v - 0x1000000, v)
            arr = v.astype(np.float32) / 8388608.0
        else:
            arr = np.frombuffer(raw, dtype=np.float32)
        data = arr.reshape(-1, n_ch)

    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if start_sec > 0.0:
        s0 = int(round(start_sec * sr))
        data = data[s0:]
    if dur_sec is not None and dur_sec > 0.0:
        n = int(round(dur_sec * sr))
        data = data[:n]
    if sr != 48000 and len(data) > 0:
        new_n = max(1, int(round(len(data) * 48000.0 / sr)))
        old_x = np.linspace(0.0, 1.0, len(data))
        new_x = np.linspace(0.0, 1.0, new_n)
        out = np.empty((new_n, 2), dtype=np.float32)
        out[:, 0] = np.interp(new_x, old_x, data[:, 0])
        out[:, 1] = np.interp(new_x, old_x, data[:, 1])
        data = out
    return data


def extract_fast_features(audio: np.ndarray, sr: int = 48000) -> dict[str, Any]:
    """Extract 6-band spectral balance, 32-bin log-frequency contour, temporal RMS envelope, stereo width, and crest."""
    if len(audio) < 1024:
        return {"silent": True, "rms_db": -120.0}
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    rms = float(np.sqrt(np.mean(0.5 * (left * left + right * right)) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    peak = float(np.max(np.abs(audio)))
    crest_db = 20.0 * math.log10(max(peak, 1e-9) / max(rms, 1e-9))
    width = float(np.sqrt(np.mean(side * side) + 1e-12) / (np.sqrt(np.mean(mid * mid) + 1e-12) + 1e-9))

    # Welch-style averaged power spectrum over 4096-sample frames
    n_fft = 4096
    hop = 2048
    win = np.hanning(n_fft)
    n_frames = max(1, (len(mid) - n_fft) // hop)
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    step = max(1, n_frames // 48)
    count = 0
    for i in range(0, n_frames, step):
        seg = mid[i * hop : i * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag2 = np.abs(np.fft.rfft(seg * win)) ** 2
        acc += mag2
        count += 1
    acc /= max(1, count)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    total_pow = float(np.sum(acc) + 1e-12)
    band_rel_db = {}
    for bname, f0, f1 in BANDS_6:
        mask = (freqs >= f0) & (freqs < f1)
        bp = float(np.sum(acc[mask]) + 1e-12)
        band_rel_db[bname] = 10.0 * math.log10(bp / total_pow)

    # 32-bin log-frequency spectral contour (normalized)
    edges = np.geomspace(30.0, 16000.0, 33)
    bins = np.zeros(32, dtype=np.float64)
    for bi in range(32):
        mask = (freqs >= edges[bi]) & (freqs < edges[bi + 1])
        bins[bi] = math.log10(float(np.mean(acc[mask])) + 1e-12) if np.any(mask) else -12.0
    bins -= np.mean(bins)
    norm = float(np.linalg.norm(bins) + 1e-12)
    contour = bins / norm

    # Envelope dynamics (32-bin temporal RMS shape to reward matching pump/groove)
    seg_len = max(1, len(mid) // 32)
    env = np.array(
        [
            math.sqrt(float(np.mean(mid[k * seg_len : (k + 1) * seg_len] ** 2)) + 1e-12)
            for k in range(32)
        ],
        dtype=np.float64,
    )
    env_norm = env / (float(np.linalg.norm(env)) + 1e-12)

    return {
        "silent": rms_db < -55.0,
        "rms_db": rms_db,
        "crest_db": crest_db,
        "width": width,
        "bands": band_rel_db,
        "contour": contour,
        "env": env_norm,
    }


def score_candidate(
    target_feat: dict[str, Any],
    cand_feat: dict[str, Any],
    role: str,
    *,
    clap_sim: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Score a candidate audio feature dict against a target reference (0..100)."""
    if cand_feat.get("silent"):
        return 0.0, {"band_mae_db": 99.0, "contour_sim": 0.0, "width_err": 1.0, "env_sim": 0.0}

    band_diffs = [abs(target_feat["bands"][b] - cand_feat["bands"][b]) for b, _, _ in BANDS_6]
    if role == "bass":
        weights = [1.8, 1.6, 1.0, 0.9, 0.8, 0.6]
    else:
        weights = [0.6, 1.0, 1.2, 1.4, 1.4, 1.1]
    band_mae = float(sum(w * d for w, d in zip(weights, band_diffs)) / sum(weights))
    band_score = max(0.0, 100.0 - band_mae * 5.2)

    contour_cos = float(np.dot(target_feat["contour"], cand_feat["contour"]))
    contour_score = max(0.0, min(100.0, (contour_cos + 0.2) / 1.2 * 100.0))

    env_cos = float(np.dot(target_feat["env"], cand_feat["env"]))
    env_score = max(0.0, min(100.0, env_cos * 100.0))

    width_err = abs(target_feat["width"] - cand_feat["width"])
    width_score = max(0.0, 100.0 - width_err * 95.0)

    crest_err = abs(target_feat["crest_db"] - cand_feat["crest_db"])
    crest_score = max(0.0, 100.0 - crest_err * 6.5)

    dsp_total = (
        0.38 * band_score
        + 0.30 * contour_score
        + 0.14 * env_score
        + 0.10 * width_score
        + 0.08 * crest_score
    )

    metrics: dict[str, float] = {
        "band_mae_db": round(band_mae, 2),
        "contour_sim": round(contour_cos, 4),
        "env_sim": round(env_cos, 4),
        "width_err": round(width_err, 3),
        "crest_err_db": round(crest_err, 2),
    }

    if clap_sim is not None:
        clap_score = max(0.0, min(100.0, (float(clap_sim) + 0.1) / 1.1 * 100.0))
        total = 0.82 * dsp_total + 0.18 * clap_score
        metrics["clap_sim"] = round(float(clap_sim), 4)
    else:
        total = dsp_total

    return round(total, 3), metrics


def mutate_patch(
    base_patch: dict[str, Any],
    role: str,
    rng: random.Random,
    scale: float = 1.0,
    *,
    mode: str = "full",
    core_anchors: dict[str, float] | None = None,
    core_constrain_pct: float = 0.15,
) -> dict[str, Any]:
    """Return a Gaussian-mutated clone of `base_patch` within role-specific parameter bounds."""
    cand = copy.deepcopy(base_patch)
    settings = cand.setdefault("settings", {})
    full_space = ROLE_PARAM_SPACES.get(role, ROLE_PARAM_SPACES["chords"])
    if mode == "dry_core":
        space = [sp for sp in full_space if sp[0] not in WET_FX_PARAM_NAMES] or full_space
    elif mode == "wet_tail":
        core_sub = [sp for sp in full_space if sp[0] not in WET_FX_PARAM_NAMES][:4]
        space = list(WET_TAIL_PARAM_SPACE) + core_sub
    else:
        space = full_space

    n_mut = rng.randint(2, min(6, len(space)))
    for pname, lo, hi, sigma, is_int in rng.sample(space, n_mut):
        cur = float(settings.get(pname, 0.5 * (lo + hi)))
        eff_lo, eff_hi = lo, hi
        if mode == "wet_tail" and core_anchors and pname in core_anchors and pname not in WET_FX_PARAM_NAMES:
            anc = float(core_anchors[pname])
            band = max(abs(anc) * core_constrain_pct, (hi - lo) * core_constrain_pct * 0.5)
            eff_lo = max(lo, anc - band)
            eff_hi = min(hi, anc + band)
            sigma = sigma * 0.35
        nxt = cur + rng.gauss(0.0, sigma * scale)
        nxt = max(eff_lo, min(eff_hi, nxt))
        if is_int:
            nxt = float(int(round(nxt)))
        settings[pname] = nxt
    return cand


class _OptionalClapScorer:
    """Lazy wrapper around `laion_clap` when `--use-clap` is requested and installed."""

    def __init__(self, target_audio_48k: np.ndarray) -> None:
        if laion_clap is None:
            raise RuntimeError("laion_clap is not installed. Install with: pip install 'synth-dsp-cli[clap]'")
        self._model = laion_clap.CLAP_Module(enable_fusion=False)
        self._model.load_ckpt()
        self._target_emb = self._embed(target_audio_48k)

    def _embed(self, stereo_48k: np.ndarray) -> np.ndarray:
        mono = 0.5 * (stereo_48k[:, 0] + stereo_48k[:, 1]).astype(np.float32)
        emb = self._model.get_audio_embedding_from_data(x=mono[None, :], use_tensor=False)[0]
        emb = np.asarray(emb, dtype=np.float64)
        return emb / (float(np.linalg.norm(emb)) + 1e-12)

    def similarity(self, cand_audio_48k: np.ndarray) -> float:
        emb = self._embed(cand_audio_48k)
        return float(np.dot(self._target_emb, emb))


def render_and_score_one(
    idx: int,
    patch: dict[str, Any],
    tmpdir: Path,
    target_feat: dict[str, Any],
    role: str,
    bpm: float,
    bars: float,
    notes: str | None,
    midi_json: str | None,
    audio_in: str | None = None,
    *,
    headless_bin: Path | None = None,
    dry_core: bool = False,
    attack_gate_ms: float = 0.0,
    tail_target_feat: dict[str, Any] | None = None,
    clap_scorer: _OptionalClapScorer | None = None,
) -> tuple[float, int, dict[str, Any], dict[str, float], Path]:
    exe = headless_bin or get_headless_bin(is_fx=bool(audio_in))
    p_path = tmpdir / f"cand_{idx}.json"
    w_path = tmpdir / f"cand_{idx}.wav"
    use_native_dry = dry_core and _headless_supports_dry_core(exe)
    render_patch = patch
    if dry_core and not use_native_dry:
        render_patch = copy.deepcopy(patch)
        st_d = render_patch.setdefault("settings", {})
        for dk, dv in DRY_CORE_BYPASS_OVERRIDES.items():
            st_d[dk] = dv
    p_path.write_text(json.dumps(render_patch, separators=(",", ":")), encoding="utf-8")

    cmd = [
        "nice",
        "-n",
        "10",
        str(exe),
        "--patch",
        str(p_path),
        "-o",
        str(w_path),
        "--bpm",
        f"{bpm:.3f}",
        "--sr",
        "48000",
        "--oversampling",
        "0",
    ]
    if use_native_dry:
        cmd.append("--dry-core")
    if audio_in:
        cmd.extend(["--audio-in", audio_in])
    else:
        cmd.extend(["--bars", f"{bars:.3f}"])
        if midi_json:
            cmd.extend(["--midi-json", midi_json])
        elif notes:
            cmd.extend(["--notes", notes])
        else:
            cmd.extend(["--notes", "36" if role == "bass" else "48,55,60,64"])

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0, check=False)
    if r.returncode != 0 or not w_path.is_file():
        return 0.0, idx, patch, {"error": r.stderr.strip()[:120]}, w_path  # type: ignore[dict-item]

    audio = load_stereo_48k(w_path)
    clap_sim = clap_scorer.similarity(audio) if (clap_scorer is not None and not dry_core) else None
    if attack_gate_ms > 0.0:
        att_audio, tail_audio = slice_onset_attack_and_tail(audio, 48000, attack_gate_ms=attack_gate_ms)
        if dry_core:
            feat = extract_fast_features(att_audio)
            sc, metrics = score_candidate(target_feat, feat, role)
        else:
            full_feat = extract_fast_features(audio)
            tail_feat = extract_fast_features(tail_audio)
            sc_full, metrics = score_candidate(target_feat, full_feat, role, clap_sim=clap_sim)
            sc_tail, _ = score_candidate(tail_target_feat or target_feat, tail_feat, role)
            mono_loss = compute_mono_collapse_loss_db(audio, 48000)
            phase_pen = max(0.0, (mono_loss - 2.5) * 14.0)
            sc = round(max(0.0, 0.55 * sc_tail + 0.45 * sc_full - phase_pen), 3)
            metrics["mono_collapse_loss_db"] = round(mono_loss, 3)
    else:
        feat = extract_fast_features(audio)
        sc, metrics = score_candidate(target_feat, feat, role, clap_sim=clap_sim)
    return sc, idx, patch, metrics, w_path


CANONICAL_STYLES = (
    "Bass / Sub",
    "Supersaw",
    "Pad",
    "Pluck / Keys",
    "Lead",
    "Wub / FX Hit",
    "Vocal Chop",
    "Vocal FX",
    "Bus / Pump FX",
)

ROLE_TO_STYLE = {
    "bass": "Bass / Sub",
    "chords": "Supersaw",
    "pad": "Pad",
    "pluck": "Pluck / Keys",
    "lead": "Lead",
    "synth": "Supersaw",
    "wub": "Wub / FX Hit",
    "vocal": "Vocal FX",
    "fx": "Bus / Pump FX",
}


def _normalize_style(raw_style: str, role: str, hint: str) -> str:
    s = (raw_style or "").strip().lower()
    h = f"{s} {hint.lower()}"
    if s in {"bass / sub", "bass", "sub", "sub bass", "reese", "808"}:
        return "Bass / Sub"
    if s in {"supersaw", "chords", "saw", "supersaws"}:
        return "Supersaw"
    if s in {"pad", "pads", "atmosphere", "ambient", "cloud"}:
        return "Pad"
    if s in {"pluck / keys", "pluck / arp", "pluck", "arp", "sequence", "bell", "keys", "piano", "rhodes"}:
        return "Pluck / Keys"
    if s in {"lead", "leads"}:
        return "Lead"
    if s in {"wub / fx hit", "wub", "one-shot", "oneshot", "fx hit", "sfx", "percussion", "ear candy", "riser", "impact", "fill"}:
        return "Wub / FX Hit"
    if s in {"vocal chop", "vox chop", "chop", "chopper"}:
        return "Vocal Chop"
    if s in {"vocal fx", "vocal", "vocals", "vox"}:
        return "Vocal FX"
    if s in {"bus / pump fx", "bus fx", "pump", "fx", "rack"}:
        return "Bus / Pump FX"
    if any(k in h for k in ("vocal-chop", "vox-chop", "vox_chop", "chop-lead")):
        return "Vocal Chop"
    if any(k in h for k in ("wub", "fxhit", "fx-hit", "one-shot", "riser", "impact")):
        return "Wub / FX Hit"
    if hint.lower().endswith(".fxjson"):
        return "Vocal FX" if any(k in h for k in ("vocal", "vox", "shout")) else "Bus / Pump FX"
    return ROLE_TO_STYLE.get(role, "Lead")


def _normalize_section(raw_section: str, style: str, hint: str) -> str:
    s = (raw_section or "").strip().lower()
    if s in {"verse", "build", "drop", "fill", "any"}:
        return s
    h = f"{style.lower()} {hint.lower()}"
    if any(k in h for k in ("verse", "breakdown", "intro")):
        return "verse"
    if any(k in h for k in ("build", "pre-chorus", "prechorus", "riser")):
        return "build"
    if style == "Wub / FX Hit" or any(k in h for k in ("wub", "fill", "fxhit", "one-shot", "ear-candy")):
        return "fill"
    if any(k in h for k in ("drop", "chorus", "supersaw", "growl", "hyper")):
        return "drop"
    return "any"


def _infer_sonic_tags(patch: dict[str, Any], hint: str = "") -> list[str]:
    tags: list[str] = []

    def add(t: str) -> None:
        t = t.strip().lower()
        if t and t not in tags and len(tags) < 5:
            tags.append(t)

    s = patch.get("settings") or {}
    g = lambda k, d=0.0: float(s.get(k, d)) if isinstance(s.get(k, d), (int, float)) else d

    if g("nova_sub_mono_hz") >= 40.0:
        add("mono-sub")
    if g("nova_chop_mode") >= 0.5:
        add("chopper")
    if g("nova_pitch_snap") >= 0.15:
        add("key-locked")
    if abs(g("nova_formant_shift")) >= 0.4:
        add("formant")
    if g("nova_vocal_double") >= 0.15:
        add("velvet-dbl")
    if g("nova_pump_depth") >= 0.15:
        add("halftime" if int(round(g("nova_pump_rate"))) == 1 else "pumping")
    if g("osc_1_unison_voices") >= 12.0 or g("osc_2_unison_voices") >= 12.0:
        add("16v")
    if g("osc_1_stereo_spread") >= 0.7 or (g("chorus_on") > 0.5 and g("chorus_dry_wet") >= 0.25):
        add("wide")
    if g("distortion_on") > 0.5 and g("distortion_drive") >= 4.0 and g("distortion_mix") >= 0.18:
        add("gritty")
    if g("filter_1_on") > 0.5 and g("filter_1_cutoff") <= 74.0:
        add("dark")
    elif (g("eq_on") > 0.5 and g("eq_high_gain") >= 1.8) or (g("filter_1_on") > 0.5 and g("filter_1_cutoff") >= 106.0):
        add("bright")
    if g("reverb_on") > 0.5 and g("reverb_dry_wet") >= 0.30:
        add("velvet")
    h = f"{hint} {patch.get('comments', '')}".lower()
    for kw, tag in (("velvet", "velvet"), ("dark", "dark"), ("shimmer", "air"), ("air", "air")):
        if kw in h:
            add(tag)
    if len(tags) < 3 and g("nova_pocket_hpf_hz") >= 100.0:
        add("pocket-hpf")
    if len(tags) < 3 and g("compressor_on") > 0.5 and g("compressor_mix") >= 0.3:
        add("ott")
    return tags or ["synth"]


def normalize_evolved_metadata(patch: dict[str, Any], role: str, out_path: Path) -> dict[str, Any]:
    """Ensure evolved patch JSON has canonical style, section, tags, and display name."""
    hint = f"{patch.get('preset_name', '')} {out_path.name}"
    style = _normalize_style(str(patch.get("preset_style", "")), role, hint)
    section = _normalize_section(str(patch.get("section", "")), style, hint)
    patch["preset_style"] = style
    patch["section"] = section
    existing = [str(t).strip().lower() for t in (patch.get("tags") or []) if isinstance(t, str) and t.strip()]
    inferred = _infer_sonic_tags(patch, hint)
    merged: list[str] = []
    for t in existing + inferred:
        if t not in merged and len(merged) < 5:
            merged.append(t)
    patch["tags"] = merged
    if not str(patch.get("preset_name", "")).strip():
        patch["preset_name"] = out_path.stem.replace("-", " ").replace("_", " ").title()
    return patch


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Multi-threaded parallel evolutionary synth patch optimizer.")
    ap.add_argument("--seed", required=True, help="Seed Vital-compatible JSON synth patch")
    ap.add_argument("--target", required=True, help="Reference target stem WAV/FLAC/OGG")
    ap.add_argument("--out", required=True, help="Output winning JSON patch path")
    ap.add_argument("--role", default="chords", choices=["bass", "chords", "pad", "lead", "pluck", "synth", "fx", "vocal"])
    ap.add_argument("--audio-in", default=None, help="Input dry audio WAV for audio-FX patch optimization")
    ap.add_argument(
        "--headless-bin",
        default=None,
        help="Path to headless synth renderer binary (default: $SYNTH_HEADLESS_BIN or $SYNTH_FX_HEADLESS_BIN)",
    )
    ap.add_argument("--bpm", type=float, default=128.0)
    ap.add_argument("--bars", type=float, default=4.0)
    ap.add_argument("--start-sec", type=float, default=0.0, help="Start offset into target WAV")
    ap.add_argument("--notes", default=None, help="Comma-separated MIDI notes (e.g. 48,55,60)")
    ap.add_argument("--midi-json", default=None, help="MIDI note events JSON file")
    ap.add_argument("--pop", type=int, default=24, help="Candidates per generation (default: 24)")
    ap.add_argument("--gens", type=int, default=2, help="Evolutionary generations (default: 2)")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--auto-lufs", action="store_true", help="Match output trim dB to target RMS")
    ap.add_argument(
        "--attack-gate-ms",
        type=float,
        default=0.0,
        help="Enable 2-Pass De-FX optimizer: Pass 1 matches 0..N ms dry-core attack (e.g. 60); Pass 2 fits wet tail locking dry core +-15%%",
    )
    ap.add_argument("--use-clap", action="store_true", help="Blend optional laion_clap audio embedding similarity into scores")
    ap.add_argument("--push-live", action="store_true", help="Push winning patch to a live plugin via synth-ipc-ctl")
    ap.add_argument("--instance", default=None, help="Target IPC instance ID for --push-live")
    ap.add_argument("--registry", default=None, help="IPC registry JSON path for --push-live (default: $SYNTH_IPC_REGISTRY)")
    ap.add_argument("--seed-rng", type=int, default=42)
    args = ap.parse_args(argv)

    headless_bin = get_headless_bin(args.headless_bin, is_fx=bool(args.audio_in))
    seed_path = Path(args.seed).expanduser().resolve()
    target_path = Path(args.target).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()

    base_patch = json.loads(seed_path.read_text(encoding="utf-8"))
    dur_sec = args.bars * 4.0 * 60.0 / max(20.0, args.bpm)
    target_audio = load_stereo_48k(target_path, start_sec=args.start_sec, dur_sec=dur_sec)
    target_feat = extract_fast_features(target_audio)
    clap_scorer = _OptionalClapScorer(target_audio) if args.use_clap else None

    rng = random.Random(args.seed_rng)
    best_score = -1.0
    best_patch = copy.deepcopy(base_patch)
    best_metrics: dict[str, Any] = {}
    baseline_score = 0.0
    total_evals = 0
    two_pass_report: dict[str, Any] | None = None
    gate_ms = max(0.0, float(args.attack_gate_ms or 0.0))

    with tempfile.TemporaryDirectory(prefix="synth_opt_") as td:
        tmpdir = Path(td)
        if gate_ms > 0.0:
            # 2-PASS ATTACK-GATED DE-FX OPTIMIZATION
            att_target_audio, tail_target_audio = slice_onset_attack_and_tail(target_audio, 48000, attack_gate_ms=gate_ms)
            att_target_feat = extract_fast_features(att_target_audio)
            if att_target_feat.get("silent"):
                att_target_feat = target_feat
            tail_target_feat = extract_fast_features(tail_target_audio)
            if tail_target_feat.get("silent"):
                tail_target_feat = target_feat

            p1_gens = max(1, (args.gens + 1) // 2)
            p2_gens = max(1, args.gens - p1_gens) if args.gens >= 2 else 1

            p1_best_sc = -1.0
            p1_best_patch = copy.deepcopy(base_patch)
            elites_p1: list[tuple[float, dict[str, Any]]] = []
            for gen in range(p1_gens):
                sigma_scale = 1.0 if gen == 0 else max(0.4, 0.72 ** gen)
                cands = [copy.deepcopy(p1_best_patch)]
                parents = [p for _, p in elites_p1[:4]] or [p1_best_patch]
                for k in range(max(0, args.pop - 1)):
                    cands.append(mutate_patch(parents[k % len(parents)], args.role, rng, scale=sigma_scale, mode="dry_core"))
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = [
                        pool.submit(
                            render_and_score_one,
                            10000 + gen * 1000 + i,
                            c,
                            tmpdir,
                            att_target_feat,
                            args.role,
                            args.bpm,
                            args.bars,
                            args.notes,
                            args.midi_json,
                            args.audio_in,
                            headless_bin=headless_bin,
                            dry_core=True,
                            attack_gate_ms=gate_ms,
                        )
                        for i, c in enumerate(cands)
                    ]
                    p1_res = [f.result() for f in concurrent.futures.as_completed(futs)]
                total_evals += len(p1_res)
                if gen == 0:
                    for sc, idx, _, _, _ in p1_res:
                        if idx == 10000:
                            baseline_score = sc
                            break
                p1_res.sort(key=lambda x: x[0], reverse=True)
                elites_p1 = [(sc, p) for sc, _, p, _, _ in p1_res[:6]]
                if p1_res[0][0] > p1_best_sc:
                    p1_best_sc = p1_res[0][0]
                    p1_best_patch = copy.deepcopy(p1_res[0][2])

            core_anchors = {
                pname: float((p1_best_patch.get("settings") or {}).get(pname, 0.5 * (lo + hi)))
                for pname, lo, hi, _, _ in ROLE_PARAM_SPACES.get(args.role, ROLE_PARAM_SPACES["chords"])
                if pname not in WET_FX_PARAM_NAMES
            }

            best_patch = copy.deepcopy(p1_best_patch)
            elites_p2: list[tuple[float, dict[str, Any]]] = []
            for gen in range(p2_gens):
                sigma_scale = 0.9 if gen == 0 else max(0.35, 0.70 ** gen)
                cands = [copy.deepcopy(best_patch)]
                parents = [p for _, p in elites_p2[:4]] or [best_patch]
                for k in range(max(0, args.pop - 1)):
                    cands.append(
                        mutate_patch(
                            parents[k % len(parents)],
                            args.role,
                            rng,
                            scale=sigma_scale,
                            mode="wet_tail",
                            core_anchors=core_anchors,
                            core_constrain_pct=0.15,
                        )
                    )
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = [
                        pool.submit(
                            render_and_score_one,
                            20000 + gen * 1000 + i,
                            c,
                            tmpdir,
                            target_feat,
                            args.role,
                            args.bpm,
                            args.bars,
                            args.notes,
                            args.midi_json,
                            args.audio_in,
                            headless_bin=headless_bin,
                            dry_core=False,
                            attack_gate_ms=gate_ms,
                            tail_target_feat=tail_target_feat,
                            clap_scorer=clap_scorer,
                        )
                        for i, c in enumerate(cands)
                    ]
                    p2_res = [f.result() for f in concurrent.futures.as_completed(futs)]
                total_evals += len(p2_res)
                p2_res.sort(key=lambda x: x[0], reverse=True)
                elites_p2 = [(sc, p) for sc, _, p, _, _ in p2_res[:6]]
                if p2_res[0][0] > best_score:
                    best_score = p2_res[0][0]
                    best_patch = copy.deepcopy(p2_res[0][2])
                    best_metrics = p2_res[0][3]
                    best_wav = p2_res[0][4]
                    if args.auto_lufs and best_wav.is_file():
                        cand_feat = extract_fast_features(load_stereo_48k(best_wav))
                        if not cand_feat.get("silent"):
                            delta_db = target_feat["rms_db"] - cand_feat["rms_db"]
                            cur_trim = float(best_patch.get("settings", {}).get("nova_output_trim_db", 0.0))
                            best_patch["settings"]["nova_output_trim_db"] = round(max(-18.0, min(10.0, cur_trim + delta_db)), 2)

            two_pass_report = {
                "enabled": True,
                "attack_gate_ms": gate_ms,
                "dry_core_mode": "native_flag" if _headless_supports_dry_core(headless_bin) else "python_bypass_fallback",
                "core_constrain_pct": 0.15,
                "pass1_dry_attack_score": round(p1_best_sc, 3),
                "pass2_wet_tail_score": round(best_score, 3),
            }
        else:
            elites: list[tuple[float, dict[str, Any]]] = []
            for gen in range(args.gens):
                candidates: list[dict[str, Any]] = []
                sigma_scale = 1.0 if gen == 0 else max(0.35, 0.72 ** gen)
                if gen == 0:
                    candidates.append(copy.deepcopy(base_patch))
                    for _ in range(args.pop - 1):
                        candidates.append(mutate_patch(base_patch, args.role, rng, scale=sigma_scale))
                else:
                    top_parents = [p for _, p in elites[:4]] or [best_patch]
                    candidates.append(copy.deepcopy(best_patch))
                    for k in range(args.pop - 1):
                        parent = top_parents[k % len(top_parents)]
                        candidates.append(mutate_patch(parent, args.role, rng, scale=sigma_scale))

                gen_results: list[tuple[float, int, dict[str, Any], dict[str, float], Path]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = [
                        pool.submit(
                            render_and_score_one,
                            gen * 1000 + i,
                            cand,
                            tmpdir,
                            target_feat,
                            args.role,
                            args.bpm,
                            args.bars,
                            args.notes,
                            args.midi_json,
                            args.audio_in,
                            headless_bin=headless_bin,
                            clap_scorer=clap_scorer,
                        )
                        for i, cand in enumerate(candidates)
                    ]
                    for f in concurrent.futures.as_completed(futs):
                        gen_results.append(f.result())

                total_evals += len(gen_results)
                if gen == 0:
                    for sc, idx, _, _, _ in gen_results:
                        if idx == 0:
                            baseline_score = sc
                            break

                gen_results.sort(key=lambda x: x[0], reverse=True)
                elites = [(sc, p) for sc, _, p, _, _ in gen_results[:6]]
                if gen_results[0][0] > best_score:
                    best_score = gen_results[0][0]
                    best_patch = copy.deepcopy(gen_results[0][2])
                    best_metrics = gen_results[0][3]
                    best_wav = gen_results[0][4]
                    if args.auto_lufs and best_wav.is_file():
                        cand_feat = extract_fast_features(load_stereo_48k(best_wav))
                        if not cand_feat.get("silent"):
                            delta_db = target_feat["rms_db"] - cand_feat["rms_db"]
                            cur_trim = float(best_patch.get("settings", {}).get("nova_output_trim_db", 0.0))
                            best_patch["settings"]["nova_output_trim_db"] = round(max(-18.0, min(10.0, cur_trim + delta_db)), 2)

    normalize_evolved_metadata(best_patch, args.role, out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(best_patch, indent=2), encoding="utf-8")

    pushed = False
    if args.push_live:
        try:
            from synth_dsp_cli.ipc_ctl import resolve_targets, send_cmd

            targets = resolve_targets(args.instance, False, registry_path=args.registry)
            if targets:
                res = send_cmd(targets[0]["socket"], {"cmd": "load_patch", "path": str(out_path)}, timeout=4.0)
                pushed = bool(res.get("ok"))
        except BaseException:
            pushed = False

    elapsed = time.perf_counter() - t0
    out_obj: dict[str, Any] = {
        "ok": True,
        "role": args.role,
        "evaluations": total_evals,
        "elapsed_sec": round(elapsed, 3),
        "baseline_score": round(baseline_score, 3),
        "best_score": round(best_score, 3),
        "gain": round(best_score - baseline_score, 3),
        "metrics": best_metrics,
        "out_patch": str(out_path),
        "pushed_live": pushed,
    }
    if two_pass_report is not None:
        out_obj["two_pass_defx"] = two_pass_report
    print(json.dumps(out_obj, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
