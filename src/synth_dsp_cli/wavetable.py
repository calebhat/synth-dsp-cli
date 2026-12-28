#!/usr/bin/env python3
"""Pitch-synchronous audio-to-2048-sample Vital wavetable resynthesizer (`synth-wavetable`).

Converts mono or stereo audio recordings (WAV/FLAC/AIFF/OGG) into normalized,
DC-removed, coherently phase-aligned multi-frame 2048-sample `.vitaltable` JSON
wavetables compatible with Vital and Vital-format synthesizers.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import soundfile as sf  # type: ignore[import-not-found]
except ImportError:
    sf = None  # type: ignore[assignment]

FRAME_SIZE = 2048
MAX_POSITION = 256
DEFAULT_AUTHOR = "synth-dsp-cli"


def get_default_out_dir() -> Path:
    """Resolve default output directory from SYNTH_WAVETABLE_DIR or current working directory."""
    env = os.environ.get("SYNTH_WAVETABLE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.cwd()


def load_mono_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load audio file as float64 mono signal and integer sample rate."""
    if sf is not None:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        mono = np.mean(data, axis=1).astype(np.float64)
        return mono, int(sr)

    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        arr = v.astype(np.float64) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width without soundfile: {sw}")

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr, int(sr)


def estimate_f0_autocorr(frame: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 900.0) -> float:
    """Estimate local fundamental frequency (Hz) via FFT autocorrelation with parabolic peak interpolation."""
    n = len(frame)
    win = frame * np.hanning(n)
    win = win - np.mean(win)
    energy = float(np.dot(win, win))
    if energy < 1e-9:
        return 130.81  # C3 fallback
    fft_size = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(win, n=fft_size)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_size)[:n]
    lag_min = max(4, int(sr / fmax))
    lag_max = min(n // 2, int(sr / fmin))
    if lag_max <= lag_min:
        return 130.81
    region = ac[lag_min:lag_max]
    peak_idx = int(np.argmax(region))
    if region[peak_idx] <= 0.15 * ac[0]:
        return 130.81
    lag = float(lag_min + peak_idx)
    if 0 < peak_idx < len(region) - 1:
        y0, y1, y2 = region[peak_idx - 1], region[peak_idx], region[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom
    return float(sr / max(1.0, lag))


def extract_cycle_2048(
    audio: np.ndarray,
    center_idx: int,
    period_samples: float,
    harmonic_align: bool = True,
) -> np.ndarray:
    """Resample 1 pitch period centered at center_idx into 2048 samples with coherent harmonic phase alignment."""
    p = max(16.0, float(period_samples))
    start = center_idx - 0.5 * p
    start = max(0.0, min(float(len(audio) - p - 2), start))

    xs = start + (np.arange(FRAME_SIZE, dtype=np.float64) / FRAME_SIZE) * p
    x0 = np.floor(xs).astype(np.int64)
    frac = xs - x0
    x1 = np.minimum(x0 + 1, len(audio) - 1)
    cycle = (1.0 - frac) * audio[x0] + frac * audio[x1]

    # Remove DC
    cycle = cycle - np.mean(cycle)

    # Strict DC zeroing + 256-harmonic bandlimit for crisp, alias-free wavetable frames
    spec = np.fft.rfft(cycle)
    spec[0] = 0.0
    spec[256:] = 0.0

    if harmonic_align:
        # Align fundamental phase to -pi/2 while rotating all harmonics coherently so timbre stays authentic
        mag = np.abs(spec)
        if mag[1] > 1e-9:
            fund_phase = float(np.angle(spec[1]))
            k = np.arange(len(spec), dtype=np.float64)
            shift = np.exp(-1j * k * (fund_phase + math.pi * 0.5))
            spec = spec * shift

    out = np.fft.irfft(spec, n=FRAME_SIZE).real
    peak = float(np.max(np.abs(out)))
    if peak > 1e-7:
        out = out / peak
    return out.astype(np.float32)


def resynthesize_wavetable(
    wav_path: Path,
    name: str,
    num_frames: int = 32,
    fmin: float = 75.0,
    fmax: float = 880.0,
    author: str = DEFAULT_AUTHOR,
    harmonic_align: bool = True,
) -> dict[str, Any]:
    """Convert an audio file into a Vital-format `.vitaltable` dictionary (plus `_meta` summary)."""
    mono, sr = load_mono_audio(wav_path)
    if len(mono) < FRAME_SIZE:
        raise ValueError(f"Audio too short ({len(mono)} samples < {FRAME_SIZE}): {wav_path}")
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    # Compute short-time RMS envelope to select voiced/pitched regions and skip silence
    hop = max(256, sr // 100)
    win_len = max(FRAME_SIZE, int(sr * 0.045))
    n_hops = max(1, (len(mono) - win_len) // hop)
    energies = np.zeros(n_hops, dtype=np.float64)
    for i in range(n_hops):
        seg = mono[i * hop : i * hop + win_len]
        energies[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    thresh = max(float(np.percentile(energies, 60)) * 0.35, float(np.max(energies)) * 0.12)
    active_hops = np.where(energies >= thresh)[0]
    if len(active_hops) < num_frames:
        active_hops = np.arange(n_hops)

    pick_indices = np.linspace(0, len(active_hops) - 1, num_frames)
    positions = np.linspace(0, MAX_POSITION, num_frames)

    keyframes: list[dict[str, Any]] = []
    f0_log: list[float] = []
    for pi, pos in zip(pick_indices, positions):
        hop_i = int(active_hops[int(round(pi))])
        center = hop_i * hop + win_len // 2
        seg_start = max(0, center - win_len // 2)
        seg = mono[seg_start : seg_start + win_len]
        f0 = estimate_f0_autocorr(seg, sr, fmin=fmin, fmax=fmax)
        f0_log.append(f0)
        period = sr / f0
        frame = extract_cycle_2048(mono, center, period, harmonic_align=harmonic_align)
        b64 = base64.b64encode(frame.astype("<f4").tobytes()).decode("ascii")
        keyframes.append({
            "position": int(round(pos)),
            "wave_data": b64,
        })

    if len(keyframes) == 1:
        keyframes[0]["position"] = 0
    elif keyframes:
        keyframes[0]["position"] = 0
        keyframes[-1]["position"] = MAX_POSITION

    return {
        "author": author,
        "full_normalize": True,
        "groups": [
            {
                "components": [
                    {
                        "interpolation": 1,
                        "interpolation_style": 1,
                        "keyframes": keyframes,
                        "type": "Wave Source",
                    }
                ]
            }
        ],
        "name": name,
        "remove_all_dc": True,
        "version": "1.5.5",
        "_meta": {
            "source_audio": str(wav_path),
            "sample_rate": sr,
            "frames": len(keyframes),
            "median_f0_hz": round(float(np.median(f0_log)), 2) if f0_log else 0.0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert audio WAV/FLAC files into 2048-sample Vital-compatible .vitaltable wavetables."
    )
    ap.add_argument("input", help="Input mono or stereo audio file (WAV/FLAC/AIFF/OGG)")
    ap.add_argument("-o", "--output", default=None, help="Output .vitaltable file path")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory when -o/--output is omitted (default: $SYNTH_WAVETABLE_DIR or current directory)",
    )
    ap.add_argument("--name", default=None, help="Wavetable display name (default: input filename stem)")
    ap.add_argument("--author", default=DEFAULT_AUTHOR, help=f"Author metadata field (default: {DEFAULT_AUTHOR})")
    ap.add_argument("--frames", type=int, default=32, help="Number of wavetable frames (default: 32)")
    ap.add_argument("--fmin", type=float, default=75.0, help="Min F0 Hz for pitch-synchronous slicing (default: 75.0)")
    ap.add_argument("--fmax", type=float, default=880.0, help="Max F0 Hz for pitch-synchronous slicing (default: 880.0)")
    ap.add_argument(
        "--no-harmonic-align",
        action="store_true",
        help="Disable coherent fundamental phase alignment",
    )
    ap.add_argument(
        "--embed-patch",
        default=None,
        help="Optional Vital-format JSON synth patch to embed the generated wavetable into",
    )
    ap.add_argument("--osc", type=int, default=1, choices=[1, 2, 3], help="Oscillator slot (1-3) for --embed-patch")
    args = ap.parse_args(argv)

    inp = Path(args.input).expanduser().resolve()
    if not inp.is_file():
        ap.error(f"Input audio file not found: {inp}")

    wt_name = args.name or inp.stem
    wt = resynthesize_wavetable(
        inp,
        wt_name,
        num_frames=args.frames,
        fmin=args.fmin,
        fmax=args.fmax,
        author=args.author,
        harmonic_align=not args.no_harmonic_align,
    )
    meta = wt.pop("_meta", {})

    if args.output:
        out_p = Path(args.output).expanduser().resolve()
    else:
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else get_default_out_dir()
        out_p = out_dir / f"{wt_name.replace(' ', '_')}.vitaltable"

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(wt, separators=(",", ":")), encoding="utf-8")

    if args.embed_patch:
        pp = Path(args.embed_patch).expanduser().resolve()
        patch = json.loads(pp.read_text(encoding="utf-8"))
        wts = patch.setdefault("settings", {}).setdefault("wavetables", [])
        while len(wts) < 3:
            wts.append(wt)
        wts[args.osc - 1] = wt
        pp.write_text(json.dumps(patch, indent=2), encoding="utf-8")

    print(json.dumps({"ok": True, "name": wt_name, "path": str(out_p), **meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
