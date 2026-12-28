# synth-dsp-cli

A standalone Python audio DSP toolkit and CLI suite for synthesizer sound design, automated quality assurance, and low-latency local plugin control.

## Tools Included

| CLI Command | Module | Purpose |
| --- | --- | --- |
| `synth-wavetable` | `synth_dsp_cli.wavetable` | Pitch-synchronous audio-to-`.vitaltable` wavetable resynthesizer (2048-sample frames, DC-removed, phase-aligned, Vital-compatible JSON). |
| `synth-patch-opt` | `synth_dsp_cli.optimizer` | Multi-threaded evolutionary synthesizer patch optimizer matching a reference stem WAV across 6-band spectral balance, 32-bin log-frequency contour, temporal envelope, stereo width, crest factor, optional 2-pass attack-gated De-FX fitting, and optional CLAP similarity. |
| `synth-timbre-audit` | `synth_dsp_cli.timbre_audit` | 3-stage De-FX timbre QA & stereo phase auditor: dry-core bypass scoring, 4x FFT-interpolated True Peak & headroom checks, and `(L+R)*0.5` mono-collapse loss + stereo correlation + crest survival gates. Works on both raw WAVs and headless synth presets. |
| `synth-ipc-ctl` | `synth_dsp_cli.ipc_ctl` | Lightweight local `AF_UNIX` JSON-lines IPC client for live synth plugin instances registered in a JSON registry file (parameter control, A/B/C snapshots, mod matrix, sample slicing, and parallel `<2 ms` broadcast). |

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
# Development & tests
pip install -e ".[dev]"

# Optional CLAP audio embedding similarity for synth-patch-opt
pip install -e ".[clap]"
```

System requirement for `soundfile`: `libsndfile` (e.g. `apt install libsndfile1` on Ubuntu/Debian or `brew install libsndfile` on macOS).

## Environment Variables

All external paths and binaries are configurable via CLI flags or environment variables:

| Environment Variable | Default | Used By | Description |
| --- | --- | --- | --- |
| `SYNTH_WAVETABLE_DIR` | current working directory | `synth-wavetable` | Default output directory when `-o/--output` is omitted. |
| `SYNTH_HEADLESS_BIN` | `synth-headless` | `synth-patch-opt`, `synth-timbre-audit` | Path to a Vital-compatible headless synth CLI renderer. |
| `SYNTH_FX_HEADLESS_BIN` | falls back to `SYNTH_HEADLESS_BIN` | `synth-patch-opt`, `synth-timbre-audit` | Path to a headless audio-FX renderer for `--audio-in` / FX presets. |
| `SYNTH_IPC_REGISTRY` | `/tmp/synth-ipc-instances.json` | `synth-ipc-ctl`, `synth-patch-opt` | JSON registry file listing active plugin instances and their `AF_UNIX` socket paths. |
| `SYNTH_SESSION_CONTEXT` | *(unset)* | `synth-ipc-ctl` | Optional path to a JSON file updated when running `synth-ipc-ctl section`. |

---

## Usage Examples

### 1. `synth-wavetable` — Audio to Vital `.vitaltable`

Converts any mono or stereo WAV/FLAC recording into a normalized, DC-removed, phase-aligned multi-frame `.vitaltable` file compatible with [Vital](https://vital.audio/) and any Vital-format synthesizer:

- Skips silence automatically using a short-time RMS energy gate.
- Tracks local fundamental frequency (`F0`) via FFT autocorrelation with parabolic peak interpolation.
- Extracts single pitch cycles resampled to `2048` samples, caps harmonics at 256 bins for alias-free brightness, removes DC (`bin 0`), and coherently phase-aligns all harmonics to the fundamental (`-pi/2`) to preserve timbre while eliminating inter-frame phase cancellation.
- Encodes frames as little-endian float32 base64 keyframes across positions `0..256` inside a standard Vital `Wave Source` JSON schema (`version: "1.5.5"`).

```bash
# Convert a vocal or instrument recording to a 32-frame .vitaltable
synth-wavetable recording.wav -o VocalFormant.vitaltable --name "Vocal Formant" --frames 32 --fmin 80 --fmax 700

# Embed the generated wavetable directly into oscillator 1 of a Vital-format JSON patch
synth-wavetable bass_growl.wav -o BassGrowl.vitaltable --fmin 42 --fmax 320 --embed-patch seed.vital --osc 1
```

### 2. `synth-patch-opt` — Evolutionary Patch Optimizer

Mutates Vital-compatible JSON synth patches across role-targeted parameter spaces (`bass`, `chords`, `pad`, `lead`, `pluck`, `synth`, `fx`, `vocal`), renders candidates in parallel with a headless renderer, and scores them against a target reference WAV:

- **6-band spectral MAE**: Sub (20–60 Hz), Bass (60–200 Hz), Low-Mid (200–500 Hz), Mid (500–2000 Hz), High-Mid (2–6 kHz), Air (6–16 kHz) with role-aware weights.
- **32-bin log-frequency spectral contour** cosine similarity (30 Hz – 16 kHz).
- **Temporal RMS envelope** cosine similarity (rewards groove/pump matching).
- **Stereo M/S width** and **crest factor** matching.
- **Optional 2-Pass Attack-Gated De-FX mode (`--attack-gate-ms 60`)**: Pass 1 optimizes the dry oscillator/filter core on `0..60 ms` post-onset attacks; Pass 2 fits the `60..600 ms` wet tail & stereo image while constraining the dry core within `±15%` and penalizing `>2.5 dB` mono-collapse loss.
- **Optional CLAP scoring (`--use-clap`)**: Blends `laion_clap` audio embedding similarity when `laion-clap` is installed.

```bash
export SYNTH_HEADLESS_BIN=/path/to/synth-headless

synth-patch-opt \
  --seed seed.vital \
  --target reference_chords.wav \
  --out evolved_chords.vital \
  --role chords \
  --bpm 128 --bars 4 \
  --pop 24 --gens 3 \
  --attack-gate-ms 60 \
  --auto-lufs
```

### 3. `synth-timbre-audit` — 3-Stage De-FX & Mono-Collapse Auditor

Runs objective mastering and timbre QA gates:

- **Stage 1 (Dry-Core Bypass QA)**: Measures dry-core RMS, 3–6 kHz narrowband harshness spikes, harmonic richness, and attack rise time (`10% -> 90%`). Flags `fx_carried` patches whose dry core collapses without reverb/wash.
- **Stage 2 (True Peak & Role Invariants)**: 4x FFT-interpolated True Peak (`<= 0.05 dBTP`), zero digital clip samples, and bass HPF invariant (`<= 35 Hz`).
- **Stage 3 (Mono-Collapse & Phase Survival)**: `(L+R)*0.5` mono-collapse loss `<= 2.5 dB` above 200 Hz, stereo phase correlation `>= +0.25` above 200 Hz, `<120 Hz` sub-mono lock (`corr >= 0.99`, `width <= 0.05`) on bass roles, and dry-to-wet crest factor survival.

```bash
# Audit any stereo WAV directly (no headless synth binary needed)
synth-timbre-audit --wav render.wav --role "Supersaw"

# Compare wet and dry WAV renders directly
synth-timbre-audit --wav wet.wav --dry-wav dry.wav --role "Bass / Sub" --strict

# Audit a folder of headless synth presets in parallel
SYNTH_HEADLESS_BIN=/path/to/synth-headless synth-timbre-audit --dir ./presets --workers 6 --strict
```

### 4. `synth-ipc-ctl` — Local `AF_UNIX` Synth IPC Controller

Controls live synthesizer plugin instances over newline-delimited JSON on local `AF_UNIX` stream sockets, discovered via `SYNTH_IPC_REGISTRY` (default `/tmp/synth-ipc-instances.json`).

Registry JSON schema:

```json
{
  "instances": {
    "inst-1": {
      "id": "inst-1",
      "pid": 12345,
      "socket": "/tmp/synth-inst-1.sock",
      "type": "synth",
      "track": "Chords",
      "preset_name": "Wide Saw",
      "role": "chords",
      "created_at": 1700000000.0,
      "updated_at": 1700000001.0
    }
  }
}
```

Commands:

```bash
# List live registered instances (automatically filters dead PIDs / missing sockets)
synth-ipc-ctl list

# Ping or inspect an instance
synth-ipc-ctl -i inst-1 ping
synth-ipc-ctl --track "Chords" info

# Live parameter & mod-matrix updates
synth-ipc-ctl --track "Chords" set-params filter_1_cutoff=92.5 reverb_dry_wet=0.22
synth-ipc-ctl -i inst-1 set-modulations '[{"source":"lfo_1","destination":"filter_1_cutoff","amount":0.35}]' --clear

# A/B/C snapshots & parallel all-track section switches (verse->A, build->C, drop->B)
synth-ipc-ctl --all snapshot-save A
synth-ipc-ctl section drop

# Sample slicing (equal/auto/grid/transient/vowels)
synth-ipc-ctl -i inst-1 load-sample vocal_take.wav --chop vowels --slices 16 --root 36

# Send an arbitrary raw JSON IPC command
synth-ipc-ctl -i inst-1 raw '{"cmd":"ping"}'
```

## Running Tests

```bash
pytest -v
```

## Disclaimer

This is an independent open-source project and is not affiliated with, sponsored by, or endorsed by Vital Audio. References to Vital and `.vitaltable` describe file-format compatibility only; all trademarks are the property of their respective owners.

## License

MIT License — see [LICENSE](LICENSE).

---

## Part of the NOVA Open-Source Suite

This repository is part of the modular [**NOVA Open-Source Suite**](https://github.com/calebhat/nova-suite) — [browse all `nova-suite` repositories on GitHub](https://github.com/calebhat?tab=repositories&q=topic:nova-suite).
