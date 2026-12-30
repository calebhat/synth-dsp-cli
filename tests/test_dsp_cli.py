"""Unit and integration tests for synth-dsp-cli."""

from __future__ import annotations

import base64
import json
import math
import os
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from synth_dsp_cli import ipc_ctl, optimizer, timbre_audit, wavetable


def _make_saw(freq_hz: float, sr: int = 48000, dur_sec: float = 0.6, amp: float = 0.6) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float64) / sr
    # Band-limited additive sawtooth up to 24 harmonics
    sig = np.zeros_like(t)
    for k in range(1, 25):
        if freq_hz * k >= sr * 0.45:
            break
        sig += ((-1.0) ** (k + 1)) * np.sin(2.0 * np.pi * freq_hz * k * t) / k
    sig = sig / max(float(np.max(np.abs(sig))), 1e-9) * amp
    return sig.astype(np.float32)


def _make_sine(freq_hz: float, sr: int = 48000, dur_sec: float = 0.6, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * dur_sec), dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Wavetable resynthesis (.vitaltable)
# ---------------------------------------------------------------------------


def test_estimate_f0_autocorr_tracks_synthetic_saw() -> None:
    sr = 48000
    saw = _make_saw(220.0, sr=sr, dur_sec=0.1).astype(np.float64)
    f0 = wavetable.estimate_f0_autocorr(saw[:2400], sr=sr, fmin=80.0, fmax=600.0)
    assert abs(f0 - 220.0) < 2.0


def test_wavetable_end_to_end_schema_and_frames(tmp_path: Path) -> None:
    sr = 48000
    # Add a deliberate DC offset to confirm DC removal works
    saw = _make_saw(220.0, sr=sr, dur_sec=0.5, amp=0.5) + 0.15
    wav_path = tmp_path / "saw_220.wav"
    sf.write(str(wav_path), saw, sr)

    out_path = tmp_path / "Saw220.vitaltable"
    patch_path = tmp_path / "seed.vital"
    patch_path.write_text(json.dumps({"preset_name": "Seed", "settings": {}}), encoding="utf-8")

    rc = wavetable.main(
        [
            str(wav_path),
            "-o",
            str(out_path),
            "--name",
            "Saw 220",
            "--frames",
            "16",
            "--fmin",
            "100",
            "--fmax",
            "500",
            "--embed-patch",
            str(patch_path),
            "--osc",
            "2",
        ]
    )
    assert rc == 0
    assert out_path.is_file()

    wt = json.loads(out_path.read_text(encoding="utf-8"))
    assert wt["name"] == "Saw 220"
    assert wt["version"] == "1.5.5"
    assert wt["full_normalize"] is True
    assert wt["remove_all_dc"] is True
    assert "_meta" not in wt

    comp = wt["groups"][0]["components"][0]
    assert comp["type"] == "Wave Source"
    keyframes = comp["keyframes"]
    assert len(keyframes) == 16
    assert keyframes[0]["position"] == 0
    assert keyframes[-1]["position"] == 256

    for kf in keyframes:
        raw = base64.b64decode(kf["wave_data"])
        samples = np.frombuffer(raw, dtype="<f4")
        assert len(samples) == wavetable.FRAME_SIZE
        # Verify DC removed and normalized to unity peak
        assert abs(float(np.mean(samples))) < 1e-4
        assert abs(float(np.max(np.abs(samples))) - 1.0) < 1e-3

    # Verify --embed-patch placed wavetable in Osc 2 (index 1)
    embedded = json.loads(patch_path.read_text(encoding="utf-8"))
    assert len(embedded["settings"]["wavetables"]) == 3
    assert embedded["settings"]["wavetables"][1]["name"] == "Saw 220"


# ---------------------------------------------------------------------------
# 2. Timbre Audit: Mono-Collapse, Stereo Phase, 4x True Peak, Dry-Core Bypass
# ---------------------------------------------------------------------------


def test_mono_collapse_in_phase_vs_inverted_phase() -> None:
    sr = 48000
    tone = _make_saw(440.0, sr=sr, dur_sec=0.5, amp=0.45)

    in_phase = np.column_stack([tone, tone])
    inv_phase = np.column_stack([tone, -tone])

    m_in = timbre_audit.compute_stereo_timbre_metrics(in_phase, sr=sr)
    m_inv = timbre_audit.compute_stereo_timbre_metrics(inv_phase, sr=sr)

    assert m_in["mono_collapse_loss_db"] < 0.05
    assert m_in["hi_phase_corr_200hz"] > 0.99
    assert m_in["true_peak_dbfs"] < 0.0

    assert m_inv["mono_collapse_loss_db"] > 20.0
    assert m_inv["hi_phase_corr_200hz"] < -0.99

    gate_in = timbre_audit.evaluate_timbre_gates(m_in, m_in, role="Supersaw")
    gate_inv = timbre_audit.evaluate_timbre_gates(m_inv, m_inv, role="Supersaw")
    assert gate_in["passed"] is True
    assert gate_in["mono_collapse_ok"] is True
    assert gate_in["hi_phase_ok"] is True

    assert gate_inv["passed"] is False
    assert gate_inv["mono_collapse_ok"] is False
    assert gate_inv["hi_phase_ok"] is False


def test_true_peak_4x_oversampling_detects_intersample_peak() -> None:
    sr = 48000
    n = sr // 2
    t = np.arange(n, dtype=np.float64) / sr
    # Quarter-sample-rate sine shifted by pi/4: sample peaks are 0.95 * cos(pi/4) ~= 0.672 (-3.45 dBFS),
    # while the continuous true peak is 0.95 (-0.45 dBTP).
    sig = 0.95 * np.sin(2.0 * np.pi * (sr / 4.0) * t + math.pi / 4.0)
    stereo = np.column_stack([sig, sig])

    metrics = timbre_audit.compute_stereo_timbre_metrics(stereo, sr=sr)
    assert metrics["sample_peak_dbfs"] < -3.0
    assert metrics["true_peak_dbfs"] > -0.6
    assert metrics["true_peak_dbfs"] - metrics["sample_peak_dbfs"] > 2.5

    # Loud inter-sample peak (> 0 dBTP) should fail the True-Peak gate even with 0 sample clips
    hot = stereo * 1.15  # sample peaks ~= 0.77 (< 0.999), true peak ~= 1.09 (+0.77 dBTP)
    hot_m = timbre_audit.compute_stereo_timbre_metrics(hot, sr=sr)
    assert hot_m["clip_samples"] == 0
    assert hot_m["true_peak_dbfs"] > 0.5
    gate = timbre_audit.evaluate_timbre_gates(hot_m, hot_m, role="Lead")
    assert gate["true_peak_ok"] is False
    assert gate["passed"] is False


def test_bass_sub120_mono_gate_and_wav_cli(tmp_path: Path) -> None:
    sr = 48000
    sub = _make_sine(60.0, sr=sr, dur_sec=0.5, amp=0.5)
    mono_bass = np.column_stack([sub, sub])
    wide_bass = np.column_stack([sub, -sub])

    m_ok = timbre_audit.compute_stereo_timbre_metrics(mono_bass, sr=sr)
    m_bad = timbre_audit.compute_stereo_timbre_metrics(wide_bass, sr=sr)
    assert timbre_audit.evaluate_timbre_gates(m_ok, m_ok, role="Bass / Sub")["sub_mono_ok"] is True
    assert timbre_audit.evaluate_timbre_gates(m_bad, m_bad, role="Bass / Sub")["sub_mono_ok"] is False

    # Test direct --wav CLI mode
    wav_p = tmp_path / "bass_ok.wav"
    sf.write(str(wav_p), mono_bass, sr)
    report_p = tmp_path / "audit.json"
    rc = timbre_audit.main(["--wav", str(wav_p), "--role", "Bass / Sub", "--out", str(report_p), "--strict"])
    assert rc == 0
    rep = json.loads(report_p.read_text(encoding="utf-8"))
    assert rep["all_passed"] is True
    assert rep["audited_count"] == 1


def test_make_dry_core_patch_zeros_spatial_fx() -> None:
    patch = {
        "preset_name": "Wash Pad",
        "settings": {
            "osc_1_level": 0.8,
            "filter_1_cutoff": 85.0,
            "reverb_on": 1.0,
            "reverb_dry_wet": 0.45,
            "delay_dry_wet": 0.3,
            "chorus_dry_wet": 0.4,
            "nova_pump_depth": 0.6,
        },
    }
    dry = timbre_audit.make_dry_core_patch(patch)
    assert dry["settings"]["osc_1_level"] == 0.8
    assert dry["settings"]["filter_1_cutoff"] == 85.0
    assert dry["settings"]["reverb_on"] == 0.0
    assert dry["settings"]["reverb_dry_wet"] == 0.0
    assert dry["settings"]["delay_dry_wet"] == 0.0
    assert dry["settings"]["chorus_dry_wet"] == 0.0
    assert dry["settings"]["nova_pump_depth"] == 0.0
    # Original must remain untouched
    assert patch["settings"]["reverb_dry_wet"] == 0.45


# ---------------------------------------------------------------------------
# 3. Optimizer: Spectral Distance Scoring & Evolutionary Patch Mutation
# ---------------------------------------------------------------------------


def test_spectral_scoring_prefers_matching_timbre() -> None:
    sr = 48000
    saw_a = _make_saw(220.0, sr=sr, dur_sec=0.8, amp=0.5)
    saw_b = _make_saw(220.0, sr=sr, dur_sec=0.8, amp=0.45)
    sub_sine = _make_sine(55.0, sr=sr, dur_sec=0.8, amp=0.5)

    target_feat = optimizer.extract_fast_features(np.column_stack([saw_a, saw_a]), sr=sr)
    match_feat = optimizer.extract_fast_features(np.column_stack([saw_b, saw_b]), sr=sr)
    mismatch_feat = optimizer.extract_fast_features(np.column_stack([sub_sine, sub_sine]), sr=sr)

    score_match, metrics_match = optimizer.score_candidate(target_feat, match_feat, role="chords")
    score_mismatch, metrics_mismatch = optimizer.score_candidate(target_feat, mismatch_feat, role="chords")

    assert score_match > 95.0
    assert metrics_match["band_mae_db"] < 0.5
    assert score_match > score_mismatch + 25.0
    assert metrics_mismatch["band_mae_db"] > 5.0


def test_mutate_patch_bounds_and_modes() -> None:
    base = {
        "preset_name": "Base",
        "settings": {
            "osc_1_unison_voices": 8.0,
            "osc_1_unison_detune": 2.5,
            "filter_1_cutoff": 80.0,
            "reverb_dry_wet": 0.25,
            "chorus_dry_wet": 0.20,
        },
    }
    rng = random.Random(123)

    # Full mutation stays within bounds and keeps integer params integral
    bounds = {p[0]: p for p in optimizer.ROLE_PARAM_SPACES["chords"]}
    for _ in range(25):
        cand = optimizer.mutate_patch(base, "chords", rng, scale=1.0, mode="full")
        for pname, val in cand["settings"].items():
            if pname in bounds:
                _, lo, hi, _, is_int = bounds[pname]
                assert lo <= val <= hi
                if is_int:
                    assert float(val).is_integer()

    # Dry-core mode must not touch wet FX parameters
    for _ in range(15):
        cand_dry = optimizer.mutate_patch(base, "chords", rng, scale=1.0, mode="dry_core")
        assert cand_dry["settings"]["reverb_dry_wet"] == 0.25
        assert cand_dry["settings"]["chorus_dry_wet"] == 0.20

    # Wet-tail mode constrains anchored core params near anchor
    anchors = {"osc_1_unison_detune": 2.5, "osc_1_unison_voices": 8.0}
    for _ in range(15):
        cand_wet = optimizer.mutate_patch(
            base,
            "chords",
            rng,
            scale=1.0,
            mode="wet_tail",
            core_anchors=anchors,
            core_constrain_pct=0.15,
        )
        assert abs(cand_wet["settings"]["osc_1_unison_detune"] - 2.5) <= 0.5


def test_optimizer_mono_collapse_and_onset_slicing() -> None:
    sr = 48000
    tone = _make_saw(330.0, sr=sr, dur_sec=0.8, amp=0.5)
    # Shape a percussive envelope (fast onset, exponential decay)
    env = np.exp(-np.linspace(0.0, 5.0, len(tone))).astype(np.float32)
    shaped = np.column_stack([tone * env, tone * env])
    att, tail = optimizer.slice_onset_attack_and_tail(shaped, sr=sr, attack_gate_ms=60.0, tail_end_ms=400.0)
    assert len(att) >= 256
    assert len(tail) >= 512
    assert float(np.sqrt(np.mean(att ** 2))) > float(np.sqrt(np.mean(tail ** 2)))

    inv = np.column_stack([tone, -tone])
    assert optimizer.compute_mono_collapse_loss_db(shaped, sr=sr) < 0.1
    assert optimizer.compute_mono_collapse_loss_db(inv, sr=sr) > 20.0


# ---------------------------------------------------------------------------
# 4. IPC Controller: Real AF_UNIX Socket Roundtrip & Parallel Broadcast
# ---------------------------------------------------------------------------


class _MockSynthUnixServer:
    """Minimal newline-delimited JSON AF_UNIX server simulating a live plugin instance."""

    def __init__(self, sock_path: Path, instance_id: str) -> None:
        self.sock_path = sock_path
        self.instance_id = instance_id
        self.received: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._sock.bind(str(sock_path))
        self._sock.listen(8)
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.decode("utf-8").splitlines()[0])
                self.received.append(req)
                reply: dict[str, Any] = {
                    "ok": True,
                    "id": self.instance_id,
                    "echo_cmd": req.get("cmd"),
                }
                if req.get("cmd") == "set_params":
                    reply["applied"] = req.get("params", {})
                elif req.get("cmd") == "snapshot_recall":
                    reply["slot"] = req.get("slot")
                conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))

    def close(self) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=1.0)
        if self.sock_path.exists():
            self.sock_path.unlink()


def test_ipc_unix_socket_roundtrip_and_broadcast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sock1 = tmp_path / "inst1.sock"
    sock2 = tmp_path / "inst2.sock"
    srv1 = _MockSynthUnixServer(sock1, "inst-chords")
    srv2 = _MockSynthUnixServer(sock2, "inst-bass")

    try:
        reg_path = tmp_path / "registry.json"
        now = time.time()
        reg_data = {
            "instances": {
                "inst-chords": {
                    "id": "inst-chords",
                    "pid": os.getpid(),
                    "socket": str(sock1),
                    "type": "synth",
                    "track": "Chords",
                    "preset_name": "Wide Saw",
                    "role": "chords",
                    "created_at": now - 10,
                    "updated_at": now,
                },
                "inst-bass": {
                    "id": "inst-bass",
                    "pid": os.getpid(),
                    "socket": str(sock2),
                    "type": "synth",
                    "track": "Bass",
                    "preset_name": "Sub Bass",
                    "role": "bass",
                    "created_at": now - 20,
                    "updated_at": now - 5,
                },
                "inst-stale": {
                    "id": "inst-stale",
                    "pid": 999999,
                    "socket": str(tmp_path / "missing.sock"),
                    "type": "synth",
                },
            }
        }
        reg_path.write_text(json.dumps(reg_data), encoding="utf-8")
        monkeypatch.setenv("SYNTH_IPC_REGISTRY", str(reg_path))

        # 1. list_instances filters out dead/stale entries
        live = ipc_ctl.list_instances()
        assert [e["id"] for e in live] == ["inst-chords", "inst-bass"]

        # 2. Direct send_cmd roundtrip
        pong = ipc_ctl.send_cmd(str(sock1), {"cmd": "ping"})
        assert pong == {"ok": True, "id": "inst-chords", "echo_cmd": "ping"}

        # 3. CLI track targeting + set-params
        rc = ipc_ctl.main(["--track", "Bass", "set-params", "filter_1_cutoff=72.5", "nova_sub_mono_hz=120"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True
        assert out["id"] == "inst-bass"
        assert out["applied"] == {"filter_1_cutoff": 72.5, "nova_sub_mono_hz": 120.0}

        # 4. Parallel section broadcast (drop -> Snapshot B) to both live instances
        ctx_path = tmp_path / "session.json"
        monkeypatch.setenv("SYNTH_SESSION_CONTEXT", str(ctx_path))
        rc_sec = ipc_ctl.main(["section", "drop"])
        assert rc_sec == 0
        sec_out = json.loads(capsys.readouterr().out)
        assert sec_out["ok"] is True
        assert sec_out["slot"] == "B"
        assert sec_out["broadcast_count"] == 2
        assert json.loads(ctx_path.read_text(encoding="utf-8"))["active_snapshot"] == "B"

        # 5. Arbitrary raw JSON command
        rc_raw = ipc_ctl.main(["-i", "inst-chords", "raw", '{"cmd":"custom_probe","val":7}'])
        assert rc_raw == 0
        raw_out = json.loads(capsys.readouterr().out)
        assert raw_out["echo_cmd"] == "custom_probe"
        assert any(m.get("cmd") == "custom_probe" and m.get("val") == 7 for m in srv1.received)

        # 6. sync_tracks_ipc with duplicate track names + host_source authority
        tracks_spec = [
            {"id": "t-chords-1", "name": "Chords", "type": "instrument", "color": "#3B82F6"},
            {"id": "t-chords-2", "name": "Chords", "type": "instrument", "color": "#8B5CF6"},
            {"id": "t-bass", "name": "Bass", "type": "instrument", "color": "#EF4444"},
        ]
        res_sync = ipc_ctl.sync_tracks_ipc(tracks_list=tracks_spec, registry_path=reg_path)
        assert res_sync["ok"] is True
        assert res_sync["synced_count"] == 2
        by_id = {a["id"]: a for a in res_sync["assignments"]}
        assert by_id["inst-chords"]["track"] == "Chords"
        assert by_id["inst-chords"]["track_id"] == "t-chords-1"
        assert by_id["inst-bass"]["track"] == "Bass"
        assert by_id["inst-bass"]["track_id"] == "t-bass"

        # 7. CLI sync-tracks subcommand with inline --tracks-json
        rc_sync = ipc_ctl.main(["sync-tracks", "--tracks-json", json.dumps(tracks_spec)])
        assert rc_sync == 0
        cli_sync_out = json.loads(capsys.readouterr().out)
        assert cli_sync_out["ok"] is True
        assert cli_sync_out["synced_count"] == 2

        # 8. morph-freeze command (default enable=True and --no-enable)
        rc_mf1 = ipc_ctl.main(["-i", "inst-chords", "morph-freeze"])
        assert rc_mf1 == 0
        _ = json.loads(capsys.readouterr().out)
        assert any(m.get("cmd") == "morph_freeze" and m.get("enable") is True for m in srv1.received)

        rc_mf2 = ipc_ctl.main(["-i", "inst-chords", "morph-freeze", "--no-enable"])
        assert rc_mf2 == 0
        _ = json.loads(capsys.readouterr().out)
        assert any(m.get("cmd") == "morph_freeze" and m.get("enable") is False for m in srv1.received)
    finally:
        srv1.close()
        srv2.close()


def test_compute_wav_slices_stdlib(tmp_path: Path) -> None:
    sr = 48000
    # Synthesize 4 distinct percussive pulses in a 16-bit PCM WAV
    n = sr
    sig = np.zeros(n, dtype=np.float64)
    for start_s in (0.05, 0.30, 0.55, 0.80):
        idx = int(start_s * sr)
        dur = int(0.12 * sr)
        t = np.arange(dur) / sr
        sig[idx : idx + dur] = 0.7 * np.sin(2.0 * np.pi * 220.0 * t) * np.exp(-20.0 * t)

    wav_p = tmp_path / "pulses.wav"
    sf.write(str(wav_p), sig.astype(np.float32), sr, subtype="PCM_16")

    for mode in ("equal", "transient", "vowels"):
        slices = ipc_ctl.compute_wav_slices(wav_p, mode=mode, num_slices=4, root_midi=36)
        assert len(slices) == 4
        assert [s["midi"] for s in slices] == [36, 37, 38, 39]
        for s in slices:
            assert 0 <= s["start"] < s["end"] <= n
