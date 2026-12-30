#!/usr/bin/env python3
"""Generic Live Bidirectional Local `AF_UNIX` JSON IPC CLI (`synth-ipc-ctl`).

Communicates over local `AF_UNIX` stream sockets registered in a JSON registry
file (configured via `SYNTH_IPC_REGISTRY`, default `/tmp/synth-ipc-instances.json`)
by live synthesizer or audio-FX plugin instances.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import socket
import struct
import time
import wave
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_PATH = Path("/tmp/synth-ipc-instances.json")

MACRO_DEFAULTS = {
    "1": "CUTOFF",
    "2": "GRIT",
    "3": "ATTACK",
    "4": "DECAY",
    "5": "WIDTH",
    "6": "SPACE",
    "7": "PUMP",
    "8": "AIR",
}

ROLE_DEFAULT_COLORS = {
    "vocals": "#EC4899",
    "bass": "#2563EB",
    "chords": "#8B5CF6",
    "keys": "#14B8A6",
    "lead": "#F59E0B",
    "ear_candy": "#06B6D4",
    "synth": "#8B5CF6",
}


def get_registry_path(override: str | Path | None = None) -> Path:
    """Resolve the IPC instance registry path from override, SYNTH_IPC_REGISTRY, or default."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get("SYNTH_IPC_REGISTRY", "").strip()
    if env:
        return Path(env).expanduser()
    return DEFAULT_REGISTRY_PATH


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def list_instances(registry_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return live plugin instances registered in the JSON registry (filtering dead PIDs and missing sockets)."""
    reg_path = get_registry_path(registry_path)
    if not reg_path.exists():
        return []
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    insts = data.get("instances") or {}
    live: list[dict[str, Any]] = []
    for iid, entry in insts.items():
        if not isinstance(entry, dict):
            continue
        pid = int(entry.get("pid") or 0)
        sock = str(entry.get("socket") or "")
        if _pid_alive(pid) and sock and os.path.exists(sock):
            entry = dict(entry)
            entry.setdefault("id", iid)
            live.append(entry)
    live.sort(key=lambda e: (float(e.get("updated_at") or 0), float(e.get("created_at") or 0)), reverse=True)
    return live


def send_cmd(sock_path: str, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    """Send a newline-delimited JSON command over an AF_UNIX stream socket and decode the JSON reply."""
    raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall(raw)
        chunks: list[bytes] = []
        while True:
            buf = s.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
    text = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not text:
        return {"ok": False, "error": "empty_response"}
    return json.loads(text.splitlines()[0])


def match_instance_by_track(live: list[dict[str, Any]], track_name: str) -> dict[str, Any] | None:
    """Resolve a live plugin instance by exact track name, substring match, or role heuristics."""
    tlow = track_name.strip().lower()
    if not tlow:
        return None
    for e in live:
        if str(e.get("track") or "").strip().lower() == tlow:
            return e
    for e in live:
        pname = f"{e.get('track', '')} {e.get('preset_name', '')}".lower()
        if tlow in pname:
            return e
    for e in live:
        hay = f"{e.get('track', '')} {e.get('preset_name', '')} {e.get('preset_style', '')} {e.get('role', '')}".lower()
        role = str(e.get("role") or "").lower()
        itype = str(e.get("type") or "").lower()
        if any(k in tlow for k in ("vocal", "vox", "sing")) and (itype == "fx" or role in ("vocal", "vocals")):
            return e
        if any(k in tlow for k in ("bass", "sub", "808")) and (role == "bass" or "sub" in hay or "bass" in hay):
            return e
        if any(k in tlow for k in ("chord", "pad", "saw")) and ("chord" in hay or role in ("pad", "chords")):
            return e
        if any(k in tlow for k in ("key", "piano")) and ("piano" in hay or "rhodes" in hay or ("keys" in hay and "arp" not in hay)):
            return e
        if any(k in tlow for k in ("lead", "pluck")) and (role == "lead" or "lead" in hay):
            return e
        if any(k in tlow for k in ("ear candy", "wub", "arp", "fx")) and any(
            k in hay for k in ("arp", "wub", "fx hit", "reverse", "uplifter")
        ):
            return e
    return None


def resolve_targets(
    instance_id: str | None,
    send_all: bool,
    inst_type: str | None = None,
    track_name: str | None = None,
    registry_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    live = list_instances(registry_path=registry_path)
    if inst_type:
        live = [e for e in live if str(e.get("type", "synth")).lower() == inst_type.lower()]
    if not live:
        raise SystemExit(json.dumps({"ok": False, "error": "no_live_synth_instances"}))
    if send_all:
        return live
    if track_name:
        hit = match_instance_by_track(live, track_name)
        if hit:
            return [hit]
        raise SystemExit(
            json.dumps(
                {
                    "ok": False,
                    "error": f"track_instance_not_found: {track_name}",
                    "available": [e.get("preset_name") for e in live],
                }
            )
        )
    if instance_id:
        for e in live:
            if e.get("id") == instance_id or str(e.get("preset_name", "")).lower() == instance_id.lower():
                return [e]
        hit = match_instance_by_track(live, instance_id)
        if hit:
            return [hit]
        raise SystemExit(
            json.dumps({"ok": False, "error": f"instance_not_found: {instance_id}", "available": [e["id"] for e in live]})
        )
    return [live[0]]


def parse_params_args(items: list[str]) -> dict[str, float]:
    """Parse `key=value` CLI arguments or a JSON object string into `{param: float}`."""
    out: dict[str, float] = {}
    if len(items) == 1 and items[0].lstrip().startswith("{"):
        parsed = json.loads(items[0])
        if not isinstance(parsed, dict):
            raise ValueError("JSON params must be an object")
        for k, v in parsed.items():
            out[str(k)] = float(v)
        return out
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = float(v.strip())
        elif item.lstrip().startswith("{"):
            parsed = json.loads(item)
            for k, v in parsed.items():
                out[str(k)] = float(v)
        else:
            raise ValueError(f"Expected key=value or JSON dict, got: {item}")
    return out


def infer_role_from_track_name(track_name: str, track_type: str = "") -> str:
    low = (track_name or "").strip().lower()
    ttype = (track_type or "").strip().lower()
    if any(w in low for w in ("vocal", "vox", "sing")):
        return "vocals"
    if any(w in low for w in ("ear candy", "wub", "fx", "riser", "spice")):
        return "ear_candy"
    if any(w in low for w in ("bass", "sub", "808")):
        return "bass"
    if any(w in low for w in ("chord", "pad", "saw")):
        return "chords"
    if any(w in low for w in ("key", "piano", "rhodes")):
        return "keys"
    if any(w in low for w in ("lead", "pluck", "arp")):
        return "lead"
    if ttype in ("audio", "effect"):
        return "vocals"
    return "synth"


def normalize_track_color_hex(raw_color: Any, track_name: str, track_type: str = "instrument") -> str:
    if isinstance(raw_color, str):
        s = raw_color.strip()
        if len(s) == 7 and s.startswith("#"):
            return s.upper()
        if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
            return f"#{s.upper()}"
    elif isinstance(raw_color, dict):
        try:
            r = float(raw_color.get("red", raw_color.get("r", 0.5)))
            g = float(raw_color.get("green", raw_color.get("g", 0.5)))
            b = float(raw_color.get("blue", raw_color.get("b", 0.5)))
            if max(r, g, b) <= 1.0:
                ri, gi, bi = int(round(r * 255.0)), int(round(g * 255.0)), int(round(b * 255.0))
            else:
                ri, gi, bi = int(round(r)), int(round(g)), int(round(b))
            return f"#{max(0, min(255, ri)):02X}{max(0, min(255, gi)):02X}{max(0, min(255, bi)):02X}"
        except Exception:
            pass
    role = infer_role_from_track_name(track_name, track_type)
    return ROLE_DEFAULT_COLORS.get(role, "#8B5CF6")


def _track_compatible(want_fx: bool, track: dict[str, Any]) -> bool:
    ttype = str(track.get("type") or "").lower()
    return (want_fx and ttype in ("audio", "effect", "hybrid")) or (
        not want_fx and ttype in ("instrument", "hybrid")
    )


def _inst_sort_key(entry: dict[str, Any]) -> tuple[float, int, str]:
    return (
        float(entry.get("created_at") or 0.0),
        int(entry.get("instance_index") or 0),
        str(entry.get("id") or ""),
    )


def sync_tracks_ipc(
    *,
    tracks_list: list[dict[str, Any]] | None = None,
    live_instances: list[dict[str, Any]] | None = None,
    track_socket_map: dict[str, dict[str, Any]] | None = None,
    registry_path: str | Path | None = None,
    exclude_instrument_names: tuple[str, ...] = ("drums",),
    exclude_fx_substrings: tuple[str, ...] = ("live guitar", "live bass"),
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Match DAW tracks to live AF_UNIX plugin sockets and broadcast parallel `set_track_meta` IPC.

    Disambiguates duplicate track names deterministically across 4 passes:
      1. Optional pinned `track_socket_map` (`track_id -> {"socket": ...}`), respecting host authority.
      2a. Authoritative host-reported track names (`track_source == "host"`), chronological tie-break.
      2b. Non-host `entry["track"]` exact match only when unique among unclaimed instances of same type.
      3. Remaining FX instances -> audio/effect/hybrid tracks; Synth instances -> instrument/hybrid tracks.
    """
    t0 = time.monotonic()
    live = (
        list(live_instances)
        if live_instances is not None
        else list_instances(registry_path=registry_path)
    )
    if not live:
        return {
            "ok": True,
            "synced_count": 0,
            "ipc_applied_count": 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            "assignments": [],
            "reason": "no_live_synth_instances",
        }

    all_tracks: list[dict[str, Any]] = []
    if tracks_list is not None:
        all_tracks = [dict(t) for t in tracks_list if isinstance(t, dict)]
    else:
        try:
            from bitwig_python_bridge import BitwigBridge  # type: ignore[import-not-found]

            bw = BitwigBridge(timeout=2.5)
            listing = bw.list_tracks()
            all_tracks = list(listing.get("tracks") or []) + list(listing.get("effectTracks") or [])
        except Exception as exc:
            return {
                "ok": False,
                "synced_count": 0,
                "ipc_applied_count": 0,
                "error": f"tracks_unavailable: {exc}",
                "assignments": [],
            }

    if not all_tracks:
        return {
            "ok": True,
            "synced_count": 0,
            "ipc_applied_count": 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            "assignments": [],
        }

    track_cache = dict(track_socket_map) if isinstance(track_socket_map, dict) else {}
    live_by_sock = {str(e.get("socket") or ""): e for e in live if e.get("socket")}
    track_by_id = {str(t.get("id") or ""): t for t in all_tracks if t.get("id")}
    tracks_by_low: dict[str, list[dict[str, Any]]] = {}
    for tr in all_tracks:
        low = str(tr.get("name") or "").strip().lower()
        if low:
            tracks_by_low.setdefault(low, []).append(tr)

    claimed_socks: set[str] = set()
    claimed_tids: set[str] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    # Pass 1: Pinned track -> socket map
    for tid, cent in track_cache.items():
        sk = str((cent or {}).get("socket") or "")
        tr = track_by_id.get(str(tid))
        inst = live_by_sock.get(sk)
        if tr is not None and inst is not None and sk not in claimed_socks and str(tid) not in claimed_tids:
            want_fx = str(inst.get("type") or "synth").lower() == "fx"
            if _track_compatible(want_fx, tr):
                host_src = str(inst.get("track_source") or "").lower() == "host"
                inst_tr_low = str(inst.get("track") or "").strip().lower()
                tr_low = str(tr.get("name") or "").strip().lower()
                if host_src and inst_tr_low and inst_tr_low != tr_low:
                    continue
                claimed_socks.add(sk)
                claimed_tids.add(str(tid))
                pairs.append((tr, inst))

    # Pass 2a: Authoritative host-reported track names (chronological tie-break)
    for inst in sorted(live, key=_inst_sort_key):
        sk = str(inst.get("socket") or "")
        if not sk or sk in claimed_socks:
            continue
        if str(inst.get("track_source") or "").lower() != "host":
            continue
        existing_tr_low = str(inst.get("track") or "").strip().lower()
        if not existing_tr_low:
            continue
        want_fx = str(inst.get("type") or "synth").lower() == "fx"
        for tr in tracks_by_low.get(existing_tr_low, []):
            tid = str(tr.get("id") or "")
            if tid and tid not in claimed_tids and _track_compatible(want_fx, tr):
                claimed_socks.add(sk)
                claimed_tids.add(tid)
                pairs.append((tr, inst))
                break

    # Pass 2b: Non-host `entry["track"]` exact match only when unique among unclaimed instances of same type
    label_counts: dict[tuple[bool, str], int] = {}
    for inst in live:
        sk = str(inst.get("socket") or "")
        if not sk or sk in claimed_socks:
            continue
        existing_tr_low = str(inst.get("track") or "").strip().lower()
        if existing_tr_low:
            key = (str(inst.get("type") or "synth").lower() == "fx", existing_tr_low)
            label_counts[key] = label_counts.get(key, 0) + 1

    for inst in sorted(live, key=_inst_sort_key):
        sk = str(inst.get("socket") or "")
        if not sk or sk in claimed_socks:
            continue
        existing_tr_low = str(inst.get("track") or "").strip().lower()
        want_fx = str(inst.get("type") or "synth").lower() == "fx"
        if not existing_tr_low or label_counts.get((want_fx, existing_tr_low), 0) != 1:
            continue
        for tr in tracks_by_low.get(existing_tr_low, []):
            tid = str(tr.get("id") or "")
            if tid and tid not in claimed_tids and _track_compatible(want_fx, tr):
                claimed_socks.add(sk)
                claimed_tids.add(tid)
                pairs.append((tr, inst))
                break

    # Pass 3: Remaining FX -> audio/effect/hybrid; remaining Synth -> instrument/hybrid
    excl_inst = {n.strip().lower() for n in exclude_instrument_names}
    excl_fx = tuple(s.strip().lower() for s in exclude_fx_substrings if s.strip())
    fx_candidates = [
        t
        for t in all_tracks
        if str(t.get("id") or "") not in claimed_tids
        and str(t.get("type") or "").lower() in ("audio", "effect", "hybrid")
        and not any(sub in str(t.get("name") or "").lower() for sub in excl_fx)
    ]
    synth_candidates = [
        t
        for t in all_tracks
        if str(t.get("id") or "") not in claimed_tids
        and str(t.get("type") or "").lower() in ("instrument", "hybrid")
        and str(t.get("name") or "").strip().lower() not in excl_inst
    ]

    rem_fx_chron = sorted(
        [
            e
            for e in live
            if str(e.get("socket") or "") not in claimed_socks
            and str(e.get("type") or "").lower() == "fx"
        ],
        key=_inst_sort_key,
    )
    unmatched_fx_tracks: list[dict[str, Any]] = []
    for tr in fx_candidates:
        if not rem_fx_chron:
            break
        tlow = str(tr.get("name") or "").strip().lower()
        hit = next(
            (e for e in rem_fx_chron if tlow and tlow in str(e.get("preset_name") or "").lower()),
            None,
        )
        if hit is not None:
            sk = str(hit.get("socket") or "")
            claimed_socks.add(sk)
            claimed_tids.add(str(tr.get("id") or ""))
            pairs.append((tr, hit))
            rem_fx_chron = [e for e in rem_fx_chron if str(e.get("socket") or "") != sk]
        else:
            unmatched_fx_tracks.append(tr)
    for tr, inst in zip(unmatched_fx_tracks, rem_fx_chron):
        sk = str(inst.get("socket") or "")
        claimed_socks.add(sk)
        claimed_tids.add(str(tr.get("id") or ""))
        pairs.append((tr, inst))

    rem_synth_chron = sorted(
        [
            e
            for e in live
            if str(e.get("socket") or "") not in claimed_socks
            and str(e.get("type") or "synth").lower() != "fx"
        ],
        key=_inst_sort_key,
    )
    unmatched_synth_tracks: list[dict[str, Any]] = []
    for tr in synth_candidates:
        if not rem_synth_chron:
            break
        hit = match_instance_by_track(rem_synth_chron, str(tr.get("name") or ""))
        if hit is not None:
            sk = str(hit.get("socket") or "")
            claimed_socks.add(sk)
            claimed_tids.add(str(tr.get("id") or ""))
            pairs.append((tr, hit))
            rem_synth_chron = [e for e in rem_synth_chron if str(e.get("socket") or "") != sk]
        else:
            unmatched_synth_tracks.append(tr)
    for tr, inst in zip(unmatched_synth_tracks, rem_synth_chron):
        sk = str(inst.get("socket") or "")
        claimed_socks.add(sk)
        claimed_tids.add(str(tr.get("id") or ""))
        pairs.append((tr, inst))

    if not pairs:
        return {
            "ok": True,
            "synced_count": 0,
            "ipc_applied_count": 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            "assignments": [],
        }

    def _send_meta(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        tr, inst = pair
        tname = str(tr.get("name") or "Track").strip()
        ttype = str(tr.get("type") or "instrument")
        tid = str(tr.get("id") or "")
        sk = str(inst.get("socket") or "")
        iid = str(inst.get("id") or "")
        role = infer_role_from_track_name(tname, ttype)
        hex_col = normalize_track_color_hex(tr.get("color"), tname, ttype)
        payload = {
            "cmd": "set_track_meta",
            "track": tname,
            "color": hex_col,
            "role": role,
        }
        try:
            resp = send_cmd(sk, payload, timeout=min(1.0, timeout))
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        effective_track = str(resp.get("track") or tname).strip() if isinstance(resp, dict) else tname
        err_str = str(resp.get("error") or "") if isinstance(resp, dict) else ""
        pre_v2 = (not resp.get("ok")) and ("unknown" in err_str.lower())
        return {
            "ok": bool(resp.get("ok") or pre_v2),
            "ipc_applied": bool(resp.get("ok")),
            "pre_v2_fallback": pre_v2,
            "id": iid,
            "socket": sk,
            "track": effective_track,
            "track_id": tid,
            "color": hex_col,
            "role": role,
            **({"host_locked": True} if (isinstance(resp, dict) and resp.get("host_locked")) else {}),
            **({"error": err_str} if (err_str and not pre_v2) else {}),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(pairs))) as pool:
        assignments = list(pool.map(_send_meta, pairs))

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
    return {
        "ok": all(a.get("ok") for a in assignments),
        "synced_count": sum(1 for a in assignments if a.get("ok")),
        "ipc_applied_count": sum(1 for a in assignments if a.get("ipc_applied")),
        "elapsed_ms": elapsed_ms,
        "assignments": assignments,
    }


def broadcast_cmd_parallel(
    targets: list[dict[str, Any]],
    payload: dict[str, Any],
    timeout: float = 1.5,
) -> list[dict[str, Any]]:
    """Broadcast a JSON command concurrently across all target AF_UNIX sockets."""
    if not targets:
        return []
    if len(targets) == 1:
        r = send_cmd(targets[0]["socket"], payload, timeout=timeout)
        if isinstance(r, dict):
            r.setdefault("id", targets[0].get("id"))
        return [r]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(targets))) as pool:
        futs = [pool.submit(send_cmd, t["socket"], payload, timeout) for t in targets]
        out: list[dict[str, Any]] = []
        for t, f in zip(targets, futs):
            try:
                res = f.result()
                if isinstance(res, dict):
                    res.setdefault("id", t.get("id"))
                out.append(res)
            except Exception as exc:
                out.append({"ok": False, "id": t.get("id"), "error": str(exc)})
        return out


def compute_wav_slices(wav_path: Path, mode: str, num_slices: int, root_midi: int) -> list[dict[str, Any]]:
    """Lightweight stdlib WAV onset/vowel/equal slicer returning sample slice table JSON."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(min(n_frames, 1764000))
    except Exception:
        return []

    if n_frames <= 0 or sw not in (2, 3, 4):
        return []

    hop = max(128, sr // 100)
    total_frames = min(n_frames, 1764000)
    if mode in ("auto", "equal"):
        return [
            {
                "midi": root_midi + i,
                "start": int(i * total_frames // num_slices),
                "end": int((i + 1) * total_frames // num_slices),
                "pitch_st": 0.0,
                "gain_db": 0.0,
                "reverse": False,
            }
            for i in range(num_slices)
        ]

    step_bytes = n_ch * sw
    energies: list[float] = []
    for pos in range(0, total_frames - hop, hop):
        acc = 0.0
        sample_stride = max(1, hop // 32)
        cnt = 0
        for j in range(0, hop, sample_stride):
            off = (pos + j) * step_bytes
            if off + sw > len(raw):
                break
            if sw == 2:
                v = struct.unpack_from("<h", raw, off)[0] / 32768.0
            elif sw == 3:
                b0, b1, b2 = raw[off], raw[off + 1], raw[off + 2]
                iv = b0 | (b1 << 8) | (b2 << 16)
                if iv & 0x800000:
                    iv -= 0x1000000
                v = iv / 8388608.0
            else:
                v = struct.unpack_from("<i", raw, off)[0] / 2147483648.0
            acc += v * v
            cnt += 1
        energies.append(math.sqrt(acc / max(1, cnt)))

    if not energies:
        return []
    peak_e = max(energies) or 1e-6
    thresh = peak_e * (0.14 if mode == "vowels" else 0.10)

    min_gap = max(4, len(energies) // max(1, num_slices * 2))
    candidates: list[tuple[float, int]] = []
    for i in range(1, len(energies) - 1):
        if mode == "transient":
            flux = max(0.0, energies[i] - energies[i - 1])
            if energies[i] >= thresh and flux > 0.02 * peak_e:
                candidates.append((flux, i))
        else:
            if energies[i] >= thresh:
                candidates.append((energies[i], i))

    picked: list[int] = []
    if mode == "vowels":
        active_idxs = [i for i, e in enumerate(energies) if e >= thresh]
        if len(active_idxs) >= num_slices:
            picked = [
                active_idxs[int(round(k * (len(active_idxs) - 1) / max(1, num_slices - 1)))]
                for k in range(num_slices)
            ]
        else:
            picked = [int(k * len(energies) / num_slices) for k in range(num_slices)]
    else:
        candidates.sort(reverse=True)
        for _, idx in candidates:
            if all(abs(idx - p) >= min_gap for p in picked):
                picked.append(idx)
            if len(picked) >= num_slices:
                break
        while len(picked) < num_slices:
            picked.append(int(len(picked) * len(energies) / num_slices))
        picked.sort()

    picked = sorted(set(picked))
    while len(picked) < num_slices:
        picked.append(min(len(energies) - 1, (picked[-1] if picked else 0) + max(1, len(energies) // num_slices)))
    picked = picked[:num_slices]

    slices: list[dict[str, Any]] = []
    for i, h_idx in enumerate(picked):
        s_samp = h_idx * hop
        if i + 1 < len(picked):
            e_samp = max(s_samp + int(0.08 * sr), picked[i + 1] * hop)
        else:
            e_samp = total_frames
        e_samp = min(total_frames, max(s_samp + 256, e_samp))
        slices.append(
            {
                "midi": root_midi + i,
                "start": int(s_samp),
                "end": int(e_samp),
                "pitch_st": 0.0,
                "gain_db": 0.0,
                "reverse": False,
            }
        )
    return slices


def _write_optional_session_context(section: str, slot: str) -> None:
    ctx_env = os.environ.get("SYNTH_SESSION_CONTEXT", "").strip()
    if not ctx_env:
        return
    ctx_path = Path(ctx_env).expanduser()
    try:
        data = json.loads(ctx_path.read_text(encoding="utf-8")) if ctx_path.is_file() else {}
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    data["section"] = section
    data["active_snapshot"] = slot
    data["updated_by"] = "synth-ipc-ctl"
    data["updated_at"] = round(time.time(), 3)
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generic local AF_UNIX JSON IPC controller for live synth plugin instances.")
    ap.add_argument(
        "--registry",
        default=None,
        help="Path to JSON instance registry file (default: $SYNTH_IPC_REGISTRY or /tmp/synth-ipc-instances.json)",
    )
    ap.add_argument("-i", "--instance", default=None, help="Target instance ID (default: most recent live instance)")
    ap.add_argument("--track", default=None, help="Resolve live instance matching track name (e.g. 'Chords', 'Bass')")
    ap.add_argument("--type", dest="inst_type", choices=["synth", "fx"], default=None, help="Filter by instance type (synth or fx)")
    ap.add_argument("--all", action="store_true", help="Broadcast command to all live registered instances")
    ap.add_argument("--timeout", type=float, default=5.0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List live registered instances")
    sub.add_parser("ping", help="Ping target instance")
    sub.add_parser("info", aliases=["get-info", "get_info"], help="Inspect instance metadata and macros")

    p_get = sub.add_parser("get-patch", aliases=["get_patch"], help="Fetch full patch JSON from live instance")
    p_get.add_argument("-o", "--out", default=None, help="Optional file path to save fetched patch JSON")

    p_set = sub.add_parser("set-params", aliases=["set_params"], help="Set parameter values live (JSON dict or key=val ...)")
    p_set.add_argument("params", nargs="+", help="JSON dict or key=value pairs")
    p_set.add_argument("--preset-name", default=None)

    p_mod = sub.add_parser("set-modulations", aliases=["set_modulations"], help="Connect/update mod-matrix slots")
    p_mod.add_argument("modulations", help="JSON array of {source, destination, amount, bipolar?, power?, stereo?}")
    p_mod.add_argument("--clear", action="store_true", help="Clear existing modulations before connecting")

    p_load = sub.add_parser("load-patch", aliases=["load_patch"], help="Load a JSON/.vital patch file live")
    p_load.add_argument("path", help="Path to JSON/.vital patch file")

    p_save = sub.add_parser("save-patch", aliases=["save_patch"], help="Save current live patch to JSON")
    p_save.add_argument("path", help="Destination patch file path")
    p_save.add_argument("--name", default=None, help="Optional preset name")

    p_ssave = sub.add_parser("snapshot-save", aliases=["snapshot_save"], help="Save A/B/C in-memory snapshot")
    p_ssave.add_argument("slot", choices=["A", "B", "C", "a", "b", "c"])
    p_ssave.add_argument("--all", dest="sub_all", action="store_true", help="Broadcast to all live instances")

    p_srec = sub.add_parser("snapshot-recall", aliases=["snapshot_recall"], help="Recall A/B/C in-memory snapshot")
    p_srec.add_argument("slot", choices=["A", "B", "C", "a", "b", "c"])
    p_srec.add_argument("--all", dest="sub_all", action="store_true", help="Broadcast to all live instances in parallel")

    p_sec = sub.add_parser("section", help="Global parallel section switch (verse->A, build->C, drop/chorus->B)")
    p_sec.add_argument("section_name", choices=["verse", "build", "drop", "chorus", "A", "B", "C", "a", "b", "c"])
    p_sec.add_argument("--all", dest="sub_all", action="store_true", help="Broadcast across all live instances")
    p_sec.add_argument("--no-context", action="store_true", help="Skip updating $SYNTH_SESSION_CONTEXT")

    sub.add_parser("macro-defaults", aliases=["init-macros"], help="Apply standardized 8-macro labels (CUTOFF..AIR)")

    p_lsamp = sub.add_parser("load-sample", aliases=["load_sample"], help="Load audio file into sample slicer live")
    p_lsamp.add_argument("path", help="Path to WAV/AIFF/FLAC/OGG file")
    p_lsamp.add_argument("--chop", choices=["auto", "grid", "transient", "vowels", "off"], default="auto")
    p_lsamp.add_argument("--slices", type=int, default=16, help="Number of slices (default: 16)")
    p_lsamp.add_argument("--root", type=int, default=36, help="Starting MIDI note (default: 36 = C2)")

    p_slices = sub.add_parser("set-slices", aliases=["set_slices"], help="Set custom JSON slice table live")
    p_slices.add_argument("slices", help="JSON array of {midi, start, end, pitch_st?, gain_db?, reverse?}")
    p_slices.add_argument("--mode", type=int, default=3, choices=[0, 1, 2, 3])
    p_slices.add_argument("--root", type=int, default=36)

    p_key = sub.add_parser("set-key", aliases=["set_key"], help="Set musical key/scale live")
    p_key.add_argument("key_name", help="Root note name (e.g. C#, D, Eb, F#)")
    p_key.add_argument("scale", nargs="?", default="minor", help="Scale name (e.g. minor, major, dorian, chromatic)")
    p_key.add_argument("--no-broadcast", action="store_true", help="Do not broadcast key update")

    p_meta = sub.add_parser("set-track-meta", aliases=["set_track_meta"], help="Update track name, color, and role metadata live")
    p_meta.add_argument("track_label", help="Track display name")
    p_meta.add_argument("--color", default=None, help="Hex color (e.g. #8B5CF6)")
    p_meta.add_argument("--role", default=None, help="Role label (default: inferred from track name)")

    p_sync = sub.add_parser(
        "sync-tracks",
        aliases=["sync_tracks"],
        help="Match DAW tracks to live sockets (with duplicate-track disambiguation) and broadcast set_track_meta",
    )
    p_sync.add_argument(
        "--tracks-json",
        default=None,
        help="JSON array string or path to JSON file containing track objects [{id, name, type, color?}]",
    )

    p_view = sub.add_parser("view", aliases=["ui-view", "ui_view"], help="Switch plugin UI view mode")
    p_view.add_argument("mode", choices=["perform", "design", "PERFORM", "DESIGN"], help="Target UI view mode")
    p_view.add_argument("--all", dest="sub_all", action="store_true", help="Broadcast view switch to all live instances")

    p_raw = sub.add_parser("raw", help="Send an arbitrary JSON command object over IPC")
    p_raw.add_argument("payload", help='JSON object string, e.g. \'{"cmd":"ping"}\'')

    p_mfrz = sub.add_parser(
        "morph-freeze",
        aliases=["morph_freeze"],
        help="Capture and hold current spectral envelope in spectral-morph Freeze mode",
    )
    p_mfrz.add_argument(
        "--no-enable",
        action="store_true",
        help="Capture freeze spectrum without forcing morph source to freeze mode",
    )

    args = ap.parse_args(argv)
    cmd = args.cmd.replace("_", "-")
    use_all = bool(args.all or getattr(args, "sub_all", False))

    if cmd == "list":
        insts = list_instances(registry_path=args.registry)
        if args.inst_type:
            insts = [e for e in insts if str(e.get("type", "synth")).lower() == args.inst_type.lower()]
        print(json.dumps({"ok": True, "instances": insts}, indent=2))
        return 0

    if cmd == "sync-tracks":
        tracks_data: list[dict[str, Any]] | None = None
        if args.tracks_json:
            raw_t = str(args.tracks_json).strip()
            p_cand = Path(raw_t)
            if p_cand.is_file():
                raw_t = p_cand.read_text(encoding="utf-8")
            parsed = json.loads(raw_t)
            tracks_data = parsed.get("tracks", []) if isinstance(parsed, dict) else list(parsed)
        res_sync = sync_tracks_ipc(
            tracks_list=tracks_data,
            registry_path=args.registry,
            timeout=min(1.5, args.timeout),
        )
        print(json.dumps(res_sync, indent=2))
        return 0 if res_sync.get("ok") else 1

    if cmd == "section":
        t0 = time.monotonic()
        raw_s = str(args.section_name).strip()
        sec_map = {
            "verse": ("verse", "A"),
            "build": ("build", "C"),
            "drop": ("drop", "B"),
            "chorus": ("drop", "B"),
            "a": ("verse", "A"),
            "b": ("drop", "B"),
            "c": ("build", "C"),
        }
        sec_norm, slot = sec_map[raw_s.lower()]
        if not args.no_context:
            _write_optional_session_context(sec_norm, slot)
        live = list_instances(registry_path=args.registry)
        if args.inst_type:
            live = [e for e in live if str(e.get("type", "synth")).lower() == args.inst_type.lower()]
        if args.instance:
            live = [
                e for e in live if e.get("id") == args.instance or str(e.get("preset_name", "")).lower() == args.instance.lower()
            ]
        results = broadcast_cmd_parallel(live, {"cmd": "snapshot_recall", "slot": slot}, timeout=min(1.5, args.timeout))
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        ok = all(r.get("ok") for r in results) if results else True
        print(
            json.dumps(
                {
                    "ok": ok,
                    "section": sec_norm,
                    "slot": slot,
                    "broadcast_count": len(results),
                    "elapsed_ms": elapsed_ms,
                    "results": results,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    targets = resolve_targets(args.instance, use_all, args.inst_type, args.track, registry_path=args.registry)

    req: dict[str, Any]
    if cmd == "ping":
        req = {"cmd": "ping"}
    elif cmd in ("info", "get-info"):
        req = {"cmd": "get_info"}
    elif cmd == "get-patch":
        req = {"cmd": "get_patch"}
    elif cmd == "set-params":
        req = {"cmd": "set_params", "params": parse_params_args(args.params)}
        if args.preset_name:
            req["preset_name"] = args.preset_name
    elif cmd == "set-modulations":
        mods = json.loads(args.modulations)
        req = {"cmd": "set_modulations", "clear": bool(args.clear), "modulations": mods}
    elif cmd == "load-patch":
        p = Path(args.path).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(json.dumps({"ok": False, "error": f"file_not_found: {p}"}))
        req = {"cmd": "load_patch", "path": str(p)}
    elif cmd == "save-patch":
        p = Path(args.path).expanduser().resolve()
        req = {"cmd": "save_patch", "path": str(p)}
        if args.name:
            req["preset_name"] = args.name
    elif cmd == "snapshot-save":
        req = {"cmd": "snapshot_save", "slot": args.slot.upper()}
    elif cmd == "snapshot-recall":
        req = {"cmd": "snapshot_recall", "slot": args.slot.upper()}
    elif cmd == "morph-freeze":
        req = {"cmd": "morph_freeze", "enable": not bool(args.no_enable)}
    elif cmd in ("macro-defaults", "init-macros"):
        req = {"cmd": "set_params", "params": {}, "macro_names": MACRO_DEFAULTS}
    elif cmd == "load-sample":
        p = Path(args.path).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(json.dumps({"ok": False, "error": f"file_not_found: {p}"}))
        if args.chop == "off":
            req = {"cmd": "load_sample", "path": str(p), "chop_mode": 0}
        elif args.chop == "auto":
            req = {"cmd": "load_sample", "path": str(p), "chop_mode": 1, "slice_count": args.slices, "root": args.root}
        elif args.chop == "grid":
            req = {"cmd": "load_sample", "path": str(p), "chop_mode": 2, "slice_count": args.slices, "root": args.root}
        else:
            sl = compute_wav_slices(p, args.chop, args.slices, args.root)
            req = {"cmd": "load_sample", "path": str(p), "chop_mode": 3, "slices": sl, "root": args.root}
    elif cmd == "set-slices":
        sl = json.loads(args.slices)
        req = {"cmd": "set_slices", "slices": sl, "chop_mode": args.mode, "root": args.root}
    elif cmd == "set-key":
        req = {"cmd": "set_key", "key_name": args.key_name, "scale": args.scale, "broadcast": not args.no_broadcast}
    elif cmd == "set-track-meta":
        role = args.role or infer_role_from_track_name(args.track_label)
        color = normalize_track_color_hex(args.color, args.track_label)
        req = {"cmd": "set_track_meta", "track": args.track_label, "color": color, "role": role}
    elif cmd in ("view", "ui-view"):
        req = {"cmd": "ui_view", "mode": str(args.mode).strip().lower()}
    elif cmd == "raw":
        parsed_raw = json.loads(args.payload)
        if not isinstance(parsed_raw, dict):
            raise SystemExit(json.dumps({"ok": False, "error": "raw payload must be a JSON object"}))
        req = parsed_raw
    else:
        raise SystemExit(f"Unknown command: {cmd}")

    if use_all and len(targets) > 1 and cmd != "get-patch":
        results = broadcast_cmd_parallel(targets, req, timeout=args.timeout)
    else:
        results = []
        for t in targets:
            res = send_cmd(t["socket"], req, timeout=args.timeout)
            if cmd == "get-patch" and args.out and res.get("ok") and "patch" in res:
                out_path = Path(args.out).expanduser().resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res["patch"], indent=2), encoding="utf-8")
                res = {"ok": True, "id": t["id"], "saved": str(out_path), "preset_name": res.get("preset_name", "")}
            results.append(res)

    if len(results) == 1 and not use_all:
        print(json.dumps(results[0], indent=2))
        return 0 if results[0].get("ok") else 1
    print(json.dumps({"ok": all(r.get("ok") for r in results), "results": results}, indent=2))
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
