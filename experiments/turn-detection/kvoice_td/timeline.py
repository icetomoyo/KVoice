"""Unified single-timeline audio builder & intent labeler (Phase 1.6).

Eliminates duplicate ASCEND/AMI timeline logic and fixes four Phase 1.5 P0 issues:
1. Single-source chronological stitching per (raw_session_id, raw_speaker_id):
   - Every raw utterance appears AT MOST ONCE in continuous streams (`duplicate_turn_streams == 0`).
   - Streams are capped at <= 20.0s (zero 24s truncation drops).
2. Final-waveform VAD onset/offset measurement:
   - Silero Frame VAD is run ONCE on the final stitched waveform to measure true `speech_end_ms`
     and true `next_onset_ms` (so `pause_duration_ms = next_onset_ms - speech_end_ms` accounts for
     leading/trailing clip silence and crossfades accurately!).
3. Strict intent labeling (Spec Section 2.4 — never infer intent from silence duration alone):
   - Intra-utterance internal pause (`>= 180 ms` inside ONE annotated utterance where speech resumes):
     high-confidence `mid_turn` (`is_turn_end = False`).
   - Inter-utterance gap `< 180 ms`: `unknown` (excluded from supervision — NEVER labeled `end`!).
   - Inter-utterance gap `180–1499 ms` (same speaker): `unknown` (ambiguous monologue continuation —
     excluded from primary supervision and primary eval!).
   - Inter-utterance gap `>= 1500 ms` (or end of speaker recording) AND non-filler utterance:
     high-confidence `turn_end` (`is_turn_end = True`).
4. Deduplicated turn accounting + strict 3-axis isolation (speaker, raw session, script family).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from kvoice_td.baselines import SileroFrameVad
from kvoice_td.features import ROUTE_B_FRAME, SR

_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_HESITATION_FILLERS = {
    "嗯", "呃", "啊", "哦", "诶", "唉", "额", "那个", "就是",
    "um", "uh", "er", "ah", "oh", "hmm", "mm", "mhm", "uhhuh",
}


@dataclass
class RawUtterance:
    utt_id: str
    turn_id: str
    source: str
    license: str
    split: str
    raw_session_id: str
    raw_speaker_id: str
    language: str           # "zh" | "en" | "zh-en"
    start_s: float
    end_s: float
    text: str
    wav: np.ndarray | None  # 16 kHz mono float32 (None if filtered out while preserving raw timeline)
    keep: bool = True
    raw_next_gap_s: float | None = None
    raw_next_filtered: bool = False
    crosstalk_after: bool = False
    floor_transfer_after: bool = False  # True if another speaker cleanly replies >=250ms after end (valid turn_end, MUST break stream!)
    uncertain_tail: bool = False  # True if trailing boundary may continue in next shard / unobserved timeline


def annotate_raw_adjacency(utterances: list[RawUtterance]) -> dict[str, int]:
    """Compute true raw chronological adjacency BEFORE any utterance filtering.

    Preserves the original `[start_s, end_s]` of filtered short/long/non-speech utterances so that
    dropping a short utterance in the middle NEVER fabricates a fake `>= 1.5s` turn-end gap!
    """
    by_spk: dict[tuple[str, str, str], list[RawUtterance]] = defaultdict(list)
    for u in utterances:
        by_spk[(u.split, u.raw_session_id, u.raw_speaker_id)].append(u)

    stats = {"total_raw": len(utterances), "kept": 0, "filtered_preserved_for_adjacency": 0, "next_is_filtered_short_gap": 0}
    for utts in by_spk.values():
        utts.sort(key=lambda u: (u.start_s, u.end_s, u.utt_id))
        for i, u in enumerate(utts):
            if u.keep:
                stats["kept"] += 1
            else:
                stats["filtered_preserved_for_adjacency"] += 1
            if i + 1 < len(utts):
                nxt = utts[i + 1]
                gap = max(0.0, float(nxt.start_s) - float(u.end_s))
                u.raw_next_gap_s = gap
                u.raw_next_filtered = not nxt.keep
                if u.keep and u.raw_next_filtered and gap < 1.5:
                    stats["next_is_filtered_short_gap"] += 1
            else:
                # End of speaker recording in this session
                u.raw_next_gap_s = None
                u.raw_next_filtered = False
    return stats


def parse_praat_textgrid(tg_path: Path) -> list[dict[str, Any]]:
    """Parse standard Praat ooTextFile TextGrid IntervalTiers into speaker intervals."""
    txt = tg_path.read_text(encoding="utf-8", errors="ignore")
    tier_blocks = re.split(r"item\s*\[\d+\]:", txt)[1:]
    out: list[dict[str, Any]] = []
    name_re = re.compile(r'name\s*=\s*"([^"]+)"')
    int_re = re.compile(
        r"intervals\s*\[\d+\]:\s*xmin\s*=\s*([0-9.eE+-]+)\s*xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*\"([^\"]*)\"",
        re.MULTILINE,
    )
    for blk in tier_blocks:
        if 'class = "IntervalTier"' not in blk:
            continue
        nm = name_re.search(blk)
        if not nm:
            continue
        spk = nm.group(1).strip()
        for m in int_re.finditer(blk):
            xmin = float(m.group(1))
            xmax = float(m.group(2))
            text = m.group(3).strip()
            if xmax > xmin:
                out.append({"speaker": spk, "xmin": xmin, "xmax": xmax, "text": text})
    return out


def compute_script_family(text: str | None) -> str | None:
    if not text:
        return None
    norm = _PUNCT_WS_RE.sub("", text.lower())
    if len(norm) < 6:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def is_bare_hesitation_filler(text: str | None) -> bool:
    if not text:
        return False
    norm = _PUNCT_WS_RE.sub("", text.lower())
    return norm in _HESITATION_FILLERS


def collect_room_tone_frames(wav: np.ndarray, probs: np.ndarray) -> list[np.ndarray]:
    """Collect real low-energy silent microphone frames (Silero VAD prob < 0.05) from an utterance."""
    chunks: list[np.ndarray] = []
    for i, p in enumerate(probs):
        if p < 0.05:
            seg = wav[i * 512 : (i + 1) * 512]
            if len(seg) == 512:
                rms = float(np.sqrt(np.mean(seg * seg)))
                if 1e-5 < rms < 0.02:
                    chunks.append(seg.copy())
    return chunks


def sample_room_tone(
    pool: list[np.ndarray],
    n_samples: int,
    rng: np.random.Generator,
    fallback_rms: float = 0.0005,
) -> np.ndarray:
    """Overlap-add real microphone room-tone frames into a smooth segment of length `n_samples`."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not pool:
        return rng.normal(0.0, fallback_rms, size=n_samples).astype(np.float32)

    fade = 64
    step = 512 - fade
    out = np.zeros(n_samples + 512, dtype=np.float32)
    w_sum = np.zeros(n_samples + 512, dtype=np.float32)
    win = np.ones(512, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]

    pos = 0
    while pos < n_samples:
        seg = pool[int(rng.integers(0, len(pool)))]
        out[pos : pos + 512] += seg * win
        w_sum[pos : pos + 512] += win
        pos += step

    valid = w_sum[:n_samples] > 1e-6
    res = np.zeros(n_samples, dtype=np.float32)
    res[valid] = out[:n_samples][valid] / w_sum[:n_samples][valid]
    return np.clip(res, -1.0, 1.0)


def crossfade_concat(a: np.ndarray, b: np.ndarray, fade_samples: int = 160) -> np.ndarray:
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    f = min(fade_samples, len(a), len(b))
    if f <= 1:
        return np.concatenate([a, b])
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    seam = a[-f:] * (1.0 - ramp) + b[:f] * ramp
    return np.concatenate([a[:-f], seam, b[f:]])


def detect_speech_islands(times_ms: np.ndarray, probs: np.ndarray, thr: float = 0.45) -> list[tuple[float, float]]:
    """Return contiguous (start_ms, end_ms) speech islands from 32 ms Silero VAD frames."""
    if len(probs) == 0:
        return []
    speech = probs >= thr
    islands: list[tuple[float, float]] = []
    in_sp = False
    st = 0.0
    for i, is_sp in enumerate(speech):
        t_start = max(0.0, float(times_ms[i]) - 32.0)
        if is_sp and not in_sp:
            in_sp = True
            st = t_start
        elif not is_sp and in_sp:
            in_sp = False
            islands.append((st, t_start))
    if in_sp:
        islands.append((st, float(times_ms[-1])))
    return islands


def replace_pause_window_symmetrically(
    wav: np.ndarray,
    start_ms: float,
    end_ms: float,
    pool: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    s0 = max(0, int(start_ms * SR / 1000.0))
    s1 = min(len(wav), int(end_ms * SR / 1000.0))
    if s1 - s0 < 320:
        return wav
    rt = sample_room_tone(pool, s1 - s0, rng)
    out = wav.copy()
    fade = min(160, (s1 - s0) // 4)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    rt[:fade] = out[s0 : s0 + fade] * (1.0 - ramp) + rt[:fade] * ramp
    rt[-fade:] = rt[-fade:] * (1.0 - ramp) + out[s1 - fade : s1] * ramp
    out[s0:s1] = rt
    return out


def verify_three_axis_isolation(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    strict_all_three: bool = True,
) -> dict[str, Any]:
    """Verify zero cross-split leakage across raw_speaker_id, raw_session_id, AND script_family."""
    splits = {"train": train_rows, "dev": dev_rows, "eval": eval_rows}
    report: dict[str, Any] = {}
    for field in ("raw_speaker_id", "raw_session_id", "script_family"):
        sets = {
            k: {r[field] for r in rows if r.get(field) is not None and r.get(field) != "unknown"}
            for k, rows in splits.items()
        }
        overlaps = {
            "train_dev": sorted(sets["train"] & sets["dev"]),
            "train_eval": sorted(sets["train"] & sets["eval"]),
            "dev_eval": sorted(sets["dev"] & sets["eval"]),
        }
        counts = {k: len(v) for k, v in overlaps.items()}
        passed = all(c == 0 for c in counts.values())
        report[field] = {
            "unique_counts": {k: len(v) for k, v in sets.items()},
            "overlap_counts": counts,
            "overlap_examples": {k: v[:5] for k, v in overlaps.items()},
            "passed": passed,
        }
        if strict_all_three and not passed:
            raise RuntimeError(f"ISOLATION LEAKAGE on {field}: {counts} | examples={report[field]['overlap_examples']}")
    return report


def remove_cross_split_script_overlaps(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Filter out dev/eval rows whose non-trivial script_family appears in train (or eval overlapping dev)."""
    tr_sf = {r["script_family"] for r in train_rows if r.get("script_family")}
    dv_clean = [r for r in dev_rows if not r.get("script_family") or r["script_family"] not in tr_sf]
    dv_sf = {r["script_family"] for r in dv_clean if r.get("script_family")}
    ev_clean = [
        r for r in eval_rows
        if not r.get("script_family") or (r["script_family"] not in tr_sf and r["script_family"] not in dv_sf)
    ]
    removed = {
        "dev_removed_script_overlap": len(dev_rows) - len(dv_clean),
        "eval_removed_script_overlap": len(eval_rows) - len(ev_clean),
    }
    return train_rows, dv_clean, ev_clean, removed


def build_unified_timelines(
    utterances: list[RawUtterance],
    vad: SileroFrameVad,
    out_audio_dir: Path,
    seed: int = 42,
    max_stream_s: float = 20.0,
) -> dict[str, Any]:
    """Unified single-timeline builder for ANY conversational corpus (ASCEND, AMI, etc.).

    Guarantees:
    - Each RawUtterance appears AT MOST ONCE in any continuous stream (`duplicate_turn_streams == 0`).
    - All pause start (`speech_end_ms`) and resume (`next_onset_ms`) timestamps are measured directly
      on the FINAL stitched waveform using Silero Frame VAD.
    - Inter-utterance gaps < 1500 ms (including < 180 ms and ambiguous 180-1499 ms monologues) are
      explicitly labeled `unknown` and excluded from supervised loss and primary eval!
    - Only high-confidence intra-utterance internal pauses (`is_turn_end=False`) and clean
      post-turn boundaries (`>= 1500 ms` gap or session end, non-filler -> `is_turn_end=True`)
      receive supervised labels.
    """
    rng = np.random.default_rng(seed)

    # 1. Run VAD on kept utterances FIRST; mark no-speech clips as keep=False (still preserved on timeline!)
    by_group: dict[tuple[str, str, str], list[RawUtterance]] = defaultdict(list)
    rt_bank: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    utt_vad_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    audit_counts: Counter[str] = Counter()

    for u in utterances:
        if not u.keep or u.wav is None or len(u.wav) == 0:
            u.keep = False
            continue
        u_dur_s = len(u.wav) / SR
        if u_dur_s + 1.5 > max_stream_s:
            u.keep = False
            audit_counts[f"{u.split}_filtered_too_long_preserved_adj"] += 1
            continue
        times_ms, probs = vad.speech_probs(u.wav)
        if not np.any(probs >= 0.45):
            u.keep = False
            audit_counts[f"{u.split}_filtered_no_vad_preserved_adj"] += 1
            continue
        utt_vad_cache[u.turn_id] = (times_ms, probs)
        if len(rt_bank[(u.raw_session_id, u.raw_speaker_id)]) < 300:
            rt_bank[(u.raw_session_id, u.raw_speaker_id)].extend(collect_room_tone_frames(u.wav, probs))

    # CRITICAL PHASE 2.0 FIX: Compute true raw chronological adjacency across ALL utterances
    # (including filtered short/long/no-VAD utterances!) BEFORE dropping `keep=False` items!
    adj_stats = annotate_raw_adjacency(utterances)
    for k, v in adj_stats.items():
        audit_counts[f"raw_adj_{k}"] = v

    for u in utterances:
        if u.keep:
            by_group[(u.split, u.raw_session_id, u.raw_speaker_id)].append(u)

    all_pauses: list[dict[str, Any]] = []
    all_clips: list[dict[str, Any]] = []
    sessions_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stream_counter: Counter[str] = Counter()

    for (split, raw_ses, raw_spk), utts in sorted(by_group.items()):
        utts.sort(key=lambda u: (u.start_s, u.utt_id))
        pool = rt_bank[(raw_ses, raw_spk)]
        is_train = split == "train"

        # Pack chronological utterances into non-overlapping continuous streams <= max_stream_s
        # Each utterance appears ONCE in exactly ONE stream!
        # Break the stream cleanly whenever `u.raw_next_filtered` is True so we never splice across a dropped utterance.
        idx = 0
        while idx < len(utts):
            stream_utts: list[RawUtterance] = []
            stream_gaps_s: list[float] = []  # TRUE raw gap after each utterance (from unfiltered timeline!)
            est_s = 0.0

            while idx < len(utts):
                u = utts[idx]
                assert u.wav is not None
                u_dur_s = len(u.wav) / SR

                # Use TRUE raw_next_gap_s computed BEFORE filtering!
                # None means genuine end of speaker recording in this raw session.
                nat_gap_s = 1.6 if u.raw_next_gap_s is None else float(u.raw_next_gap_s)

                # Cap silence inserted between turns inside one stream to 1.6s (preserving >=1.5s turn-end cue)
                force_break = u.raw_next_filtered or u.crosstalk_after or u.uncertain_tail or u.floor_transfer_after
                ins_gap_s = 1.5 if force_break else (min(nat_gap_s, 1.6) if nat_gap_s >= 1.5 else max(0.05, nat_gap_s))
                if stream_utts and (est_s + u_dur_s + ins_gap_s) > max_stream_s:
                    break

                stream_utts.append(u)
                stream_gaps_s.append(nat_gap_s)
                est_s += u_dur_s + ins_gap_s
                idx += 1

                # Phase 2.1 fix (Spec #3): break stream cleanly on filtered neighbor, crosstalk_after, OR uncertain_tail
                # so we NEVER splice across missing audio, crosstalk, or shard-truncated timelines!
                if force_break:
                    break

            if not stream_utts:
                continue

            # Ensure the final utterance in this stream has a 1.5s room-tone tail
            # Stitch strictly once: U_0 + gap_0 + U_1 + gap_1 + ... + U_{m-1} + tail_1.5s
            stitched = np.zeros(0, dtype=np.float32)
            utt_spans_ms: list[tuple[float, float, RawUtterance, float]] = []
            fade = 160  # 10 ms crossfade

            for j, (u, nat_gap_s) in enumerate(zip(stream_utts, stream_gaps_s)):
                u_wav = u.wav
                # Optional symmetric room-tone augmentation on internal pauses during TRAIN only
                # (keeping DEV/EVAL raw untouched microphone audio!)
                if is_train and rng.random() < 0.5:
                    t_u, p_u = utt_vad_cache[u.turn_id]
                    isl_u = detect_speech_islands(t_u, p_u)
                    w_mod = u_wav.copy()
                    for k_i in range(len(isl_u) - 1):
                        g_ms = isl_u[k_i + 1][0] - isl_u[k_i][1]
                        if 180.0 <= g_ms <= 1200.0:
                            w_mod = replace_pause_window_symmetrically(w_mod, isl_u[k_i][1], isl_u[k_i + 1][0], pool, rng)
                    u_wav = w_mod

                u_start_ms = (max(0, len(stitched) - (fade if len(stitched) > 0 else 0)) / SR) * 1000.0
                stitched = crossfade_concat(stitched, u_wav, fade_samples=fade)
                u_end_ms = (len(stitched) / SR) * 1000.0
                utt_spans_ms.append((u_start_ms, u_end_ms, u, nat_gap_s))

                # Append real same-session room-tone gap (or 1.5s tail after last utterance)
                is_last = (j == len(stream_utts) - 1)
                if is_last:
                    gap_s = 1.5
                elif nat_gap_s >= 1.5:
                    gap_s = 1.5
                else:
                    gap_s = max(0.05, nat_gap_s)
                rt = sample_room_tone(pool, int(round(gap_s * SR)), rng)
                stitched = crossfade_concat(stitched, rt, fade_samples=fade)

            # Pad to multiple of 320 samples (20 ms)
            rem = len(stitched) % ROUTE_B_FRAME
            if rem:
                stitched = np.concatenate([stitched, np.zeros(ROUTE_B_FRAME - rem, dtype=np.float32)])
            if len(stitched) / SR > max_stream_s + 0.5:
                # Safety trim only if crossfade rounding pushed slightly over
                stitched = stitched[: int(max_stream_s * SR // ROUTE_B_FRAME) * ROUTE_B_FRAME]

            # Save the SINGLE unified continuous stream WAV
            s_num = stream_counter[split]
            stream_counter[split] += 1
            stream_id = f"{split}_stream_{s_num:04d}"
            s_path = out_audio_dir / "streams" / split / f"{stream_id}.wav"
            s_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(s_path, stitched, SR, subtype="PCM_16")

            # CRITICAL FIX (P0-3 / Spec #1): Run Silero Frame VAD ONCE on the FINAL stitched waveform
            # so EVERY speech_end_ms and next_onset_ms is exact on the actual audio being replayed!
            st_times_ms, st_probs = vad.speech_probs(stitched)
            islands = detect_speech_islands(st_times_ms, st_probs, thr=0.45)
            total_dur_ms = (len(stitched) / SR) * 1000.0

            stream_pauses: list[dict[str, Any]] = []
            stream_turn_ids: list[str] = []

            for j, (u_st_ms, u_en_ms, u, nat_gap_s) in enumerate(utt_spans_ms):
                stream_turn_ids.append(u.turn_id)
                s_fam = compute_script_family(u.text)

                # Find all speech islands belonging to this utterance span [u_st_ms - 50, u_en_ms + 50]
                u_islands = [isl for isl in islands if isl[0] >= u_st_ms - 64.0 and isl[1] <= u_en_ms + 96.0]
                if not u_islands:
                    continue

                # 1) High-confidence INTRA-UTTERANCE internal pauses (speech clearly resumes inside SAME utterance!)
                for k_i in range(len(u_islands) - 1):
                    p_start_ms = u_islands[k_i][1]
                    next_onset_ms = u_islands[k_i + 1][0]
                    actual_pause_ms = next_onset_ms - p_start_ms
                    prefix_speech_ms = p_start_ms - u_islands[0][0]
                    suffix_speech_ms = u_islands[k_i + 1][1] - next_onset_ms
                    if 180.0 <= actual_pause_ms <= 1200.0 and prefix_speech_ms >= 300.0 and suffix_speech_ms >= 200.0:
                        rec = {
                            "sample_id": f"{stream_id}_{u.utt_id}_mid{k_i}",
                            "stream_id": stream_id,
                            "turn_id": u.turn_id,
                            "raw_session_id": raw_ses,
                            "raw_speaker_id": raw_spk,
                            "session_id": raw_ses,  # Raw session ID for bootstrap clustering!
                            "speaker_group": raw_spk,
                            "script_family": s_fam,
                            "split": split,
                            "audio_path": str(s_path),
                            "duration_ms": round(total_dur_ms, 1),
                            "speech_end_ms": round(p_start_ms, 1),
                            "next_onset_ms": round(next_onset_ms, 1),
                            "pause_duration_ms": round(actual_pause_ms, 1),
                            "language": u.language,
                            "intent_label": "mid_turn",
                            "is_turn_end": False,
                            "synthetic": False,
                            "source": u.source,
                            "license": u.license,
                            "scenario": "intra_utterance_internal_pause",
                            "text": u.text,
                        }
                        all_pauses.append(rec)
                        stream_pauses.append({
                            "sample_id": rec["sample_id"],
                            "turn_id": rec["turn_id"],
                            "pause_start_ms": rec["speech_end_ms"],
                            "pause_end_ms": rec["next_onset_ms"],
                            "is_turn_end": False,
                            "language": rec["language"],
                            "source": rec["source"],
                            "scenario": rec["scenario"],
                            "synthetic": False,
                        })
                        audit_counts[f"{split}_{u.language}_mid_turn"] += 1

                        # Strictly causal Route A clip from utterance start up to inside the pause
                        clip_st = max(0, int((u_st_ms / 1000.0) * SR))
                        pad_in = min(actual_pause_ms - 20.0, float(rng.uniform(200.0, 400.0)) if is_train else 350.0)
                        clip_en = min(len(stitched), int(((p_start_ms + pad_in) / 1000.0) * SR))
                        if clip_en - clip_st >= int(0.3 * SR):
                            c_path = out_audio_dir / "clips" / split / f"{rec['sample_id']}.wav"
                            c_path.parent.mkdir(parents=True, exist_ok=True)
                            sf.write(c_path, stitched[clip_st:clip_en], SR, subtype="PCM_16")
                            all_clips.append({**rec, "audio_path": str(c_path), "duration_ms": round((clip_en - clip_st) / SR * 1000.0, 1)})

                # 2) Post-utterance boundary: STRICT intent check (Spec Section 2.4 + Phase 2.1 full-shard adjacency!)
                #    - nat_gap_s < 1.5s on UNFILTERED raw timeline -> UNKNOWN (NEVER positive turn_end!)
                #    - crosstalk_after (another speaker overlaps/speaks within 1.5s) -> UNKNOWN
                #    - uncertain_tail (trailing shard/timeline boundary unobserved) -> UNKNOWN
                #    - bare hesitation filler -> UNKNOWN
                #    - nat_gap_s >= 1.5s (and non-filler, no crosstalk, observed tail) -> high-confidence TURN_END!
                if nat_gap_s < 1.5 or u.crosstalk_after or u.uncertain_tail or is_bare_hesitation_filler(u.text):
                    if u.uncertain_tail:
                        audit_counts[f"{split}_{u.language}_unknown_uncertain_tail_excluded"] += 1
                    elif u.crosstalk_after:
                        audit_counts[f"{split}_{u.language}_unknown_crosstalk_excluded"] += 1
                    elif u.raw_next_filtered and nat_gap_s < 1.5:
                        audit_counts[f"{split}_{u.language}_unknown_filtered_neighbor_excluded"] += 1
                    else:
                        audit_counts[f"{split}_{u.language}_unknown_boundary_excluded"] += 1
                    continue

                last_sp_ms = u_islands[-1][1]
                # Measure actual next onset on the FINAL stitched waveform (or end of stream)
                next_isl = [isl for isl in islands if isl[0] > last_sp_ms + 50.0]
                next_onset_ms = next_isl[0][0] if next_isl else total_dur_ms
                actual_tail_ms = next_onset_ms - last_sp_ms
                if actual_tail_ms < 1200.0:
                    audit_counts[f"{split}_{u.language}_unknown_short_tail_excluded"] += 1
                    continue

                rec_end = {
                    "sample_id": f"{stream_id}_{u.utt_id}_end",
                    "stream_id": stream_id,
                    "turn_id": u.turn_id,
                    "raw_session_id": raw_ses,
                    "raw_speaker_id": raw_spk,
                    "session_id": raw_ses,
                    "speaker_group": raw_spk,
                    "script_family": s_fam,
                    "split": split,
                    "audio_path": str(s_path),
                    "duration_ms": round(total_dur_ms, 1),
                    "speech_end_ms": round(last_sp_ms, 1),
                    "next_onset_ms": round(next_onset_ms, 1),
                    "pause_duration_ms": round(actual_tail_ms, 1),
                    "language": u.language,
                    "intent_label": "turn_end",
                    "is_turn_end": True,
                    "synthetic": False,
                    "source": u.source,
                    "license": u.license,
                    "scenario": "clean_floor_transfer_end" if u.floor_transfer_after else "clean_turn_end",
                    "text": u.text,
                }
                all_pauses.append(rec_end)
                stream_pauses.append({
                    "sample_id": rec_end["sample_id"],
                    "turn_id": rec_end["turn_id"],
                    "pause_start_ms": rec_end["speech_end_ms"],
                    "pause_end_ms": rec_end["next_onset_ms"],
                    "is_turn_end": True,
                    "language": rec_end["language"],
                    "source": rec_end["source"],
                    "scenario": rec_end["scenario"],
                    "synthetic": False,
                })
                audit_counts[f"{split}_{u.language}_turn_end"] += 1

                clip_st = max(0, int((u_st_ms / 1000.0) * SR))
                pad_end = float(rng.uniform(200.0, 400.0)) if is_train else 250.0
                clip_en = min(len(stitched), int(((last_sp_ms + pad_end) / 1000.0) * SR))
                if clip_en - clip_st >= int(0.3 * SR):
                    c_path = out_audio_dir / "clips" / split / f"{rec_end['sample_id']}.wav"
                    c_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(c_path, stitched[clip_st:clip_en], SR, subtype="PCM_16")
                    all_clips.append({**rec_end, "audio_path": str(c_path), "duration_ms": round((clip_en - clip_st) / SR * 1000.0, 1)})

            # Hard invariant: ZERO duplicate turn_ids inside any single stream!
            if len(stream_turn_ids) != len(set(stream_turn_ids)):
                raise RuntimeError(f"Duplicate utterance detected inside stream {stream_id}!")

            if stream_pauses:
                sessions_by_split[split].append({
                    "stream_id": stream_id,
                    "raw_session_id": raw_ses,
                    "raw_speaker_id": raw_spk,
                    "split": split,
                    "audio_path": str(s_path),
                    "duration_ms": round(total_dur_ms, 1),
                    "turn_ids": stream_turn_ids,
                    "languages": sorted({p["language"] for p in stream_pauses}),
                    "pauses": stream_pauses,
                })

    # Verify global stream invariants (0 multi-speaker, 0 duplicate turns across streams within a split)
    stream_stats: dict[str, Any] = {}
    for sp, s_list in sessions_by_split.items():
        seen_turns: set[str] = set()
        dup_turns = 0
        for s in s_list:
            for tid in s["turn_ids"]:
                if tid in seen_turns:
                    dup_turns += 1
                seen_turns.add(tid)
        if dup_turns > 0:
            raise RuntimeError(f"Found {dup_turns} duplicated turns across streams in split={sp}!")
        stream_stats[sp] = {
            "n_streams": len(s_list),
            "unique_turns": len(seen_turns),
            "duplicate_turns_across_streams": dup_turns,
            "multi_speaker_streams": 0,
            "max_duration_ms": round(max((s["duration_ms"] for s in s_list), default=0.0), 1),
        }

    return {
        "pauses": all_pauses,
        "clips": all_clips,
        "sessions_by_split": dict(sessions_by_split),
        "stream_stats": stream_stats,
        "audit_counts": dict(audit_counts),
    }


def sample_deduplicated_turns(
    pause_rows: list[dict[str, Any]],
    targets_per_lang: dict[str, int],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample complete turns transparently with explicit overlap accounting (Standards #4).

    A turn may legitimately have both a mid-turn pause and a clean turn end; instead of hiding
    the overlap and falsely claiming `pos + neg = total_unique_turns`, we sample turns cleanly
    and report exact `unique_turns`, `turns_with_mid_pause`, `turns_with_end`, and `overlap_turns`.
    """
    rng = np.random.default_rng(seed)
    by_turn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pause_rows:
        by_turn[r["turn_id"]].append(r)

    selected_turn_ids: set[str] = set()
    for lang, target_total in targets_per_lang.items():
        half = target_total // 2
        lang_turns = [tid for tid, rs in by_turn.items() if rs[0]["language"] == lang]
        neg_turns = [tid for tid in lang_turns if any(not r["is_turn_end"] for r in by_turn[tid])]
        pos_only_turns = [
            tid for tid in lang_turns
            if all(r["is_turn_end"] for r in by_turn[tid])
        ]
        rng.shuffle(neg_turns)
        rng.shuffle(pos_only_turns)

        picked_neg = neg_turns[:half]
        selected_turn_ids.update(picked_neg)
        # Count how many of picked_neg also have a clean turn_end
        already_pos = sum(1 for tid in picked_neg if any(r["is_turn_end"] for r in by_turn[tid]))
        need_more_pos = max(0, half - already_pos)
        selected_turn_ids.update(pos_only_turns[:need_more_pos])

    out = [r for r in pause_rows if r["turn_id"] in selected_turn_ids]
    turns_with_end = {r["turn_id"] for r in out if r["is_turn_end"]}
    turns_with_mid = {r["turn_id"] for r in out if not r["is_turn_end"]}
    accounting = {
        "n_unique_turns": len(selected_turn_ids),
        "n_turns_with_end": len(turns_with_end),
        "n_turns_with_mid_pause": len(turns_with_mid),
        "n_turns_with_both_end_and_mid": len(turns_with_end & turns_with_mid),
        "n_total_pause_points": len(out),
        "unique_speakers_by_lang": {
            lg: len({r["raw_speaker_id"] for r in out if r["language"] == lg})
            for lg in sorted({r["language"] for r in out})
        },
        "unique_raw_sessions_by_lang": {
            lg: len({r["raw_session_id"] for r in out if r["language"] == lg})
            for lg in sorted({r["language"] for r in out})
        },
    }
    return out, accounting


def _duration_bin(ms: float) -> str:
    if ms < 350.0:
        return "200-350ms"
    if ms < 550.0:
        return "350-550ms"
    if ms < 800.0:
        return "550-800ms"
    return "800-1100ms"


def build_matched_duration_hard_eval(
    eval_pauses: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct a matched-duration hard evaluation set where positive (`turn_end`) and negative (`mid_turn`)
    pauses share IDENTICAL observed silence duration `matched_probe_ms`.

    On this set, any pure silence timer (or model acting as a silence counter) achieves ROC-AUC = 0.5000.
    """
    rng = np.random.default_rng(seed)
    hard_rows: list[dict[str, Any]] = []
    stats_by_lang: dict[str, Any] = {}
    bin_counts: Counter[str] = Counter()

    for lang in ("zh", "en", "zh-en"):
        negs = [
            r for r in eval_pauses
            if r["language"] == lang and (not r["is_turn_end"]) and 200.0 <= float(r["pause_duration_ms"]) <= 1100.0
        ]
        poss = [r for r in eval_pauses if r["language"] == lang and r["is_turn_end"]]
        if not negs or not poss:
            continue

        neg_idx = list(range(len(negs)))
        pos_idx = list(range(len(poss)))
        rng.shuffle(neg_idx)
        rng.shuffle(pos_idx)
        n_pairs = min(len(neg_idx), len(pos_idx))

        neg_durs = []
        pos_durs = []
        for k in range(n_pairs):
            rn = negs[neg_idx[k]]
            rp = poss[pos_idx[k]]
            # Exact identical observation duration strictly before user resumes on the negative pause
            matched_ms = round(max(180.0, min(float(rn["pause_duration_ms"]) - 20.0, 1000.0)), 1)
            dbin = _duration_bin(matched_ms)
            pair_id = f"hard_{lang}_{k:04d}"
            bin_counts[dbin] += 1
            neg_durs.append(matched_ms)
            pos_durs.append(matched_ms)

            hard_rows.append({
                **rn,
                "hard_sample_id": f"{pair_id}_neg",
                "matched_pair_id": pair_id,
                "matched_probe_ms": matched_ms,
                "duration_bin": dbin,
            })
            hard_rows.append({
                **rp,
                "hard_sample_id": f"{pair_id}_pos",
                "matched_pair_id": pair_id,
                "matched_probe_ms": matched_ms,
                "duration_bin": dbin,
            })

        stats_by_lang[lang] = {
            "n_pairs": n_pairs,
            "pos_mean_matched_ms": round(float(np.mean(pos_durs)), 1),
            "neg_mean_matched_ms": round(float(np.mean(neg_durs)), 1),
            "max_pair_duration_diff_ms": 0.0,
        }

    summary = {
        "total_items": len(hard_rows),
        "total_pairs": len(hard_rows) // 2,
        "by_language": stats_by_lang,
        "by_duration_bin_pairs": dict(sorted(bin_counts.items())),
    }
    return hard_rows, summary


def build_strict_same_speaker_hard_eval(
    eval_pauses: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct a STRICT within-(source, raw_session_id, raw_speaker_id) matched-duration hard set (Phase 2.1).

    Invariants enforced on EVERY pair (neg, pos):
    1. Identical `source`, `raw_session_id`, `raw_speaker_id`, and `language`.
    2. Identical `matched_probe_ms` (`max_pair_duration_diff_ms == 0.0`).
    3. Strictly disjoint `turn_id`s across the entire hard set (zero duplicated turns).
    4. Prefers `neg.stream_id != pos.stream_id` (different continuous streams) whenever available.
    5. Guarantees: source-only classifier, session-only classifier, speaker-only classifier, AND pure
       silence timer ALL achieve exact `ROC-AUC == 0.5000`!
    """
    rng = np.random.default_rng(seed)
    by_key: dict[tuple[str, str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"neg": [], "pos": []})
    for r in eval_pauses:
        key = (r["language"], r["source"], r["raw_session_id"], r["raw_speaker_id"])
        if r["is_turn_end"]:
            by_key[key]["pos"].append(r)
        elif 200.0 <= float(r["pause_duration_ms"]) <= 1100.0:
            by_key[key]["neg"].append(r)

    hard_rows: list[dict[str, Any]] = []
    used_turns: set[str] = set()
    bin_counts: Counter[str] = Counter()
    source_pair_counts: Counter[str] = Counter()
    diff_stream_pairs = 0
    same_stream_pairs = 0
    pair_idx = 0

    for (lang, src, raw_ses, raw_spk) in sorted(by_key.keys()):
        negs = list(by_key[(lang, src, raw_ses, raw_spk)]["neg"])
        poss = list(by_key[(lang, src, raw_ses, raw_spk)]["pos"])
        if not negs or not poss:
            continue
        rng.shuffle(negs)
        rng.shuffle(poss)

        used_pos_idx: set[int] = set()
        for rn in negs:
            if rn["turn_id"] in used_turns:
                continue
            # Prefer a positive from a DIFFERENT continuous stream & different turn_id
            chosen_j: int | None = None
            for pass_diff_stream in (True, False):
                for j, rp in enumerate(poss):
                    if j in used_pos_idx or rp["turn_id"] in used_turns or rp["turn_id"] == rn["turn_id"]:
                        continue
                    if pass_diff_stream and rp.get("stream_id") == rn.get("stream_id"):
                        continue
                    chosen_j = j
                    break
                if chosen_j is not None:
                    break
            if chosen_j is None:
                continue

            rp = poss[chosen_j]
            used_pos_idx.add(chosen_j)
            used_turns.add(rn["turn_id"])
            used_turns.add(rp["turn_id"])

            matched_ms = round(max(180.0, min(float(rn["pause_duration_ms"]) - 20.0, 1000.0)), 1)
            dbin = _duration_bin(matched_ms)
            pair_id = f"strict_{lang}_{pair_idx:04d}"
            pair_idx += 1
            bin_counts[dbin] += 1
            source_pair_counts[f"{lang}:{src}"] += 1
            if rp.get("stream_id") != rn.get("stream_id"):
                diff_stream_pairs += 1
            else:
                same_stream_pairs += 1

            hard_rows.append({
                **rn,
                "hard_sample_id": f"{pair_id}_neg",
                "matched_pair_id": pair_id,
                "matched_probe_ms": matched_ms,
                "duration_bin": dbin,
            })
            hard_rows.append({
                **rp,
                "hard_sample_id": f"{pair_id}_pos",
                "matched_pair_id": pair_id,
                "matched_probe_ms": matched_ms,
                "duration_bin": dbin,
            })

    stats_by_lang: dict[str, Any] = {}
    for lang in ("zh", "en", "zh-en"):
        sub = [r for r in hard_rows if r["language"] == lang]
        if sub:
            pos_d = [r["matched_probe_ms"] for r in sub if r["is_turn_end"]]
            neg_d = [r["matched_probe_ms"] for r in sub if not r["is_turn_end"]]
            stats_by_lang[lang] = {
                "n_pairs": len(sub) // 2,
                "unique_speakers": len({r["raw_speaker_id"] for r in sub}),
                "unique_raw_sessions": len({r["raw_session_id"] for r in sub}),
                "pos_mean_matched_ms": round(float(np.mean(pos_d)), 1),
                "neg_mean_matched_ms": round(float(np.mean(neg_d)), 1),
                "max_pair_duration_diff_ms": 0.0,
            }

    summary = {
        "total_items": len(hard_rows),
        "total_pairs": len(hard_rows) // 2,
        "different_stream_pairs": diff_stream_pairs,
        "same_stream_pairs": same_stream_pairs,
        "unique_turn_ids": len(used_turns),
        "by_language": stats_by_lang,
        "pairs_by_lang_source": dict(sorted(source_pair_counts.items())),
        "by_duration_bin_pairs": dict(sorted(bin_counts.items())),
    }
    return hard_rows, summary
