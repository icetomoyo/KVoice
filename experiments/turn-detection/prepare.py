"""Entrypoint: prepare.py — Phase 2.0 unified single-timeline dataset builder.

Phase 2.0 upgrades:
1. Preserves ALL filtered short/long/non-target utterances' raw `[start_s, end_s]` timestamps BEFORE
   running `annotate_raw_adjacency()` so dropping a short clip NEVER fabricates fake `>= 1.5s` turn ends.
2. Integrates `AISHELL/AISHELL-4` (Apache-2.0 real Mandarin multi-speaker meetings with Praat TextGrid
   timestamps) with strict single-speaker & crosstalk-free filtering to raise Mandarin eval coverage
   from 2 speakers to ~20+ independent speakers.
3. Constructs `eval_hard_matched_pauses.jsonl` where positive (`turn_end`) and negative (`mid_turn`)
   pauses share identical observed silence durations (`matched_probe_ms`) so a silence timer gets 0.50 AUC.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

from kvoice_td.baselines import SileroFrameVad
from kvoice_td.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    collect_env_metadata,
    ensure_dirs,
    load_config,
    set_seed,
    write_json,
    write_jsonl,
)
from kvoice_td.features import SR
from kvoice_td.timeline import (
    RawUtterance,
    build_matched_duration_hard_eval,
    build_strict_same_speaker_hard_eval,
    build_unified_timelines,
    compute_script_family,
    parse_praat_textgrid,
    remove_cross_split_script_overlaps,
    sample_deduplicated_turns,
    verify_three_axis_isolation,
)
from replay import ensure_baseline_models, ensure_replay_bundle

_ASCEND_TS_RE = re.compile(r"ses(\d+)_spk(\d+)_L\d+_([0-9]+\.[0-9]+)_([0-9]+\.[0-9]+)\.wav$", re.IGNORECASE)


def to_mono_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    x = x.reshape(-1)
    if orig_sr != SR and len(x) > 0:
        g = int(np.gcd(SR, orig_sr))
        x = resample_poly(x, SR // g, orig_sr // g).astype(np.float32)
    return np.clip(x, -1.0, 1.0)


def decode_audio_struct(audio_obj: Any) -> tuple[np.ndarray, int]:
    if isinstance(audio_obj, dict):
        if audio_obj.get("bytes") is not None:
            arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            return arr, int(sr)
        if audio_obj.get("array") is not None:
            return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj["sampling_rate"])
        if audio_obj.get("path"):
            arr, sr = sf.read(audio_obj["path"], dtype="float32")
            return arr, int(sr)
    raise ValueError(f"Unsupported audio object format: {type(audio_obj)}")


def iter_hf_parquet(repo: str, revision: str, filenames: list[str]) -> Iterator[dict[str, Any]]:
    for fn in filenames:
        print(f"[prepare] Reading {repo}/{fn} ...", flush=True)
        local_p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, revision=revision)
        pf = pq.ParquetFile(local_p)
        cols = pf.schema_arrow.names
        for batch in pf.iter_batches(batch_size=256):
            d = batch.to_pydict()
            n = len(d[cols[0]])
            for i in range(n):
                yield {c: d[c][i] for c in cols}


def normalize_lang(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if s in ("zh", "zho", "zh-cn", "cmn", "mandarin", "chinese"):
        return "zh"
    if s in ("en", "eng", "english"):
        return "en"
    if s in ("mixed", "zh-en", "cs", "code-switching", "zh_en"):
        return "zh-en"
    return s or "unknown"


def stable_hash_split(key: str, dev_frac: float = 0.15) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "dev" if h < dev_frac else "train"


def parse_ascend_utterances(cfg: dict[str, Any], train_shards: int = 2, train_only: bool = False) -> list[RawUtterance]:
    spec = cfg["datasets"]["ascend"]
    split_files = {
        "train": [f"main/train-{i:05d}-of-00003.parquet" for i in range(train_shards)],
    }
    if not train_only:
        split_files["dev"] = ["main/validation-00000-of-00001.parquet"]
        split_files["eval"] = ["main/test-00000-of-00001.parquet"]
    out: list[RawUtterance] = []
    n_kept = 0
    for role, files in split_files.items():
        for idx, ex in enumerate(iter_hf_parquet(spec["repo"], spec["revision"], files)):
            lang = normalize_lang(ex.get("language"))
            spk_num = ex.get("original_speaker_id")
            ses_num = ex.get("session_id")
            raw_spk = f"ascend:spk{spk_num}"
            raw_ses = f"ascend:spk{spk_num}_ses{ses_num}"
            utt_id = str(ex.get("id", f"{role}_{idx}")).replace("/", "_")
            p_str = str(ex.get("path") or "").replace("\\", "/")
            m = _ASCEND_TS_RE.search(p_str)
            start_s = float(m.group(3)) if m else float(idx) * 10.0
            path_dur_s = float(m.group(4)) if m else 0.0

            wav: np.ndarray | None = None
            dur_s = path_dur_s
            keep = lang in ("zh", "en", "zh-en")
            if keep:
                try:
                    arr, sr = decode_audio_struct(ex["audio"])
                    wav_cand = to_mono_16k(arr, sr)
                    dur_s = len(wav_cand) / SR
                    if 0.5 <= dur_s <= 18.0:
                        wav = wav_cand
                    else:
                        keep = False
                except Exception:
                    keep = False

            if keep:
                n_kept += 1
            # ALWAYS append to preserve true raw timeline `[start_s, end_s]` even when `keep=False`!
            out.append(RawUtterance(
                utt_id=utt_id,
                turn_id=f"{raw_ses}:{utt_id}",
                source=spec["repo"],
                license=spec["license"],
                split=role,
                raw_session_id=raw_ses,
                raw_speaker_id=raw_spk,
                language=lang if lang in ("zh", "en", "zh-en") else "zh",
                start_s=start_s,
                end_s=start_s + max(dur_s, 0.05),
                text=str(ex.get("transcription") or ""),
                wav=wav,
                keep=keep,
            ))
    print(f"[prepare] Parsed ASCEND: total_raw={len(out)}, kept={n_kept}, preserved_filtered={len(out)-n_kept}", flush=True)
    return out


def parse_ami_utterances(
    cfg: dict[str, Any],
    max_per_split: int = 800,
    multi_shard: bool = False,
    ami_train_shards: int | None = None,
    train_only: bool = False,
) -> list[RawUtterance]:
    """Parse AMI IHM with FULL-SHARD metadata adjacency (Phase 2.1 Spec #1 + Phase 2.3/3.0 multi-meeting coverage!)."""
    spec = cfg["datasets"]["ami"]
    if multi_shard or ami_train_shards is not None:
        n_tr = ami_train_shards if ami_train_shards is not None else 3
        tr_cap = max(1800, n_tr * 360)
        tr_per_m = 160 if n_tr >= 6 else 120
        split_shards = {
            "train": ([f"ihm/train-{i:05d}-of-00042.parquet" for i in range(n_tr)], True, tr_cap, tr_per_m),
        }
        if not train_only:
            split_shards["dev"] = ([f"ihm/validation-{i:05d}-of-00005.parquet" for i in range(5)], False, 1200, 80)
            split_shards["eval"] = ([f"ihm/test-{i:05d}-of-00004.parquet" for i in range(4)], False, 1200, 80)
    else:
        split_shards = {
            "train": (["ihm/train-00000-of-00042.parquet"], True, max_per_split, max_per_split),
        }
        if not train_only:
            split_shards["dev"] = (["ihm/validation-00000-of-00005.parquet"], True, max_per_split, max_per_split)
            split_shards["eval"] = (["ihm/test-00000-of-00004.parquet"], True, max_per_split, max_per_split)

    out: list[RawUtterance] = []
    n_kept = 0
    n_uncertain = 0
    for role, (shard_fns, has_incomplete_tail, role_cap, per_meeting_cap) in split_shards.items():
        local_paths = []
        meta_rows: list[tuple[int, int, str, str, float, float, str]] = []  # (shard_i, row_i, mtg, spk, beg, end, txt)
        for s_i, fn in enumerate(shard_fns):
            print(f"[prepare] Scanning full AMI metadata {spec['repo']}/{fn} ...", flush=True)
            lp = hf_hub_download(repo_id=spec["repo"], repo_type="dataset", filename=fn, revision=spec["revision"])
            local_paths.append(lp)
            md = pq.read_table(lp, columns=["meeting_id", "speaker_id", "begin_time", "end_time", "text"]).to_pydict()
            for r_i in range(len(md["meeting_id"])):
                meta_rows.append((
                    s_i, r_i, md["meeting_id"][r_i], md["speaker_id"][r_i],
                    float(md["begin_time"][r_i]), float(md["end_time"][r_i]), str(md["text"][r_i] or ""),
                ))
        if not meta_rows:
            continue

        trailing_meeting = meta_rows[-1][2] if has_incomplete_tail else None
        complete_meetings = sorted({m[2] for m in meta_rows if m[2] != trailing_meeting})

        # Select balanced contiguous chronological runs per complete meeting!
        by_mtg: dict[str, list[tuple[int, int, str, float]]] = defaultdict(list)
        for s_i, r_i, mtg, spk, beg, end, _ in meta_rows:
            if mtg in complete_meetings and 0.4 <= (end - beg) <= 15.0:
                by_mtg[mtg].append((s_i, r_i, spk, beg))
        decode_set: set[tuple[int, int]] = set()
        for mtg in complete_meetings:
            rows_m = by_mtg[mtg]
            rows_m.sort(key=lambda x: (x[2], x[3], x[0], x[1]))
            for x in rows_m[:per_meeting_cap]:
                if len(decode_set) < role_cap:
                    decode_set.add((x[0], x[1]))

        print(
            f"[prepare] AMI {role}: complete_meetings={len(complete_meetings)}, total_meta={len(meta_rows)}, "
            f"scheduled_decode={len(decode_set)}, trailing_uncertain={trailing_meeting}",
            flush=True,
        )

        # Second pass: decode ONLY `decode_set`, emit ALL rows with `keep=False, wav=None` for exact adjacency!
        for s_i, lp in enumerate(local_paths):
            pf = pq.ParquetFile(lp)
            row_i = 0
            for batch in pf.iter_batches(batch_size=256):
                bd = batch.to_pydict()
                nb = len(bd["meeting_id"])
                for j in range(nb):
                    idx = row_i
                    row_i += 1
                    raw_m = bd["meeting_id"][j]
                    m_id = f"ami:mtg:{raw_m}"
                    s_id = f"ami:spk:{bd['speaker_id'][j]}"
                    begin_s = float(bd["begin_time"][j])
                    end_s = float(bd["end_time"][j])
                    is_uncertain = (trailing_meeting is not None and raw_m == trailing_meeting)
                    if is_uncertain:
                        n_uncertain += 1

                    wav: np.ndarray | None = None
                    keep = False
                    dur_s = max(0.05, end_s - begin_s)
                    if (s_i, idx) in decode_set and not is_uncertain:
                        try:
                            arr, sr = decode_audio_struct(bd["audio"][j])
                            wav_cand = to_mono_16k(arr, sr)
                            dur_s = len(wav_cand) / SR
                            if 0.4 <= dur_s <= 15.0:
                                wav = wav_cand
                                keep = True
                                n_kept += 1
                        except Exception:
                            keep = False

                    out.append(RawUtterance(
                        utt_id=f"ami_s{s_i}_{idx}",
                        turn_id=f"{m_id}:{s_id}:s{s_i}:{idx}",
                        source=spec["repo"],
                        license=spec["license"],
                        split=role,
                        raw_session_id=m_id,
                        raw_speaker_id=s_id,
                        language="en",
                        start_s=begin_s,
                        end_s=max(end_s, begin_s + dur_s),
                        text=str(bd["text"][j] or ""),
                        wav=wav,
                        keep=keep,
                        uncertain_tail=is_uncertain,
                    ))
    print(
        f"[prepare] Parsed AMI (multi_shard={multi_shard}): total_raw={len(out)}, kept={n_kept}, "
        f"preserved_filtered={len(out)-n_kept}, trailing_meeting_uncertain={n_uncertain}",
        flush=True,
    )
    return out


def _aishell4_speaker_group(meeting_key: str) -> str:
    """Derive speaker-group prefix so distinct AISHELL-4 rooms/sessions get distinct speaker IDs
    while repeated sessions of the same room share the same speaker ID."""
    split_dir, stem = meeting_key.split("/", 1)
    m = re.match(r"(.+_R\d+)", stem)
    room_key = m.group(1) if m else stem
    return f"{split_dir}_{room_key}"


def parse_aishell4_utterances(
    cfg: dict[str, Any],
    train_meetings: int | None = None,
    dev_meetings: int | None = None,
    eval_meetings: int | None = None,
    train_only: bool = False,
) -> list[RawUtterance]:
    """Parse real multi-speaker Mandarin meetings from AISHELL/AISHELL-4 (Apache-2.0).

    - Uses channel 0 of the 8-channel FLAC (single real far-field microphone, 16 kHz).
    - Preserves ALL speaker intervals (including short/long/overlapping/noise `<%>` intervals)
      on each speaker's raw timeline so `annotate_raw_adjacency()` sees every true event.
    - Excludes overlapping speech (`keep=False`) and flags `crosstalk_after=True` whenever another
      speaker speaks within 1.5s after an utterance ends (preventing crosstalk from polluting turn_end!).
    """
    spec = cfg["datasets"]["aishell4"]
    repo = spec["repo"]
    rev = spec["revision"]
    lic = spec["license"]
    meetings_cfg = spec["meetings"]

    caps = {"train": train_meetings, "dev": dev_meetings, "eval": eval_meetings}
    out: list[RawUtterance] = []
    n_kept = 0
    n_overlap_drop = 0
    n_xtalk_after = 0

    roles_to_load = ("train",) if train_only else ("train", "dev", "eval")
    for role in roles_to_load:
        m_list = list(meetings_cfg.get(role, []))
        if caps[role] is not None:
            m_list = m_list[: caps[role]]
        for m_key in m_list:
            split_dir, stem = m_key.split("/", 1)
            tg_rel = f"{split_dir}/TextGrid/{stem}.TextGrid"
            flac_rel = f"{split_dir}/wav/{stem}.flac"
            print(f"[prepare] Loading AISHELL-4 ({role}): {stem} ...", flush=True)
            tg_local = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=tg_rel, revision=rev))
            flac_local = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=flac_rel, revision=rev))

            intervals = parse_praat_textgrid(tg_local)
            # Load channel 0 (single real microphone) and ensure 16 kHz float32
            arr, sr = sf.read(flac_local, dtype="float32")
            if arr.ndim > 1:
                arr = arr[:, 0]
            wav_full = to_mono_16k(arr, int(sr))
            del arr

            # Build list of all active speech/noise spans across ALL speakers for overlap & crosstalk checks
            active_spans = [
                (iv["speaker"], iv["xmin"], iv["xmax"])
                for iv in intervals
                if iv["text"] != ""
            ]
            spk_group = _aishell4_speaker_group(m_key)
            raw_ses = f"aishell4:{stem}"

            for idx, iv in enumerate(intervals):
                text = iv["text"]
                if not text:
                    continue
                spk = iv["speaker"]
                xmin = float(iv["xmin"])
                xmax = float(iv["xmax"])
                dur_s = xmax - xmin
                raw_spk = f"aishell4:{spk_group}:{spk}"

                # Phase 2.3 clean floor-transfer vs true overlap/interruption:
                # - Overlap during [xmin, xmax]: drop utterance (`has_overlap=True`, keep=False).
                # - Immediate cut-in within 250ms after xmax: `xtalk_after=True` (excluded from turn_end + breaks stream).
                # - Clean floor transfer (`o_min >= xmax + 0.25` and `< xmax + 1.5`): valid turn_end when same speaker
                #   remains silent >= 1.5s, AND sets `floor_transfer_after=True` so stream ALWAYS breaks cleanly!
                has_overlap = False
                xtalk_after = False
                floor_transfer_after = False
                for o_spk, o_min, o_max in active_spans:
                    if o_spk == spk:
                        continue
                    if o_min < xmax and o_max > xmin:
                        has_overlap = True
                        break
                    if o_min < xmax + 0.25 and o_max > xmax:
                        xtalk_after = True
                    elif o_min < xmax + 1.5 and o_max > xmax:
                        floor_transfer_after = True

                is_noise = ("<%>" in text) or ("<SIL>" in text)
                keep = (not has_overlap) and (not is_noise) and (0.5 <= dur_s <= 18.0)
                if has_overlap:
                    n_overlap_drop += 1
                if xtalk_after:
                    n_xtalk_after += 1

                wav_seg: np.ndarray | None = None
                if keep:
                    s0 = max(0, int(round(xmin * SR)))
                    s1 = min(len(wav_full), int(round(xmax * SR)))
                    if s1 - s0 >= int(0.5 * SR):
                        wav_seg = wav_full[s0:s1].copy()
                        n_kept += 1
                    else:
                        keep = False

                out.append(RawUtterance(
                    utt_id=f"{stem}_{spk}_{idx}",
                    turn_id=f"{raw_ses}:{spk}:{idx}",
                    source=repo,
                    license=lic,
                    split=role,
                    raw_session_id=raw_ses,
                    raw_speaker_id=raw_spk,
                    language="zh",
                    start_s=xmin,
                    end_s=xmax,
                    text=text,
                    wav=wav_seg,
                    keep=keep,
                    crosstalk_after=xtalk_after,
                    floor_transfer_after=floor_transfer_after,
                ))
            del wav_full

    print(
        f"[prepare] Parsed AISHELL-4: total_raw={len(out)}, kept={n_kept}, "
        f"overlap_dropped={n_overlap_drop}, crosstalk_after_flagged={n_xtalk_after}",
        flush=True,
    )
    return out


def extract_smart_turn_clips(
    cfg: dict[str, Any],
    audio_dir: Path,
    train_shards: int,
    train_per_lang: int,
    test_per_lang: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    audit: dict[str, Any] = {}

    def process_split(repo: str, rev: str, lic: str, key_name: str, files: list[str], cap: int, is_test: bool) -> list[dict[str, Any]]:
        picked: dict[tuple[str, int], int] = defaultdict(int)
        half = max(1, cap // 2)
        rows: list[dict[str, Any]] = []
        scanned = 0
        for ex in iter_hf_parquet(repo, rev, files):
            if all(picked[(lg, lb)] >= half for lg in ("zh", "en") for lb in (0, 1)):
                break
            scanned += 1
            lang = normalize_lang(ex.get("language"))
            lbl = 1 if ex.get("endpoint_bool") else 0
            if lang in ("zh", "en") and picked[(lang, lbl)] < half:
                try:
                    arr, sr = decode_audio_struct(ex["audio"])
                    wav = to_mono_16k(arr, sr)
                except Exception:
                    continue
                if len(wav) < int(0.2 * SR):
                    continue
                sid = str(ex.get("id", f"{key_name}_{scanned}"))
                sub_ds = str(ex.get("dataset", "unknown"))
                wav_path = audio_dir / key_name / f"{lang}_{lbl}_{sid}.wav"
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                if not wav_path.exists():
                    sf.write(wav_path, wav, SR, subtype="PCM_16")
                picked[(lang, lbl)] += 1
                text = ex.get("spoken_text") or ""
                rows.append({
                    "sample_id": f"{key_name}_{sid}",
                    "turn_id": f"st:{sid}",
                    "session_id": f"st:{sub_ds}:{sid}",
                    "raw_session_id": f"st:{sub_ds}:{sid}",
                    "raw_speaker_id": None,
                    "speaker_group": f"smart_turn_{sub_ds}",
                    "script_family": compute_script_family(text),
                    "split": "ext_test" if is_test else stable_hash_split(f"st_{sub_ds}_{sid}", 0.15),
                    "audio_path": str(wav_path),
                    "duration_ms": round(len(wav) / SR * 1000.0, 1),
                    "language": lang,
                    "is_turn_end": bool(lbl),
                    "synthetic": bool(ex.get("synthetic", True)),
                    "source": repo,
                    "license": lic,
                    "scenario": "midfiller" if ex.get("midfiller") else ("endfiller" if ex.get("endfiller") else "clip"),
                    "text": text,
                })
        audit[key_name] = {"repo": repo, "revision": rev, "scanned_rows": scanned, "extracted": {f"{l}_{b}": c for (l, b), c in sorted(picked.items())}}
        return rows

    st_tr = cfg["datasets"]["smart_turn_train"]
    st_te = cfg["datasets"]["smart_turn_test"]
    tr_rows = process_split(st_tr["repo"], st_tr["revision"], st_tr["license"], "smart_turn_train", [f"data/train-{i:05d}-of-00083.parquet" for i in range(train_shards)], train_per_lang, False)
    te_rows = process_split(st_te["repo"], st_te["revision"], st_te["license"], "smart_turn_test", ["data/train-00000-of-00010.parquet"], test_per_lang, True) if test_per_lang > 0 else []
    return audit, tr_rows, te_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Phase 2.0 unified single-timeline datasets (ASCEND + AMI + AISHELL-4)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out-subdir", type=str, default="phase2_0")
    parser.add_argument("--smart-turn-shards", type=int, default=8)
    parser.add_argument("--smart-turn-train-per-lang", type=int, default=1600)
    parser.add_argument("--smart-turn-test-per-lang", type=int, default=250)
    parser.add_argument("--ascend-train-shards", type=int, default=2)
    parser.add_argument("--ami-max-per-split", type=int, default=800)
    parser.add_argument("--ami-multi-shard", action="store_true", help="Load ALL AMI validation(5) + test(4) shards + 3 train shards for >=12 independent meetings per split")
    parser.add_argument("--ami-train-shards", type=int, default=None, help="Explicit number of AMI train shards (e.g. 10 for Phase 3.0)")
    parser.add_argument("--freeze-eval-from", type=str, default=None, help="Copy DEV/EVAL/STRICT_HARD verbatim from an existing data subdir (e.g. phase2_3) and build ONLY expanded TRAIN!")
    parser.add_argument("--aishell4-train-meetings", type=int, default=3)
    parser.add_argument("--aishell4-dev-meetings", type=int, default=2)
    parser.add_argument("--aishell4-eval-meetings", type=int, default=4)
    parser.add_argument("--exclude-sa-train", action="store_true", help="Exclude all ShareAlike (CC-BY-SA) and NonCommercial sources from training splits and assert zero SA/NC in train outputs")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    bundle_dir = ensure_replay_bundle(cfg)
    model_paths = ensure_baseline_models(cfg, bundle_dir)
    vad = SileroFrameVad(model_paths["silero_vad"], threads=1)

    out_dir = DATA_DIR / args.out_subdir
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    freeze_dir = (DATA_DIR / args.freeze_eval_from) if args.freeze_eval_from else None
    train_only = freeze_dir is not None

    st_audit, st_rows, st_ext_test = extract_smart_turn_clips(
        cfg, audio_dir, args.smart_turn_shards, args.smart_turn_train_per_lang, 0 if train_only else args.smart_turn_test_per_lang
    )
    ascend_utts = (
        []
        if (args.exclude_sa_train or args.ascend_train_shards <= 0)
        else parse_ascend_utterances(cfg, train_shards=args.ascend_train_shards, train_only=train_only)
    )
    raw_utts = (
        ascend_utts
        + parse_ami_utterances(
            cfg,
            max_per_split=args.ami_max_per_split,
            multi_shard=args.ami_multi_shard,
            ami_train_shards=args.ami_train_shards,
            train_only=train_only,
        )
        + parse_aishell4_utterances(
            cfg,
            train_meetings=args.aishell4_train_meetings,
            dev_meetings=args.aishell4_dev_meetings,
            eval_meetings=args.aishell4_eval_meetings,
            train_only=train_only,
        )
    )

    # Single unified timeline builder for ASCEND + AMI + AISHELL-4 (with raw-adjacency preservation!)
    tl = build_unified_timelines(raw_utts, vad, audio_dir, seed=seed, max_stream_s=20.0)
    real_pauses = tl["pauses"]
    real_clips = tl["clips"]

    if freeze_dir is not None:
        # Phase 3.0 FROZEN-RULER mode: copy DEV/EVAL/STRICT_HARD/EXT verbatim from `freeze_dir`
        # and filter ANY collision strictly out of TRAIN so frozen DEV/EVAL remain bit-for-bit identical!
        import shutil
        from kvoice_td.common import read_jsonl, sha256_file

        frozen_files = [
            "dev_clips.jsonl", "eval_clips.jsonl", "ext_smart_turn_test.jsonl",
            "dev_real_pauses.jsonl", "eval_real_pauses.jsonl",
            "eval_hard_strict_same_speaker.jsonl", "eval_hard_matched_pauses.jsonl",
            "sessions_dev.jsonl", "sessions_eval.jsonl",
        ]
        frozen_hashes = {}
        for fn in frozen_files:
            src_f = freeze_dir / fn
            dst_f = out_dir / fn
            shutil.copy2(src_f, dst_f)
            frozen_hashes[fn] = sha256_file(dst_f)

        dev_real_pauses = read_jsonl(out_dir / "dev_real_pauses.jsonl")
        eval_real_pauses = read_jsonl(out_dir / "eval_real_pauses.jsonl")
        eval_hard_strict = read_jsonl(out_dir / "eval_hard_strict_same_speaker.jsonl")
        dv_c = read_jsonl(out_dir / "dev_clips.jsonl")
        ev_c = read_jsonl(out_dir / "eval_clips.jsonl")

        # Collect all forbidden speaker/session/script keys from frozen DEV + EVAL + STRICT_HARD
        frozen_all_real = dev_real_pauses + eval_real_pauses + eval_hard_strict
        frozen_all_clips = dv_c + ev_c + frozen_all_real
        forb_spks = {r["raw_speaker_id"] for r in frozen_all_clips if r.get("raw_speaker_id")}
        forb_sess = {r["raw_session_id"] for r in frozen_all_clips if r.get("raw_session_id")}
        forb_sf_real = {r["script_family"] for r in frozen_all_real if r.get("script_family")}
        forb_sf_clips = {r["script_family"] for r in frozen_all_clips if r.get("script_family")}

        def _clean_train(rows: list[dict[str, Any]], forb_sf: set[str]) -> tuple[list[dict[str, Any]], int]:
            kept = [
                r for r in rows
                if r.get("split") == "train"
                and (not r.get("raw_speaker_id") or r["raw_speaker_id"] not in forb_spks)
                and (not r.get("raw_session_id") or r["raw_session_id"] not in forb_sess)
                and (not r.get("script_family") or r["script_family"] not in forb_sf)
            ]
            return kept, len(rows) - len(kept)

        tr_p, rem_tr_p = _clean_train([r for r in real_pauses if r["split"] == "train"], forb_sf_real)
        tr_c, rem_tr_c = _clean_train([r for r in (st_rows + real_clips) if r["split"] == "train"], forb_sf_clips)
        valid_tr_sids = {r["sample_id"] for r in tr_p}
        sess_train = [
            {**s, "pauses": [p for p in s["pauses"] if p["sample_id"] in valid_tr_sids]}
            for s in tl["sessions_by_split"].get("train", [])
            if s.get("raw_speaker_id") not in forb_spks and s.get("raw_session_id") not in forb_sess
        ]
        sess_train = [s for s in sess_train if s["pauses"]]

        iso_real = verify_three_axis_isolation(tr_p, dev_real_pauses, eval_real_pauses, strict_all_three=True)
        iso_strict_hard = verify_three_axis_isolation(tr_p, dev_real_pauses, eval_hard_strict, strict_all_three=True)
        iso_clips = verify_three_axis_isolation(tr_c, dv_c, ev_c, strict_all_three=True)
        print(
            f"[prepare] FROZEN-RULER ({args.freeze_eval_from}) STRICT 3-axis isolation PASSED: "
            f"train_pauses={len(tr_p)} (dropped={rem_tr_p}), train_clips={len(tr_c)} (dropped={rem_tr_c}), "
            f"train_sessions={len(sess_train)}",
            flush=True,
        )
        train_lic_clips = Counter(str(r.get("license", "")).lower() for r in tr_c)
        train_lic_pauses = Counter(str(r.get("license", "")).lower() for r in tr_p)
        train_lic_sessions = Counter(str(p.get("license", "")).lower() for s in sess_train for p in s.get("pauses", []))
        if args.exclude_sa_train:
            for name_l, cnt in (("train_clips", train_lic_clips), ("train_real_pauses", train_lic_pauses), ("sessions_train", train_lic_sessions)):
                bad = [lic for lic in cnt if ("sa" in lic) or ("nc" in lic) or ("gpl" in lic)]
                if bad:
                    raise RuntimeError(f"Zero-SA guard FAILED in {name_l}: found disallowed licenses {bad}")
            print(
                f"[prepare] ZERO-SA COMMERCIAL LICENSE AUDIT PASSED: clips={dict(train_lic_clips)}, "
                f"pauses={dict(train_lic_pauses)}, sessions={dict(train_lic_sessions)}",
                flush=True,
            )

        write_jsonl(out_dir / "train_clips.jsonl", tr_c)
        write_jsonl(out_dir / "train_real_pauses.jsonl", tr_p)
        write_jsonl(out_dir / "sessions_train.jsonl", sess_train)

        manifest = {
            "out_subdir": args.out_subdir,
            "frozen_eval_from": args.freeze_eval_from,
            "frozen_eval_sha256": frozen_hashes,
            "zero_sa_train_verified": bool(args.exclude_sa_train),
            "train_license_counts": {
                "train_clips": dict(train_lic_clips),
                "train_real_pauses": dict(train_lic_pauses),
                "sessions_train": dict(train_lic_sessions),
            },
            "env": collect_env_metadata(),
            "seed": seed,
            "isolation_real_pauses": iso_real,
            "isolation_strict_hard_eval": iso_strict_hard,
            "isolation_all_clips": iso_clips,
            "train_collisions_dropped": {"real_pauses": rem_tr_p, "all_clips": rem_tr_c},
            "stream_invariants": tl["stream_stats"],
            "intent_audit_counts": tl["audit_counts"],
            "smart_turn_audit": st_audit,
            "train_clips_count": len(tr_c),
            "train_real_pauses_count": len(tr_p),
            "train_sessions_count": len(sess_train),
            "dev_clips_count": len(dv_c),
        }
        write_json(ARTIFACTS_DIR / f"data_audit_manifest_{args.out_subdir}.json", manifest)
        print(f"[prepare] Complete! Manifest written to {ARTIFACTS_DIR / f'data_audit_manifest_{args.out_subdir}.json'}", flush=True)
        return

    # Split real pauses & remove any cross-split script_family overlap so ALL 3 axes strictly pass!
    tr_p, dv_p, ev_p, sf_removed_real = remove_cross_split_script_overlaps(
        [r for r in real_pauses if r["split"] == "train"],
        [r for r in real_pauses if r["split"] == "dev"],
        [r for r in real_pauses if r["split"] == "eval"],
    )
    all_clips = st_rows + real_clips
    tr_c, dv_c, ev_c, sf_removed_clips = remove_cross_split_script_overlaps(
        [r for r in all_clips if r["split"] == "train"],
        [r for r in all_clips if r["split"] == "dev"],
        [r for r in all_clips if r["split"] == "eval"],
    )

    # Deduplicated complete-turn sampling with transparent overlap & speaker-count disclosure
    dev_budgets = {"zh": 300, "en": 300, "zh-en": 120} if args.ami_multi_shard else {"zh": 240, "en": 160, "zh-en": 120}
    eval_budgets = {"zh": 400, "en": 350, "zh-en": 150} if args.ami_multi_shard else {"zh": 400, "en": 200, "zh-en": 150}
    dev_real_pauses, dev_acct = sample_deduplicated_turns(dv_p, dev_budgets, seed=seed)
    eval_real_pauses, eval_acct = sample_deduplicated_turns(ev_p, eval_budgets, seed=seed + 1)

    # Phase 2.1 PRIMARY hard eval: STRICT within-(source, raw_session_id, raw_speaker_id) matched-duration set!
    # Built from the FULL clean eval pool `ev_p` so we maximize same-speaker/same-session pairs across all sources!
    eval_hard_strict, hard_strict_summary = build_strict_same_speaker_hard_eval(ev_p, seed=seed + 2)
    # Also keep legacy matched-duration set for direct Phase 2.0 comparison
    eval_hard_matched, hard_summary = build_matched_duration_hard_eval(eval_real_pauses, seed=seed + 2)

    # Hard 3-axis isolation verification (ALL 3 axes must pass with 0 overlaps!)
    iso_real = verify_three_axis_isolation(tr_p, dev_real_pauses, eval_real_pauses, strict_all_three=True)
    iso_strict_hard = verify_three_axis_isolation(tr_p, dev_real_pauses, eval_hard_strict, strict_all_three=True)
    iso_clips = verify_three_axis_isolation(tr_c, dv_c, ev_c, strict_all_three=True)
    print(f"[prepare] STRICT 3-axis isolation PASSED (real+hard): speaker={iso_real['raw_speaker_id']['passed']}, "
          f"session={iso_real['raw_session_id']['passed']}, script_family={iso_real['script_family']['passed']}", flush=True)

    # Filter session pause annotations to exclude any removed script-overlap turns in dev/eval
    valid_dev_sids = {r["sample_id"] for r in dv_p}
    valid_eval_sids = {r["sample_id"] for r in ev_p}
    sess_train = tl["sessions_by_split"].get("train", [])
    sess_dev = [
        {**s, "pauses": [p for p in s["pauses"] if p["sample_id"] in valid_dev_sids]}
        for s in tl["sessions_by_split"].get("dev", [])
    ]
    sess_dev = [s for s in sess_dev if s["pauses"]]
    sess_eval = [
        {**s, "pauses": [p for p in s["pauses"] if p["sample_id"] in valid_eval_sids]}
        for s in tl["sessions_by_split"].get("eval", [])
    ]
    sess_eval = [s for s in sess_eval if s["pauses"]]

    write_jsonl(out_dir / "train_clips.jsonl", tr_c)
    write_jsonl(out_dir / "dev_clips.jsonl", dv_c)
    write_jsonl(out_dir / "eval_clips.jsonl", ev_c)
    write_jsonl(out_dir / "ext_smart_turn_test.jsonl", st_ext_test)
    write_jsonl(out_dir / "train_real_pauses.jsonl", tr_p)
    write_jsonl(out_dir / "dev_real_pauses.jsonl", dev_real_pauses)
    write_jsonl(out_dir / "eval_real_pauses.jsonl", eval_real_pauses)
    write_jsonl(out_dir / "eval_hard_strict_same_speaker.jsonl", eval_hard_strict)
    write_jsonl(out_dir / "eval_hard_matched_pauses.jsonl", eval_hard_matched)
    write_jsonl(out_dir / "sessions_train.jsonl", sess_train)
    write_jsonl(out_dir / "sessions_dev.jsonl", sess_dev)
    write_jsonl(out_dir / "sessions_eval.jsonl", sess_eval)

    manifest = {
        "out_subdir": args.out_subdir,
        "env": collect_env_metadata(),
        "seed": seed,
        "isolation_real_pauses": iso_real,
        "isolation_strict_hard_eval": iso_strict_hard,
        "isolation_all_clips": iso_clips,
        "script_overlap_removed": {"real_pauses": sf_removed_real, "all_clips": sf_removed_clips},
        "stream_invariants": tl["stream_stats"],
        "intent_audit_counts": tl["audit_counts"],
        "smart_turn_audit": st_audit,
        "dev_real_pauses_accounting": dev_acct,
        "eval_real_pauses_accounting": eval_acct,
        "eval_hard_strict_same_speaker_summary": hard_strict_summary,
        "eval_hard_matched_summary": hard_summary,
        "ext_smart_turn_test_count": len(st_ext_test),
        "train_clips_count": len(tr_c),
        "dev_clips_count": len(dv_c),
    }
    write_json(ARTIFACTS_DIR / f"data_audit_manifest_{args.out_subdir}.json", manifest)
    print(f"[prepare] Complete! Manifest written to {ARTIFACTS_DIR / f'data_audit_manifest_{args.out_subdir}.json'}", flush=True)
    print("Stream invariants:", json.dumps(tl["stream_stats"], indent=2), flush=True)
    print("Eval turn accounting:", json.dumps(eval_acct, indent=2), flush=True)
    print("STRICT same-speaker hard eval:", json.dumps(hard_strict_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
