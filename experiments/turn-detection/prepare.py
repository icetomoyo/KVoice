"""Entrypoint: prepare.py — Phase 1.6 unified single-timeline dataset builder.

Delegates all chronological stitching, final-waveform VAD onset/offset measurement,
symmetric room-tone generation, and strict intent labeling (`mid_turn` / `turn_end` / `unknown`)
to `kvoice_td/timeline.py` so ASCEND and AMI share ONE bug-free timeline implementation.

Enforces:
- 0 duplicate turns inside or across continuous streams (`duplicate_turns_across_streams == 0`)
- 0 multi-speaker streams (`multi_speaker_streams == 0`)
- Strict 3-axis isolation (`raw_speaker_id`, `raw_session_id`, AND `script_family` all `passed == True`)
- Deduplicated turn accounting + per-language unique speaker disclosure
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
    build_unified_timelines,
    compute_script_family,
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


def parse_ascend_utterances(cfg: dict[str, Any], train_shards: int = 2) -> list[RawUtterance]:
    spec = cfg["datasets"]["ascend"]
    split_files = {
        "train": [f"main/train-{i:05d}-of-00003.parquet" for i in range(train_shards)],
        "dev": ["main/validation-00000-of-00001.parquet"],
        "eval": ["main/test-00000-of-00001.parquet"],
    }
    out: list[RawUtterance] = []
    for role, files in split_files.items():
        for idx, ex in enumerate(iter_hf_parquet(spec["repo"], spec["revision"], files)):
            lang = normalize_lang(ex.get("language"))
            if lang not in ("zh", "en", "zh-en"):
                continue
            try:
                arr, sr = decode_audio_struct(ex["audio"])
                wav = to_mono_16k(arr, sr)
            except Exception:
                continue
            dur_s = len(wav) / SR
            if dur_s < 0.5 or dur_s > 18.0:
                continue

            spk_num = ex.get("original_speaker_id")
            ses_num = ex.get("session_id")
            raw_spk = f"ascend:spk{spk_num}"
            raw_ses = f"ascend:spk{spk_num}_ses{ses_num}"
            utt_id = str(ex.get("id", f"{role}_{idx}")).replace("/", "_")
            p_str = str(ex.get("path") or "").replace("\\", "/")
            m = _ASCEND_TS_RE.search(p_str)
            start_s = float(m.group(3)) if m else float(idx) * 10.0

            out.append(RawUtterance(
                utt_id=utt_id,
                turn_id=f"{raw_ses}:{utt_id}",
                source=spec["repo"],
                license=spec["license"],
                split=role,
                raw_session_id=raw_ses,
                raw_speaker_id=raw_spk,
                language=lang,
                start_s=start_s,
                end_s=start_s + dur_s,
                text=str(ex.get("transcription") or ""),
                wav=wav,
            ))
    print(f"[prepare] Parsed {len(out)} raw ASCEND utterances.", flush=True)
    return out


def parse_ami_utterances(cfg: dict[str, Any], max_per_split: int = 800) -> list[RawUtterance]:
    spec = cfg["datasets"]["ami"]
    split_files = {
        "train": ["ihm/train-00000-of-00042.parquet"],
        "dev": ["ihm/validation-00000-of-00005.parquet"],
        "eval": ["ihm/test-00000-of-00004.parquet"],
    }
    out: list[RawUtterance] = []
    for role, files in split_files.items():
        seen = 0
        for idx, ex in enumerate(iter_hf_parquet(spec["repo"], spec["revision"], files)):
            if seen >= max_per_split:
                break
            try:
                arr, sr = decode_audio_struct(ex["audio"])
                wav = to_mono_16k(arr, sr)
            except Exception:
                continue
            dur_s = len(wav) / SR
            if dur_s < 0.4 or dur_s > 15.0:
                continue
            seen += 1
            m_id = f"ami:mtg:{ex.get('meeting_id', f'm{idx}')}"
            s_id = f"ami:spk:{ex.get('speaker_id', f's{idx}')}"
            begin_s = float(ex.get("begin_time", float(idx) * 10.0))
            end_s = float(ex.get("end_time", begin_s + dur_s))
            out.append(RawUtterance(
                utt_id=f"ami_{idx}",
                turn_id=f"{m_id}:{s_id}:{idx}",
                source=spec["repo"],
                license=spec["license"],
                split=role,
                raw_session_id=m_id,
                raw_speaker_id=s_id,
                language="en",
                start_s=begin_s,
                end_s=max(end_s, begin_s + dur_s),
                text=str(ex.get("text") or ""),
                wav=wav,
            ))
    print(f"[prepare] Parsed {len(out)} raw AMI utterances.", flush=True)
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
    te_rows = process_split(st_te["repo"], st_te["revision"], st_te["license"], "smart_turn_test", ["data/train-00000-of-00010.parquet"], test_per_lang, True)
    return audit, tr_rows, te_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Phase 1.6 unified single-timeline datasets")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out-subdir", type=str, default="phase1_6")
    parser.add_argument("--smart-turn-shards", type=int, default=2)
    parser.add_argument("--smart-turn-train-per-lang", type=int, default=800)
    parser.add_argument("--smart-turn-test-per-lang", type=int, default=250)
    parser.add_argument("--ascend-train-shards", type=int, default=2)
    parser.add_argument("--ami-max-per-split", type=int, default=800)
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

    st_audit, st_rows, st_ext_test = extract_smart_turn_clips(
        cfg, audio_dir, args.smart_turn_shards, args.smart_turn_train_per_lang, args.smart_turn_test_per_lang
    )
    raw_utts = parse_ascend_utterances(cfg, train_shards=args.ascend_train_shards) + parse_ami_utterances(cfg, max_per_split=args.ami_max_per_split)

    # Single unified timeline builder for BOTH ASCEND and AMI
    tl = build_unified_timelines(raw_utts, vad, audio_dir, seed=seed, max_stream_s=20.0)
    real_pauses = tl["pauses"]
    real_clips = tl["clips"]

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
    dev_real_pauses, dev_acct = sample_deduplicated_turns(dv_p, {"zh": 160, "en": 120, "zh-en": 120}, seed=seed)
    eval_real_pauses, eval_acct = sample_deduplicated_turns(ev_p, {"zh": 300, "en": 150, "zh-en": 150}, seed=seed + 1)

    # Hard 3-axis isolation verification (ALL 3 axes must pass with 0 overlaps!)
    iso_real = verify_three_axis_isolation(tr_p, dev_real_pauses, eval_real_pauses, strict_all_three=True)
    iso_clips = verify_three_axis_isolation(tr_c, dv_c, ev_c, strict_all_three=True)
    print(f"[prepare] STRICT 3-axis isolation PASSED (real): speaker={iso_real['raw_speaker_id']['passed']}, "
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
    write_jsonl(out_dir / "sessions_train.jsonl", sess_train)
    write_jsonl(out_dir / "sessions_dev.jsonl", sess_dev)
    write_jsonl(out_dir / "sessions_eval.jsonl", sess_eval)

    manifest = {
        "out_subdir": args.out_subdir,
        "env": collect_env_metadata(),
        "seed": seed,
        "isolation_real_pauses": iso_real,
        "isolation_all_clips": iso_clips,
        "script_overlap_removed": {"real_pauses": sf_removed_real, "all_clips": sf_removed_clips},
        "stream_invariants": tl["stream_stats"],
        "intent_audit_counts": tl["audit_counts"],
        "smart_turn_audit": st_audit,
        "dev_real_pauses_accounting": dev_acct,
        "eval_real_pauses_accounting": eval_acct,
        "ext_smart_turn_test_count": len(st_ext_test),
        "train_clips_count": len(tr_c),
        "dev_clips_count": len(dv_c),
    }
    write_json(ARTIFACTS_DIR / f"data_audit_manifest_{args.out_subdir}.json", manifest)
    print(f"[prepare] Complete! Manifest written to {ARTIFACTS_DIR / f'data_audit_manifest_{args.out_subdir}.json'}", flush=True)
    print("Stream invariants:", json.dumps(tl["stream_stats"], indent=2), flush=True)
    print("Eval turn accounting:", json.dumps(eval_acct, indent=2), flush=True)


if __name__ == "__main__":
    main()
