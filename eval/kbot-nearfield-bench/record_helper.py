#!/usr/bin/env python3
"""Interactive 16 kHz mono WAV nearfield recorder for KBot eval benchmark.

Run cleanly without polluting global Python:
    uv run --with sounddevice --with numpy python eval/kbot-nearfield-bench/record_helper.py \
        --speaker spk01 --mic "desktop-mic" --env "office-quiet" --resume

All audio files are stored under `eval/kbot-nearfield-bench/recordings/` (gitignored).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16000
CHANNELS = 1
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS = BENCH_DIR / "prompts_v1.jsonl"
DEFAULT_OUT = BENCH_DIR / "recordings"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_wav_pcm16(path: Path, samples_f32: Any, sample_rate: int = SAMPLE_RATE) -> float:
    import numpy as np

    clipped = np.clip(samples_f32.reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return len(pcm16) / float(sample_rate)


def record_clip_interactive(sample_rate: int = SAMPLE_RATE) -> Any:
    import numpy as np
    import sounddevice as sd

    chunks: list[Any] = []

    def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            print(f"  [audio warning] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    input("  按 [Enter] 开始录音...")
    with sd.InputStream(
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype="float32",
        callback=callback,
    ):
        input("  录音中... 说完后按 [Enter] 结束 ")
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def load_prompts(path: Path, category: str | None = None) -> list[dict[str, Any]]:
    items = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if category:
        items = [x for x in items if x.get("category") == category]
    return items


def load_existing_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["id"])] = row
    return out


def save_manifest(manifest_path: Path, rows: dict[str, dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for key in sorted(rows.keys()):
            f.write(json.dumps(rows[key], ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record 16 kHz mono nearfield eval clips")
    parser.add_argument("--speaker", required=True, help="Anonymous speaker ID (e.g. spk01)")
    parser.add_argument("--mic", default="default-mic", help="Microphone label")
    parser.add_argument("--env", default="quiet-room", help="Acoustic environment label")
    parser.add_argument(
        "--consent",
        default="self_authored_commercial_ok",
        help="Consent tag recorded in local manifest",
    )
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--category", default=None, help="Filter to a single category")
    parser.add_argument("--resume", action="store_true", help="Skip prompts already recorded")
    parser.add_argument("--limit", type=int, default=None, help="Max clips to record this session")
    args = parser.parse_args(argv)

    try:
        import numpy  # noqa: F401
        import sounddevice  # noqa: F401
    except ImportError:
        print(
            "Missing optional audio dependencies (sounddevice / numpy).\n"
            "Run via uv without polluting your environment:\n"
            "  uv run --with sounddevice --with numpy python eval/kbot-nearfield-bench/record_helper.py "
            f"--speaker {args.speaker} --resume",
            file=sys.stderr,
        )
        return 2

    items = load_prompts(args.prompts, args.category)
    spk_dir = args.out_dir / args.speaker
    manifest_path = spk_dir / "manifest.jsonl"
    existing = load_existing_manifest(manifest_path)

    recorded_this_run = 0
    total = len(items)
    print(f"Loaded {total} prompts (already recorded for {args.speaker}: {len(existing)})")
    print("Controls after each take: [Enter]=accept, r=redo, s=skip, q=quit\n")

    for idx, item in enumerate(items, start=1):
        pid = item["id"]
        if args.resume and pid in existing:
            continue
        if args.limit is not None and recorded_this_run >= args.limit:
            break

        print("=" * 72)
        print(f"[{idx}/{total}] id={pid}  category={item['category']}")
        if item.get("text"):
            print(f"  朗读文本: {item['text']}")
        else:
            print("  朗读文本: <无有效人声 / 静音或纯噪声>")
        if item.get("notes"):
            print(f"  录制提示: {item['notes']}")

        while True:
            samples = record_clip_interactive(SAMPLE_RATE)
            wav_path = spk_dir / f"{pid}.wav"
            dur = write_wav_pcm16(wav_path, samples, SAMPLE_RATE)
            print(f"  已保存 {dur:.2f}s -> {wav_path.name}")
            cmd = input("  确认保存? [Enter=通过 / r=重录 / s=跳过 / q=退出]: ").strip().lower()
            if cmd == "r":
                continue
            if cmd == "s":
                wav_path.unlink(missing_ok=True)
                break
            if cmd == "q":
                wav_path.unlink(missing_ok=True)
                save_manifest(manifest_path, existing)
                print(f"\n已保存进度到 {manifest_path}（本次新增 {recorded_this_run} 条）")
                return 0

            existing[pid] = {
                "id": pid,
                "category": item["category"],
                "text": item.get("text", ""),
                "terms": item.get("terms", []),
                "kws_label": item.get("kws_label"),
                "speaker_id": args.speaker,
                "mic": args.mic,
                "env": args.env,
                "consent": args.consent,
                "source_id": "kbot_self_recorded",
                "split": "eval",
                "audio_path": str(wav_path.relative_to(BENCH_DIR)).replace("\\", "/"),
                "sample_rate": SAMPLE_RATE,
                "duration_sec": round(dur, 3),
                "sha256": sha256_file(wav_path),
                "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            save_manifest(manifest_path, existing)
            recorded_this_run += 1
            break

    print(f"\n录制完成！本次新增 {recorded_this_run} 条，总计 {len(existing)} 条 -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
