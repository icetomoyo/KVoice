#!/usr/bin/env python3
"""Automated DATA_POLICY compliance gate for KVoice training manifests.

Validates that every dataset, teacher, base model, or synthetic source in a
manifest complies with docs/compliance/registry.json (Zero-SA, Zero-NC,
standard OSI/CC permissive licenses only, no eval-set leakage, optional
upstream LICENSE snapshot verification, and synthetic ratio bounds).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO_ROOT / "docs" / "compliance" / "registry.json"
DEFAULT_LICENSES_DIR = REPO_ROOT / "docs" / "compliance" / "licenses"


@dataclass
class GateResult:
    ok: bool
    checked_records: int
    sources_seen: dict[str, int] = field(default_factory=dict)
    teachers_seen: dict[str, int] = field(default_factory=dict)
    synthetic_records: int = 0
    synthetic_ratio: float = 0.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_records": self.checked_records,
            "sources_seen": self.sources_seen,
            "teachers_seen": self.teachers_seen,
            "synthetic_records": self.synthetic_records,
            "synthetic_ratio": round(self.synthetic_ratio, 6),
            "errors": self.errors,
            "warnings": self.warnings,
        }


def load_registry(registry_path: Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    with registry_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if manifest_path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return data["records"]
    if isinstance(data, dict) and isinstance(data.get("sources"), list):
        return [{"source_id": s} if isinstance(s, str) else s for s in data["sources"]]
    raise ValueError(f"Unsupported manifest structure in {manifest_path}")


def _check_license_string(
    license_name: str,
    allowed: set[str],
    forbidden_keywords: list[str],
) -> str | None:
    if license_name not in allowed:
        return f"license '{license_name}' is not in allowed_licenses"
    upper = license_name.upper()
    for kw in forbidden_keywords:
        token = kw.upper()
        # Check standalone token segments to avoid false positives like 'ISC' vs 'SA'
        parts = upper.replace("-", " ").replace("_", " ").split()
        if token in parts or (len(token) > 2 and token in upper):
            return f"license '{license_name}' matched forbidden keyword '{kw}'"
    return None


def validate_records(
    records: Iterable[dict[str, Any]],
    registry: dict[str, Any],
    *,
    licenses_dir: Path = DEFAULT_LICENSES_DIR,
    require_snapshots: bool = False,
    max_synthetic_ratio: float | None = None,
    allow_eval_split: bool = False,
) -> GateResult:
    approved: dict[str, Any] = registry.get("approved_sources", {})
    blocked: dict[str, Any] = registry.get("blocked_sources", {})
    allowed_licenses = set(registry.get("allowed_licenses", []))
    forbidden_keywords = list(registry.get("forbidden_license_keywords", []))

    sources_seen: dict[str, int] = {}
    teachers_seen: dict[str, int] = {}
    errors: list[str] = []
    warnings: list[str] = []
    checked = 0
    synthetic_count = 0
    seen_error_keys: set[str] = set()

    def add_error(key: str, msg: str) -> None:
        if key not in seen_error_keys:
            seen_error_keys.add(key)
            errors.append(msg)

    def validate_source_id(sid: str, role: str) -> dict[str, Any] | None:
        if sid in blocked:
            b = blocked[sid]
            add_error(
                f"blocked:{role}:{sid}",
                f"BLOCKED {role} '{sid}' ({b.get('license')}): {b.get('reason')}",
            )
            return None
        if sid not in approved:
            add_error(
                f"unapproved:{role}:{sid}",
                f"UNREGISTERED {role} '{sid}' is not in approved_sources of DATA_POLICY registry",
            )
            return None
        meta = approved[sid]
        lic = str(meta.get("license", ""))
        lic_err = _check_license_string(lic, allowed_licenses, forbidden_keywords)
        if lic_err:
            add_error(f"license:{sid}", f"INVALID LICENSE for '{sid}': {lic_err}")
            return None
        if require_snapshots:
            snap_name = meta.get("snapshot_file")
            if not snap_name:
                add_error(f"snap_def:{sid}", f"Missing snapshot_file definition for '{sid}'")
            else:
                snap_path = licenses_dir / snap_name
                if not snap_path.is_file() or snap_path.stat().st_size == 0:
                    add_error(
                        f"snap_missing:{sid}",
                        f"Missing upstream LICENSE snapshot for '{sid}': expected {snap_path}",
                    )
        return meta

    for idx, rec in enumerate(records):
        checked += 1
        split = str(rec.get("split", "train")).lower()
        audio_path = str(rec.get("audio_path", rec.get("path", ""))).replace("\\", "/").lower()

        if not allow_eval_split:
            if split in {"eval", "test", "blind_eval", "kbot_eval"}:
                add_error(
                    f"eval_split:{split}",
                    f"EVAL LEAKAGE: record #{idx} has split='{split}' in a training manifest",
                )
            if "kbot-nearfield-bench/recordings" in audio_path:
                add_error(
                    "eval_path_leak",
                    f"EVAL LEAKAGE: record #{idx} references frozen nearfield eval recordings ({audio_path})",
                )

        source_id = rec.get("source_id")
        if not source_id or not isinstance(source_id, str):
            add_error(f"missing_source:{idx}", f"Record #{idx} is missing string field 'source_id'")
            continue

        sources_seen[source_id] = sources_seen.get(source_id, 0) + 1
        meta = validate_source_id(source_id, "source_id")

        is_synth = bool(rec.get("is_synthetic")) or (
            meta is not None and meta.get("kind") == "synthetic_generator"
        )
        if is_synth:
            synthetic_count += 1

        teacher_id = rec.get("teacher_id")
        if teacher_id:
            if isinstance(teacher_id, str):
                teacher_list = [teacher_id]
            elif isinstance(teacher_id, list):
                teacher_list = [str(t) for t in teacher_id]
            else:
                add_error(f"bad_teacher:{idx}", f"Record #{idx} has invalid teacher_id: {teacher_id!r}")
                teacher_list = []
            for tid in teacher_list:
                teachers_seen[tid] = teachers_seen.get(tid, 0) + 1
                validate_source_id(tid, "teacher_id")

    if checked == 0:
        add_error("empty_manifest", "Manifest contains 0 records")

    synthetic_ratio = (synthetic_count / checked) if checked > 0 else 0.0
    if max_synthetic_ratio is not None and synthetic_ratio > max_synthetic_ratio:
        add_error(
            "synth_ratio",
            f"Synthetic ratio {synthetic_ratio:.3f} ({synthetic_count}/{checked}) exceeds max_synthetic_ratio={max_synthetic_ratio:.3f}",
        )

    if not require_snapshots and checked > 0:
        missing_snaps = []
        for sid in sorted(set(sources_seen) | set(teachers_seen)):
            meta = approved.get(sid)
            if meta and meta.get("snapshot_file"):
                p = licenses_dir / meta["snapshot_file"]
                if not p.is_file() or p.stat().st_size == 0:
                    missing_snaps.append(sid)
        if missing_snaps:
            warnings.append(
                f"Upstream LICENSE snapshots not yet archived for: {', '.join(missing_snaps)} "
                f"(run with --require-snapshots before production training)"
            )

    return GateResult(
        ok=len(errors) == 0,
        checked_records=checked,
        sources_seen=sources_seen,
        teachers_seen=teachers_seen,
        synthetic_records=synthetic_count,
        synthetic_ratio=synthetic_ratio,
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVoice DATA_POLICY compliance gate")
    parser.add_argument("--manifest", type=Path, help="Path to training manifest (.jsonl or .json)")
    parser.add_argument(
        "--sources",
        nargs="+",
        help="Quick check a list of source_ids without a manifest file",
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--licenses-dir", type=Path, default=DEFAULT_LICENSES_DIR)
    parser.add_argument(
        "--require-snapshots",
        action="store_true",
        help="Fail if upstream LICENSE snapshot files are missing in docs/compliance/licenses/",
    )
    parser.add_argument(
        "--max-synthetic-ratio",
        type=float,
        default=None,
        help="Fail if synthetic samples exceed this fraction (e.g. 0.25 for ASR)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON result",
    )
    args = parser.parse_args(argv)

    if not args.manifest and not args.sources:
        parser.error("Provide either --manifest <path> or --sources <id1> [id2 ...]")

    registry = load_registry(args.registry)
    if args.manifest:
        records = load_manifest_records(args.manifest)
    else:
        records = [{"source_id": s, "split": "train"} for s in args.sources]

    result = validate_records(
        records,
        registry,
        licenses_dir=args.licenses_dir,
        require_snapshots=args.require_snapshots,
        max_synthetic_ratio=args.max_synthetic_ratio,
    )

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "PASS" if result.ok else "FAIL"
        print(f"[DATA_POLICY GATE: {status}] checked={result.checked_records} synthetic={result.synthetic_ratio:.1%}")
        if result.sources_seen:
            print("  Sources:", ", ".join(f"{k}={v}" for k, v in sorted(result.sources_seen.items())))
        if result.teachers_seen:
            print("  Teachers:", ", ".join(f"{k}={v}" for k, v in sorted(result.teachers_seen.items())))
        for w in result.warnings:
            print(f"  WARN: {w}")
        for e in result.errors:
            print(f"  ERROR: {e}")

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
