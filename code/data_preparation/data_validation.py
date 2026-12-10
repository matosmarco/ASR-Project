"""Validate all selected audio and CTC targets without changing any records."""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path
import numpy as np
import soundfile as sf
from asr_data import (CHAR_TO_ID, SAMPLE_RATE, normalize_text, read_manifest,
                      resolve_audio_path, _ctc_capacity_ok)

SPLITS = ("train", "dev", "test")


def wav2vec_frames(samples):
    # Standard wav2vec 2.0 base convolutional feature encoder (no adapter).
    for kernel, stride in zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)):
        samples = (samples - kernel) // stride + 1
        if samples <= 0:
            return 0
    return samples


def validate(manifest_dir, audio_dir=None):
    report = {"splits": {}, "errors": [], "warnings": []}
    ids, speakers = {}, {}
    audio_paths = set()
    for split in SPLITS:
        manifest = manifest_dir / f"{split}_processed.jsonl"
        rows = read_manifest(manifest)
        baseline = read_manifest(manifest_dir / f"{split}_ready.jsonl") if (manifest_dir / f"{split}_ready.jsonl").exists() else None
        if baseline is not None and [(r["split"], r["ID"], r["audio_path"]) for r in rows] != [(r["split"], r["ID"], r["audio_path"]) for r in baseline]:
            report["errors"].append(f"{split}: selected IDs or audio paths changed")
        ids[split], speakers[split] = set(), set()
        seconds, actual_seconds, unknown = 0.0, 0.0, 0
        if not rows:
            report["errors"].append(f"{split}: empty manifest")
        for row in rows:
            key = str(row["ID"])
            prefix = f"{split}:{key}: "
            errors, warnings = report["errors"], report["warnings"]
            if key in ids[split]:
                errors.append(prefix + "duplicate recording ID")
            ids[split].add(key)
            source = row["split"]
            if not (source.startswith("train_") if split == "train" else source == split):
                errors.append(prefix + "unexpected official split")
            speaker = row.get("speaker_id")
            if speaker is None:
                unknown += 1
            else:
                speakers[split].add(str(speaker))
            text = row["text"]
            if len(text) < 2 or any(c not in CHAR_TO_ID for c in text):
                errors.append(prefix + "empty/short text or out-of-vocabulary character")
            if not isinstance(row.get("text_raw"), str) or normalize_text(row["text_raw"]) != text:
                errors.append(prefix + "text does not match shared normalization")
            duration = float(row["duration"])
            cer = float(row["cer"])
            if not math.isfinite(duration) or duration <= 0:
                errors.append(prefix + "invalid metadata duration")
            else:
                seconds += duration
            if not math.isfinite(cer) or cer < 0 or (split == "train" and cer >= 0.10):
                errors.append(prefix + "invalid alignment CER")
            path = resolve_audio_path(manifest, row, audio_dir)
            if path in audio_paths:
                errors.append(prefix + "duplicate audio path")
            audio_paths.add(path)
            try:
                # Full decode, unlike sf.info(), which checks headers only.
                signal, sr = sf.read(path, dtype="float32", always_2d=True)
            except Exception as exc:
                errors.append(prefix + f"audio decoding failed: {exc}")
                continue
            if sr != SAMPLE_RATE or signal.shape[1] != 1 or not len(signal):
                errors.append(prefix + f"invalid audio shape/rate: {signal.shape}, {sr}")
                continue
            if not np.isfinite(signal).all():
                errors.append(prefix + "non-finite audio samples")
                continue
            actual = len(signal) / sr
            actual_seconds += actual
            if abs(actual - duration) > 0.1:
                warnings.append(prefix + f"duration mismatch: metadata={duration:.3f}s, actual={actual:.3f}s")
            std = float(signal.std())
            if std < 1e-5:
                errors.append(prefix + "silent or nearly constant waveform")
            elif std < 1e-3:
                warnings.append(prefix + "very low waveform variation")
            if float(np.mean(np.abs(signal) >= 0.999)) > 0.01:
                warnings.append(prefix + "more than 1% near-full-scale samples (possible clipping)")
            required = len(text) + sum(a == b for a, b in zip(text, text[1:]))
            if wav2vec_frames(len(signal)) < required:
                errors.append(prefix + "insufficient wav2vec 2.0 output frames for CTC")
            if not _ctc_capacity_ok(text, actual):
                warnings.append(prefix + "fails shared approximate log-Mel/stride-4 CTC capacity check")
        report["splits"][split] = {"clips": len(rows), "metadata_hours": seconds / 3600,
                                     "decoded_hours": actual_seconds / 3600,
                                     "known_speakers": len(speakers[split]), "unknown_speaker_clips": unknown}
        print(f"[{split}] Checked {len(rows)} clips", flush=True)
    for a, b in combinations(SPLITS, 2):
        if ids[a] & ids[b]:
            report["errors"].append(f"{a}/{b}: overlapping recording IDs")
        if speakers[a] & speakers[b]:
            report["errors"].append(f"{a}/{b}: overlapping known speaker IDs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--audio-dir", type=Path, default=None, help="Optional override for flat audio folder")
    parser.add_argument("--output", type=Path, default=Path("data/validation_report.json"))
    args = parser.parse_args()
    report = validate(args.manifest_dir, args.audio_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"], indent=2))
    print(f"Errors: {len(report['errors'])}; warnings: {len(report['warnings'])}")
    print(f"Full report: {args.output}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

