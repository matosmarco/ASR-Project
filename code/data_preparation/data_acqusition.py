"""Download a reproducible FalAR train/dev/test subset for ASR.

Keep this file next to asr_data.py, then run:
    python3 data_acquisition.py

The train/dev/test samples are drawn from FalAR's *official* disjoint
partitions. The hour settings refer to selected audio duration, not
Parquet data transferred over the network.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from asr_data import (
    fetch_audio,
    prepare_eval_manifest,
    prepare_manifests,
    read_manifest,
)

# Fixed final project configuration: 40 hours total.
TOTAL_HOURS = 40.0
DEV_RATIO = 0.10
TEST_RATIO = 0.20
SEED = 42
MAX_TRAIN_CER = 0.10
TRAIN_SPLITS = ["train_0"]  # Add other official train_* partitions if desired.
POOL_FACTOR = 1.30  # Sample 28 h from a larger 36.4 h candidate pool.

TRAIN_HOURS = round(TOTAL_HOURS * (1 - DEV_RATIO - TEST_RATIO), 2)
DEV_HOURS = round(TOTAL_HOURS * DEV_RATIO, 2)
TEST_HOURS = round(TOTAL_HOURS * TEST_RATIO, 2)

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_DIR = DATA_DIR / "manifests"
AUDIO_DIR = DATA_DIR / "audio"


def _check_disjoint(manifests: dict[str, Path]) -> None:
    """Check for observed recording-ID and speaker-ID overlap."""
    records = {name: read_manifest(path) for name, path in manifests.items()}
    for name, rows in records.items():
        if not rows:
            raise ValueError(f"{name} manifest is empty")
    names = list(records)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            left, right = records[first], records[second]
            ids1 = {row["ID"] for row in left}
            ids2 = {row["ID"] for row in right}
            spk1 = {row.get("speaker_id") for row in left if row.get("speaker_id") is not None}
            spk2 = {row.get("speaker_id") for row in right if row.get("speaker_id") is not None}
            if ids1 & ids2:
                raise ValueError(f"Recording-ID overlap: {first}/{second}")
            if spk1 & spk2:
                raise ValueError(f"Speaker-ID overlap: {first}/{second}")
    print("PASS: no observed recording or speaker overlap across splits", flush=True)


def _ready_is_complete(raw: Path, ready: Path) -> bool:
    """Skip remote fetching only if ALL selected recordings are available."""
    if not ready.is_file():
        return False
    try:
        expected = {(r["split"], r["ID"]) for r in read_manifest(raw)}
        rows = read_manifest(ready)
        actual = {(r["split"], r["ID"]) for r in rows}
        return bool(expected) and expected == actual and len(rows) == len(expected) and all(
            "audio_path" in r and (ready.parent / r["audio_path"]).is_file()
            for r in rows
        )
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    # Protect the existing experimental split from accidental reselection.
    existing = [MANIFEST_DIR / f"{name}_ready.jsonl" for name in ("train", "dev", "test")]
    if any(path.exists() for path in existing):
        raise SystemExit(
            "Existing ready manifests detected. Keep the fixed dataset and run "
            "check_data.py instead. For a fresh acquisition use an empty data directory."
        )
    if TRAIN_HOURS <= 0 or DEV_HOURS <= 0 or TEST_HOURS <= 0:
        raise ValueError("All train/dev/test durations must be positive")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print(f"Preparing {TRAIN_HOURS:g} h train / {DEV_HOURS:g} h dev / "
          f"{TEST_HOURS:g} h test", flush=True)

    # The asr_data helper creates train and dev subsets, using official splits.
    train_dev = prepare_manifests(
        train_splits=TRAIN_SPLITS,
        train_hours=[TRAIN_HOURS],
        dev_hours=DEV_HOURS,
        pool_hours_per_split=(TRAIN_HOURS * POOL_FACTOR) / len(TRAIN_SPLITS),
        out_dir=MANIFEST_DIR,
        seed=SEED,
        max_cer=MAX_TRAIN_CER,
    )

    test_generated = MANIFEST_DIR / f"test_{TEST_HOURS:g}h.jsonl"
    prepare_eval_manifest(
        split="test", hours=TEST_HOURS, out_file=test_generated, seed=SEED
    )

    # Stable manifest names expected by existing ASR training scripts.
    source_paths = {
        "train": train_dev[f"train_{TRAIN_HOURS:g}"],
        "dev": train_dev["dev"],
        "test": test_generated,
    }
    raw_paths = {}
    for split, source in source_paths.items():
        destination = MANIFEST_DIR / f"{split}.jsonl"
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        raw_paths[split] = destination

    _check_disjoint(raw_paths)

    for split, raw in raw_paths.items():
        ready = MANIFEST_DIR / f"{split}_ready.jsonl"
        if _ready_is_complete(raw, ready):
            print(f"[{split}] Already downloaded, skipping", flush=True)
        else:
            print(f"[{split}] Downloading selected audio...", flush=True)
            fetch_audio(raw, ready, AUDIO_DIR)

        records = read_manifest(ready)
        actual_hours = sum(float(r["duration"]) for r in records) / 3600
        print(f"[{split}] {len(records)} clips, {actual_hours:.3f} h -> {ready}", flush=True)

    elapsed = (time.monotonic() - t0) / 60
    print(f"Finished in {elapsed:.1f} min. Ready manifests in {MANIFEST_DIR}", flush=True)


if __name__ == "__main__":
    main()

