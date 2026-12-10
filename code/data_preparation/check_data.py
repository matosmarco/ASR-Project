"""Check existing FalAR ready manifests and referenced audio files."""
import json
from pathlib import Path

MANIFEST_DIR = Path(__file__).resolve().parent / "data" / "manifests"
EXPECTED = {"train": 6363, "dev": 931, "test": 1286}


def main():
    errors = 0
    for split, expected in EXPECTED.items():
        manifest = MANIFEST_DIR / f"{split}_ready.jsonl"
        if not manifest.is_file():
            print(f"[{split}] Manifest not found: {manifest}")
            errors += 1
            continue
        with manifest.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        hours = sum(float(row["duration"]) for row in rows) / 3600
        missing = [row.get("audio_path") for row in rows
                   if not row.get("audio_path") or not (manifest.parent / row["audio_path"]).is_file()]
        print(f"\n{split.upper()}\n  Clips: {len(rows)} (expected: {expected})"
              f"\n  Hours: {hours:.3f}\n  Missing audio files: {len(missing)}")
        errors += len(missing) + int(len(rows) != expected)
    if errors:
        raise SystemExit(f"Data check failed: {errors} issues")
    print("\nPASS: all expected recordings are referenced and present.")


if __name__ == "__main__":
    main()

