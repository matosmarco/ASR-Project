"""Apply the shared baseline normalization without changing selected recordings."""
import argparse
from pathlib import Path
from asr_data import CHAR_TO_ID, normalize_text, read_manifest, write_manifest

SPLITS = ("train", "dev", "test")


def preprocess(manifest_dir, allow_text_changes=False):
    outputs = {}
    for split in SPLITS:
        old = read_manifest(manifest_dir / f"{split}_ready.jsonl")
        source = read_manifest(manifest_dir / f"{split}_original.jsonl")
        if not old or len(source) != len(old):
            raise ValueError(f"{split}: missing or extra records")
        processed = []
        changed = 0
        for row, previous in zip(source, old):
            if any(row.get(k) != v for k, v in previous.items()):
                raise ValueError(f"{split}: source does not match original ready manifest")
            text = normalize_text(row["text_raw"])
            if not text or any(c not in CHAR_TO_ID for c in text):
                raise ValueError(f"Invalid normalized text: {row['ID']}")
            changed += text != previous["text"]
            processed.append(dict(row, text=text))
        if changed and not allow_text_changes:
            raise ValueError(f"{split}: {changed} texts differ from the baseline. Review recovery/normalization before opting in with --allow-text-changes.")
        outputs[split] = processed
        print(f"[{split}] {len(processed)} clips; changed normalized texts: {changed}")
    for split, rows in outputs.items():
        output = manifest_dir / f"{split}_processed.jsonl"
        write_manifest(output, rows)
        print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--allow-text-changes", action="store_true", help="Explicitly approve reviewed normalization changes.")
    args = parser.parse_args()
    preprocess(args.manifest_dir, args.allow_text_changes)


if __name__ == "__main__":
    main()

