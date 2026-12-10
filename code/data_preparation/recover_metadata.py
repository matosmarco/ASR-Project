"""Recover original FalAR transcripts for the existing selected IDs only."""
import argparse
from collections import defaultdict
from pathlib import Path
from asr_data import FALAR_ID, read_manifest, write_manifest
import os

#os.environ["HF_TOKEN"]= os.environ.get("HF_TOKEN", "")
SPLITS = ("train", "dev", "test")


def recover(manifest_dir, stream=None):
    if stream is None:
        from datasets import load_dataset
        stream = load_dataset
    groups = defaultdict(set)
    manifests = {}
    for name in SPLITS:
        rows = read_manifest(manifest_dir / f"{name}_ready.jsonl")
        if not rows:
            raise ValueError(f"Empty {name} manifest")
        manifests[name] = rows
        for row in rows:
            groups[row["split"]].add(str(row["ID"]))
    recovered = {}
    for split, wanted in groups.items():
        print(f"[{split}] Recovering {len(wanted)} original transcripts", flush=True)
        # Never request the audio column. Use the same Parquet filtering as acquisition.
        ds = stream(FALAR_ID, split=split, streaming=True,
                    columns=["ID", "wrd"], filters=[("ID", "in", sorted(wanted))])
        remaining = set(wanted)
        for raw in ds:
            key = str(raw["ID"])
            if key not in wanted:
                continue
            text = raw["wrd"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing original transcript: {split}:{key}")
            pair = (split, key)
            if pair in recovered and recovered[pair] != text:
                raise ValueError(f"Conflicting original transcripts: {pair}")
            recovered[pair] = text
            remaining.discard(key)
            if not remaining:
                break
        if remaining:
            raise RuntimeError(f"{split}: {len(remaining)} IDs not recovered; e.g. {sorted(remaining)[:3]}")
    # Only write outputs after all splits have been recovered successfully.
    for name, rows in manifests.items():
        enriched = [dict(row, text_raw=recovered[(row["split"], str(row["ID"]))]) for row in rows]
        output = manifest_dir / f"{name}_original.jsonl"
        write_manifest(output, enriched)
        print(f"Saved {len(enriched)} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    args = parser.parse_args()
    recover(args.manifest_dir)


if __name__ == "__main__":
    main()

