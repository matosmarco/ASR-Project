"""Explore TRAIN transcripts only before freezing the text normalization policy."""
import argparse
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from asr_data import CHAR_TO_ID, normalize_text, read_manifest


def analyze(manifest):
    rows = read_manifest(manifest)
    if not rows or any(not r["split"].startswith("train_") for r in rows):
        raise ValueError("Expected a non-empty official training subset")
    raw_chars, normalized_chars = Counter(), Counter()
    unsupported_examples = {}
    words = Counter()
    digit_rows = changed_rows = mismatch_rows = 0
    speakers = Counter()
    durations, cers = [], []
    for row in rows:
        raw = row["text_raw"]
        lowered = unicodedata.normalize("NFC", raw).lower()
        normalized = normalize_text(raw)
        raw_chars.update(lowered)
        normalized_chars.update(normalized)
        words.update(normalized.split())
        digit_rows += any(c.isdigit() for c in lowered)
        changed_rows += normalized != raw
        mismatch_rows += normalized != row["text"]
        for c in set(lowered):
            if c not in CHAR_TO_ID and not c.isspace():
                examples = unsupported_examples.setdefault(c, [])
                if len(examples) < 3:
                    examples.append({"ID": row["ID"], "text_raw": raw})
        speakers[row.get("speaker_id")] += 1
        durations.append(float(row["duration"]))
        cers.append(float(row["cer"]))
    unsupported = {c: n for c, n in raw_chars.most_common() if c not in CHAR_TO_ID and not c.isspace()}
    return {
        "clips": len(rows), "hours": sum(durations) / 3600,
        "duration_seconds": {"min": min(durations), "median": statistics.median(durations), "max": max(durations)},
        "mean_alignment_cer": statistics.mean(cers),
        "known_speakers": len(set(speakers) - {None}), "unknown_speaker_clips": speakers[None],
        "clips_with_digits": digit_rows, "clips_changed_by_normalization": changed_rows,
        "mismatches_with_existing_normalized_text": mismatch_rows,
        "raw_character_counts_nfc_lowercase": dict(raw_chars.most_common()),
        "unsupported_non_whitespace_characters": unsupported,
        "unsupported_character_examples": unsupported_examples,
        "normalized_character_counts": dict(normalized_chars.most_common()),
        "unused_vocabulary_characters": [c for c in CHAR_TO_ID if c not in normalized_chars],
        "most_common_normalized_words": words.most_common(30),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output", type=Path, default=Path("data/train_analysis.json"))
    args = parser.parse_args()
    report = analyze(args.manifest_dir / "train_original.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"unsupported_character_examples", "raw_character_counts_nfc_lowercase", "normalized_character_counts", "most_common_normalized_words"}}, ensure_ascii=False, indent=2))
    print(f"Full report: {args.output}")


if __name__ == "__main__":
    main()

