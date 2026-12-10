"""Shared FalAR data pipeline for European Portuguese ASR (Group 10).

One module for dataset selection, audio preparation and model-ready PyTorch data.
No model architectures or training loops are implemented here.

CLI examples

python asr_data.py inspect --split train_0
python asr_data.py select --train-splits train_0 --pool-hours-per-split 1 \
    --train-hours 0.05 --dev-hours 0.05
python asr_data.py audit --train data/manifests/train_0p05h.jsonl \
    --dev data/manifests/dev_0p05h.jsonl
python asr_data.py fetch --manifest data/manifests/train_0p05h.jsonl \
    --output data/manifests/train_0p05h_ready.jsonl

Final project: a fixed 40-hour FalAR dataset (28 h train, 4 h dev,
8 h test). Keep the same manifests across all model experiments.

Dependencies: numpy, soundfile, torch, torchaudio, datasets, pyarrow.
The remote FalAR audio is stored inside Parquet files: ID filtering does not
ensure downloads are proportional to the selected audio duration.
"""

from __future__ import annotations

import numpy as np
import sys
import soundfile as sf
import argparse
import hashlib
import io
import json
import math
import os
import unicodedata
from collections import defaultdict
from pathlib import Path

# Single source of truth for all CTC models. Keep vocab.json beside this module.
VOCAB_PATH = Path(__file__).resolve().with_name("vocab.json")
with VOCAB_PATH.open(encoding="utf-8") as handle:
    VOCAB = json.load(handle)
if (VOCAB.get("<blank>") != 0 or " " not in VOCAB
        or any(type(i) is not int for i in VOCAB.values())
        or sorted(VOCAB.values()) != list(range(len(VOCAB)))
        or any(len(c) != 1 for c in VOCAB if c != "<blank>")):
    raise ValueError("Invalid CTC vocabulary")
BLANK_ID = VOCAB["<blank>"]
VOCAB_SIZE = len(VOCAB)
CHAR_TO_ID = {c: i for c, i in VOCAB.items() if c != "<blank>"}
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}
ALPHABET = "".join(sorted(CHAR_TO_ID, key=CHAR_TO_ID.get))


def greedy_decode(ids) -> str:
    """Collapse adjacent CTC repeats BEFORE removing blank IDs."""
    chars, previous = [], None
    for value in ids:
        index = int(value)
        if index != previous and index != BLANK_ID:
            chars.append(ID_TO_CHAR[index])
        previous = index
    return "".join(chars)


FALAR_ID = "inesc-id/FalAR"
METADATA_COLUMNS = ["ID", "duration", "wrd", "speaker_id", "cer"]
SAMPLE_RATE = 16_000


def normalize_text(text: str) -> str:
    """Lowercase EP reference, retain supported accents/digits, collapse spaces."""
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    return " ".join("".join(c if c in ALPHABET else " " for c in text).split())


def read_manifest(path: str | Path) -> list[dict]:
    """Read a JSON Lines manifest (one recording per line)."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_manifest(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _hour_label(hours: float) -> str:
    return f"{hours:g}h".replace(".", "p")


def _speaker_key(value) -> str | None:
    if value is None or str(value).strip().lower() in {"", "none", "nan"}:
        return None
    try:
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def _ctc_capacity_ok(text: str, seconds: float) -> bool:
    """Conservative estimate for log-Mel (25 ms/10 ms) and stride-4 encoder."""
    samples = int(seconds * SAMPLE_RATE)
    frames = max(0, (samples - 400) // 160 + 1)
    encoder_frames = (frames + 3) // 4
    required = len(text) + sum(a == b for a, b in zip(text, text[1:]))
    return encoder_frames >= required


def clean_row(raw: dict, split: str, max_cer: float = 0.10,
              min_seconds: float = 1.5, max_seconds: float = 20.0) -> dict | None:
    """Validate metadata and create a model-independent record."""
    try:
        duration, cer = float(raw["duration"]), float(raw["cer"])
        if not (math.isfinite(duration) and math.isfinite(cer)):
            return None
        if not (min_seconds <= duration <= max_seconds and 0 <= cer < max_cer):
            return None
        text = normalize_text(raw["wrd"])
        if len(text) < 2 or not _ctc_capacity_ok(text, duration):
            return None
        return {
            "ID": str(raw["ID"]), "split": split, "duration": duration,
            "speaker_id": _speaker_key(raw.get("speaker_id")),
            "cer": cer, "text": text, "text_raw": raw["wrd"],
        }
    except (KeyError, TypeError, ValueError):
        return None


def _stream(split: str, columns: list[str], filters=None):
    """Stream only requested Parquet columns; do not load the whole FalAR corpus."""
    from datasets import load_dataset
    return load_dataset(FALAR_ID, split=split, streaming=True,
                        columns=columns, filters=filters)


def _pool(split: str, hours: float, max_cer: float,
          min_seconds: float, max_seconds: float) -> list[dict]:
    """Collect a bounded pool of eligible utterances from the beginning of a split."""
    results, seen, seconds = [], set(), 0.0
    for raw in _stream(split, METADATA_COLUMNS):
        record = clean_row(raw, split, max_cer, min_seconds, max_seconds)
        if record is None or record["ID"] in seen:
            continue
        seen.add(record["ID"])
        results.append(record)
        seconds += record["duration"]
        if seconds >= hours * 3600:
            break
    print(f"{split}: {len(results)} eligible recordings ({seconds / 3600:.2f} h)")
    return results


def _ordered(rows: list[dict], seed: int) -> list[dict]:
    """Deterministic, pseudo-random order; independent of Python RNG state."""
    def key(record):
        token = f"{seed}:{record['split']}:{record['ID']}".encode("utf-8")
        return hashlib.sha256(token).hexdigest()
    return sorted(rows, key=key)


def _take_hours(rows: list[dict], hours: float) -> list[dict]:
    result, seconds = [], 0.0
    for row in rows:
        if seconds >= hours * 3600:
            break
        result.append(row)
        seconds += row["duration"]
    if seconds < hours * 3600:
        raise ValueError(f"Requested {hours:g} h, but pool has only {seconds / 3600:.2f} h")
    return result


def prepare_manifests(train_splits: list[str], train_hours: list[float],
                      dev_hours: float = 0.1, pool_hours_per_split: float = 1.0,
                      out_dir: str | Path = "data/manifests", seed: int = 42,
                      max_cer: float = 0.10, min_seconds: float = 1.5,
                      max_seconds: float = 20.0) -> dict[str, Path]:
    """Create nested training manifests plus a separate official-dev subset.

    Training: CER < max_cer, min/max duration and CTC feasibility filters.
    Dev: no 10% alignment-CER threshold (but same duration/CTC filters).
    The candidate pool is bounded, not a uniform random draw of all FalAR.
    """
    if not train_splits or not all(s.startswith("train_") for s in train_splits):
        raise ValueError("train_splits must name official FalAR train_* partitions")
    if not train_hours or any(h <= 0 for h in train_hours) or dev_hours <= 0:
        raise ValueError("Requested durations must be positive")
    if pool_hours_per_split <= 0:
        raise ValueError("pool_hours_per_split must be positive")
    if len(train_splits) * pool_hours_per_split < max(train_hours):
        raise ValueError("Candidate pool is smaller than the largest train subset")

    rows = []
    for split in train_splits:
        rows.extend(_pool(split, pool_hours_per_split, max_cer,
                          min_seconds, max_seconds))
    candidates = _ordered(rows, seed)
    out_dir = Path(out_dir)
    outputs = {}
    for hours in sorted(set(train_hours)):
        chosen = _take_hours(candidates, hours)
        path = out_dir / f"train_{_hour_label(hours)}.jsonl"
        write_manifest(path, chosen)
        outputs[f"train_{hours:g}"] = path
        print(f"Saved {path} ({len(chosen)} recordings)")

    # Validation examples never come from the official training splits.
    dev = _take_hours(_ordered(_pool("dev", dev_hours, 1.01,
                                     min_seconds, max_seconds), seed), dev_hours)
    path = out_dir / f"dev_{_hour_label(dev_hours)}.jsonl"
    write_manifest(path, dev)
    outputs["dev"] = path
    audit_manifests(_take_hours(candidates, max(train_hours)), dev)
    print(f"Saved {path} ({len(dev)} recordings)")
    return outputs


def prepare_eval_manifest(split: str, hours: float,
                          out_file: str | Path, seed: int = 42) -> Path:
    """Prepare a small dev/test subset; hours=0 scans ALL eligible rows.

    A subset is not equivalent to a complete official-benchmark evaluation.
    """
    if split not in {"dev", "test"} or hours < 0:
        raise ValueError("Evaluation split must be dev or test; hours must be >= 0")
    if hours == 0:
        pool = [r for raw in _stream(split, METADATA_COLUMNS)
                if (r := clean_row(raw, split, max_cer=1.01,
                                   min_seconds=1.5, max_seconds=30.0)) is not None]
        chosen = pool
    else:
        pool = _pool(split, hours * 1.1, max_cer=1.01,
                     min_seconds=1.5, max_seconds=30.0)
        chosen = _take_hours(_ordered(pool, seed), hours)
    if not chosen:
        raise ValueError("No eligible evaluation recordings found")
    write_manifest(out_file, chosen)
    return Path(out_file)


def audit_manifests(train: list[dict], dev: list[dict]) -> None:
    """Detect accidental overlap between the selected official train/dev data."""
    if not train or not dev:
        raise ValueError("Train and dev manifests must not be empty")
    if not all(r["split"].startswith("train_") for r in train):
        raise ValueError("Training manifest contains non-training splits")
    if not all(r["split"] == "dev" for r in dev):
        raise ValueError("Development manifest contains non-dev rows")
    ids = {r["ID"] for r in train}
    if ids.intersection({r["ID"] for r in dev}):
        raise ValueError("Overlapping train/dev recording IDs")
    speakers = {r["speaker_id"] for r in train if r.get("speaker_id") is not None}
    shared = speakers.intersection(
        r["speaker_id"] for r in dev if r.get("speaker_id") is not None
    )
    if shared:
        raise ValueError(f"Overlapping train/dev speakers: {sorted(shared)[:5]}")
    print("PASS: train/dev splits, recording IDs and observed speakers do not overlap")


def _decode_audio(audio) -> tuple["numpy.ndarray", int]:
    """Decode Audio(decode=False) bytes/path and convert to mono float32."""
    if isinstance(audio, dict):
        source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio.get("path")
        if source is None:
            raise ValueError("Audio item has neither bytes nor path")
        samples, sr = sf.read(source, always_2d=True, dtype="float32")
        return np.asarray(samples.mean(axis=1), dtype="float32"), int(sr)
    # Support newer datasets versions where Audio may return an AudioDecoder.
    if hasattr(audio, "get_all_samples"):
        decoded = audio.get_all_samples()
        return decoded.data.float().mean(dim=0).cpu().numpy(), int(decoded.sample_rate)
    raise TypeError(f"Unsupported audio item: {type(audio)!r}")


def fetch_audio(manifest: str | Path, output: str | Path,
                audio_dir: str | Path = "data/audio") -> Path:
    """Fetch only selected recordings and produce a portable, audio-ready manifest.

    Remote Parquet row-group reads can be MUCH larger than the selected audio.
    Requires Internet; ID filtering is delegated to the Parquet reader.
    """
    import numpy as np
    import soundfile as sf
    import torch
    from datasets import Audio
    import torchaudio.functional as AF

    rows = read_manifest(manifest)
    if not rows:
        raise ValueError("Manifest is empty")
    out_path = Path(output).resolve()
    audio_dir = Path(audio_dir).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)

    wanted_by_split = defaultdict(dict)
    for row in rows:
        wanted_by_split[row["split"]][row["ID"]] = row

    for split, wanted in wanted_by_split.items():
        print(f"{split}: fetching {len(wanted)} selected items")
        # Fail instead of scanning the full audio split on an unsupported loader.
        try:
            ds = _stream(split, ["ID", "wav"],
                         filters=[("ID", "in", list(wanted))])
            ds = ds.cast_column("wav", Audio(decode=False))
        except Exception as exc:
            raise RuntimeError("Parquet ID filter unsupported; audio fetch aborted") from exc

        found = set()
        for example in ds:
            key = str(example["ID"])
            if key not in wanted:
                continue
            row = wanted[key]
            digest = hashlib.sha256(f"{split}:{key}".encode()).hexdigest()[:24]
            file = audio_dir / f"{digest}.flac"
            if not file.exists():
                waveform, sample_rate = _decode_audio(example["wav"])
                if sample_rate != SAMPLE_RATE:
                    waveform = AF.resample(torch.from_numpy(waveform), sample_rate,
                                           SAMPLE_RATE).numpy()
                sf.write(file, np.asarray(waveform), SAMPLE_RATE,
                         format="FLAC", subtype="PCM_16")
            row["audio_path"] = os.path.relpath(file, out_path.parent)
            found.add(key)
            if len(found) == len(wanted):
                break
        missing = set(wanted) - found
        if missing:
            raise RuntimeError(f"{split}: {len(missing)} selected IDs missing (e.g. {list(missing)[:3]})")
        print(f"{split}: {len(found)} audio files ready")

    write_manifest(out_path, rows)
    print(f"Saved audio-ready manifest: {out_path}")
    return out_path



def reuse_audio(manifest: str | Path, source_ready: str | Path,
                output: str | Path) -> Path:
    """Create a smaller ready manifest using previously downloaded recordings.

    Reuse audio from an existing ready manifest without fetching it again.
    """
    source_ready = Path(source_ready).resolve()
    output = Path(output).resolve()
    lookup = {(r["split"], r["ID"]): r for r in read_manifest(source_ready)}
    records = read_manifest(manifest)
    for row in records:
        match = lookup.get((row["split"], row["ID"]))
        if match is None or "audio_path" not in match:
            raise ValueError(f"Missing audio for {row['split']}:{row['ID']}")
        file = (source_ready.parent / match["audio_path"]).resolve()
        if not file.is_file():
            raise FileNotFoundError(file)
        row["audio_path"] = os.path.relpath(file, output.parent)
    write_manifest(output, records)
    return output


def resolve_audio_path(manifest: str | Path, row: dict,
                       audio_dir: str | Path | None = None) -> Path:
    """Resolve a local manifest or a sidecar manifest with flat FalAR audio storage."""
    path = Path(row["audio_path"])
    if audio_dir is not None:
        return Path(audio_dir).resolve() / path.name
    return (Path(manifest).resolve().parent / path).resolve()


class FalARDataset:
    """Torch Dataset usable by all three Group 10 ASR models.

    representation='logmel': returns (T,80) features for Conformer/E-Branchformer.
    representation='waveform': returns (samples,) float32 for wav2vec 2.0.
    Each item is (inputs, CTC labels, normalized transcript).
    """

    def __init__(self, manifest: str | Path, representation: str = "logmel",
                 audio_dir: str | Path | None = None):
        import torchaudio
        self.path = Path(manifest).resolve()
        self.audio_dir = Path(audio_dir).resolve() if audio_dir is not None else None
        self.rows = read_manifest(self.path)
        if not self.rows:
            raise ValueError("Empty manifest")
        if representation not in {"logmel", "waveform"}:
            raise ValueError("representation must be 'logmel' or 'waveform'")
        if any("audio_path" not in r for r in self.rows):
            raise ValueError("Run `fetch` first to create an audio-ready manifest")
        self.representation = representation
        self.mel = (torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=400, win_length=400,
            hop_length=160, n_mels=80, center=False, power=2.0,
        ) if representation == "logmel" else None)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch
        import soundfile as sf
        row = self.rows[index]
        path = resolve_audio_path(self.path, row, self.audio_dir)
        samples, sr = sf.read(path, always_2d=True, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected 16 kHz, got {sr} for {path}")
        audio = torch.as_tensor(samples.mean(axis=1).copy(), dtype=torch.float32)
        if self.representation == "logmel":
            features = torch.log(self.mel(audio).clamp_min(1e-10)).transpose(0, 1)
            features = (features - features.mean(0)) / features.std(
                0, unbiased=False).clamp_min(1e-5)
        else:
            features = (audio - audio.mean()) / audio.std(unbiased=False).clamp_min(1e-5)
        text = row["text"]
        labels = torch.tensor([CHAR_TO_ID[c] for c in text], dtype=torch.long)
        return features, labels, text


def collate_ctc(batch):
    """For scratch-trained CTC models: features, input_lengths, labels, label_lengths, texts."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    features, labels, texts = zip(*batch)
    lengths = torch.tensor([len(x) for x in features], dtype=torch.long)
    label_lengths = torch.tensor([len(y) for y in labels], dtype=torch.long)
    return (pad_sequence(features, batch_first=True), lengths, torch.cat(labels),
            label_lengths, list(texts))


def collate_wav2vec(batch):
    """For Hugging Face wav2vec2: waveform, mask, input_lengths, padded_labels, texts."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    waveforms, labels, texts = zip(*batch)
    lengths = torch.tensor([len(x) for x in waveforms], dtype=torch.long)
    waveforms = pad_sequence(waveforms, batch_first=True)
    attention_mask = (torch.arange(waveforms.shape[1])[None, :] < lengths[:, None]).long()
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    return waveforms, attention_mask, lengths, labels, list(texts)


def _main():
    parser = argparse.ArgumentParser(description="Reusable FalAR ASR data preprocessing")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Preview FalAR metadata only")
    inspect.add_argument("--split", default="train_0")
    inspect.add_argument("--rows", type=int, default=3)

    select = sub.add_parser("select", help="Create train/dev metadata manifests")
    select.add_argument("--train-splits", nargs="+", default=["train_0"])
    select.add_argument("--pool-hours-per-split", type=float, default=1.0)
    select.add_argument("--train-hours", nargs="+", type=float, default=[0.05])
    select.add_argument("--dev-hours", type=float, default=0.05)
    select.add_argument("--max-cer", type=float, default=0.10)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--out-dir", default="data/manifests")

    fetch = sub.add_parser("fetch", help="Save selected audio and an audio-ready manifest")
    fetch.add_argument("--manifest", required=True)
    fetch.add_argument("--output", required=True)
    fetch.add_argument("--audio-dir", default="data/audio")

    reuse = sub.add_parser("reuse", help="Reuse audio from a larger ready manifest")
    reuse.add_argument("--manifest", required=True)
    reuse.add_argument("--source-ready", required=True)
    reuse.add_argument("--output", required=True)

    audit = sub.add_parser("audit", help="Check training/development split separation")
    audit.add_argument("--train", required=True)
    audit.add_argument("--dev", required=True)

    evaluate = sub.add_parser("eval", help="Prepare dev/test metadata without training leakage")
    evaluate.add_argument("--split", required=True, choices=["dev", "test"])
    evaluate.add_argument("--hours", type=float, default=0.05)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "inspect":
        for index, row in enumerate(_stream(args.split, METADATA_COLUMNS)):
            print(json.dumps({c: row.get(c) for c in METADATA_COLUMNS},
                             ensure_ascii=False, default=str))
            if index + 1 >= args.rows:
                break
    elif args.command == "select":
        prepare_manifests(args.train_splits, args.train_hours, args.dev_hours,
                          args.pool_hours_per_split, args.out_dir, args.seed,
                          args.max_cer)
    elif args.command == "fetch":
        fetch_audio(args.manifest, args.output, args.audio_dir)
    elif args.command == "reuse":
        print("Saved", reuse_audio(args.manifest, args.source_ready, args.output))
    elif args.command == "audit":
        audit_manifests(read_manifest(args.train), read_manifest(args.dev))
    elif args.command == "eval":
        file = prepare_eval_manifest(args.split, args.hours, args.output, args.seed)
        print(f"Saved {file}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    _main()


