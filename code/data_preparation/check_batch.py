"""Smoke-test the shared CTC mapping and a batch from the prepared local/Kaggle data."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from asr_data import (FalARDataset, collate_wav2vec, CHAR_TO_ID, BLANK_ID,
                      VOCAB_SIZE, greedy_decode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--audio-dir", type=Path, default=None)
    args = parser.parse_args()
    # Repeated letters must remain if separated by CTC blank.
    a, b = CHAR_TO_ID["a"], CHAR_TO_ID["b"]
    assert greedy_decode([a, a, BLANK_ID, a, b, b]) == "aab"
    for split in ("train", "dev", "test"):
        dataset = FalARDataset(args.manifest_dir / f"{split}_processed.jsonl",
                               representation="waveform", audio_dir=args.audio_dir)
        print(f"[{split}] {len(dataset)} clips")
        # Do not examine test predictions or use test results for tuning.
        if split != "train":
            continue
        loader = DataLoader(dataset, batch_size=8, shuffle=False,
                            collate_fn=collate_wav2vec, num_workers=0)
        audio, mask, lengths, labels, texts = next(iter(loader))
        assert audio.shape == mask.shape
        assert torch.equal(mask.sum(1), lengths)
        assert torch.isfinite(audio).all()
        for y, text in zip(labels, texts):
            valid = y[y != -100].tolist()
            assert valid == [CHAR_TO_ID[c] for c in text]
            assert all(0 < i < VOCAB_SIZE for i in valid)
        print("Waveforms:", tuple(audio.shape))
        print("Attention mask:", tuple(mask.shape))
        print("Labels:", tuple(labels.shape))
    print(f"PASS: vocabulary size={VOCAB_SIZE}, blank ID={BLANK_ID}")


if __name__ == "__main__":
    main()

