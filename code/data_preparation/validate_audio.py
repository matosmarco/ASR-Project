"""Quick FLAC header validation; use data_validation.py for full decoding."""
from pathlib import Path
import soundfile as sf

AUDIO_DIR = Path(__file__).resolve().parent / "data" / "audio"


def main():
    files = sorted(AUDIO_DIR.glob("*.flac"))
    if not files:
        raise SystemExit(f"No FLAC files found in {AUDIO_DIR}")
    errors = []
    for file in files:
        try:
            info = sf.info(file)
            if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
                errors.append(f"{file.name}: {info.samplerate} Hz, {info.channels} channels, {info.frames} frames")
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    print(f"Total audio files: {len(files)}\nDetected issues: {len(errors)}")
    for issue in errors:
        print(issue)
    if errors:
        raise SystemExit(1)
    print("PASS: all FLAC headers passed validation (not full decoding).")


if __name__ == "__main__":
    main()

