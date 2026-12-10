# Data Preparation

## 1. Dataset Acquisition

The project uses FalAR, a European Portuguese speech corpus based on Portuguese parliamentary sessions. A fixed subset of approximately 40 hours was selected from the official dataset partitions, maintaining speaker independence between the training, development, and test sets.

### Dataset Statistics

| Metric | Train | Dev | Test | Total |
|---|---:|---:|---:|---:|
| Target proportion | 70% | 10% | 20% | 100% |
| Duration (h) | 28.001 | 4.002 | 8.004 | 40.007 |
| Utterances | 6,363 | 931 | 1,286 | 8,580 |
| Unique speakers | 290 | 8 | 8 | 306 |

### Selection Criteria

- Minimum utterance duration: 1.5 seconds.
- Maximum training and development utterance duration: 20 seconds.
- Maximum test utterance duration: 30 seconds.
- Training alignment Character Error Rate (CER) below 10%.
- Minimum normalized transcription length of two characters.
- CTC temporal feasibility.
- Reproducible sample selection using random seed 42.

The alignment CER threshold was applied exclusively to the training set.

## 2. Exploratory Data Analysis (EDA)

Original transcriptions were recovered from FalAR without downloading the audio again. Exploratory data analysis was performed exclusively on the training set to inform vocabulary and text normalization decisions.

### Main Findings

| Metric | Result |
|---|---:|
| Training utterances | 6,363 |
| Mean alignment CER | 3.94% |
| Minimum utterance duration | 1.519 s |
| Median utterance duration | 16.656 s |
| Maximum utterance duration | 20.000 s |
| Unique speakers | 290 |
| Unknown speaker recordings | 0 |
| Utterances containing digits | 5 |
| Transcriptions modified by normalization | 6,263 (98.43%) |
| Normalization mismatches | 0 |

Character frequency analysis revealed that most unsupported characters were punctuation marks. Numerical characters were particularly underrepresented, with six digits absent from the training transcriptions.

The alignment CER describes the dataset alignment quality and does not represent the performance of a trained ASR model.

## 3. Text Preprocessing

A consistent text normalization pipeline was applied to all three dataset partitions:

- Unicode NFC normalization.
- Lowercase conversion.
- Replacement of unsupported characters and punctuation with spaces.
- Removal of redundant whitespace.
- Preservation of Portuguese accented characters and cedilla.
- Preservation of numerical characters.

Both original and normalized transcriptions are retained in the processed manifests as `text_raw` and `text`, respectively.

The normalization procedure reproduced the previously normalized training transcriptions with zero mismatches.

## 4. Vocabulary and Tokenization

A shared character-level vocabulary was defined in `vocab.json` to ensure consistency across preprocessing, training, and decoding for all ASR architectures.

| Token category | Number of tokens |
|---|---:|
| Standard Latin letters | 26 |
| Portuguese accented letters and cedilla | 12 |
| Digits | 10 |
| Space | 1 |
| CTC blank | 1 |
| **Total** | **50** |

The vocabulary contains the following characters:

```text
abcdefghijklmnopqrstuvwxyz
áàâãéêíóôõúç
0123456789
```

CTC configuration:

- Vocabulary size: 50.
- Blank token ID: 0.
- Space token ID: 1.
- Target padding value: -100 for the Wav2Vec 2.0 CTC implementation.

The same character-to-ID mapping is used for target encoding and prediction decoding.

## 5. Audio Preprocessing

All audio recordings were converted to a standardized format:

| Parameter | Value |
|---|---|
| Sampling rate | 16,000 Hz |
| Channels | Mono |
| File format | FLAC |
| Bit depth | 16-bit PCM |
| Model input type | Float32 |

Acoustic feature processing is performed dynamically by the PyTorch Dataset.

### Wav2Vec 2.0

- Raw waveform input.
- Per-utterance zero-mean and unit-variance normalization.
- Dynamic zero-padding.
- Attention mask generation.

### Conformer and E-Branchformer

The shared data module also supports log-Mel feature extraction for the planned Conformer and E-Branchformer models.

| Parameter | Value |
|---|---|
| Mel bands | 80 |
| FFT size | 400 |
| Window length | 25 ms |
| Hop length | 10 ms |
| Spectrogram power | 2.0 |
| Center padding | Disabled |
| Feature normalization | Per-utterance mean and variance |

## 6. Data Validation

All 8,580 recordings were validated to ensure data integrity and compatibility with CTC-based ASR training.

The validation procedure included:

- Audio file availability and decoding.
- Sampling rate and channel verification.
- Audio duration consistency.
- Silent or near-constant waveform detection.
- Excessive clipping detection.
- Transcription and vocabulary compatibility.
- Duplicate recording detection.
- Speaker overlap detection.
- CTC temporal feasibility.

### Validation Results

| Metric | Result |
|---|---:|
| Validated recordings | 8,580 |
| Total decoded audio duration | 40.007189 h |
| Missing audio files | 0 |
| Speaker overlap | 0 |
| Validation errors | 0 |
| Validation warnings | 0 |

## 7. DataLoader Validation

A PyTorch DataLoader smoke test was successfully performed using a batch of eight training utterances.

```text
[train] 6363 clips
Waveforms: (8, 306080)
Attention mask: (8, 306080)
Labels: (8, 379)
[dev] 931 clips
[test] 1286 clips
PASS: vocabulary size=50, blank ID=0
```

The test confirmed correct waveform loading, normalization, character encoding, dynamic padding, attention masks, and CTC vocabulary consistency.

## 8. Data Preparation Scripts

| Script | Description |
|---|---|
| `data_acquisition.py` | Dataset selection and audio acquisition |
| `check_data.py` | Audio availability verification |
| `validate_audio.py` | Preliminary audio validation |
| `recover_metadata.py` | Original transcription recovery |
| `data_analysis.py` | Exploratory data analysis |
| `data_preprocessing.py` | Text normalization and manifest generation |
| `data_validation.py` | Comprehensive dataset validation |
| `check_batch.py` | DataLoader smoke test |
| `asr_data.py` | Shared dataset, preprocessing, tokenization, and decoding utilities |
| `vocab.json` | Shared CTC vocabulary |

## 9. Reproducibility

The data preparation pipeline can be executed using:

```bash
python3 data_acquisition.py
python3 check_data.py
python3 validate_audio.py
python3 recover_metadata.py
python3 data_analysis.py
python3 data_preprocessing.py
python3 data_validation.py
python3 check_batch.py
```

Data acquisition only needs to be performed once. Existing audio files can be reused throughout all subsequent experiments.

The analysis and validation reports are stored in:

```text
data/train_analysis.json
data/validation_report.json
```

## 10. Known Limitations

- Original FalAR transcriptions may contain residual alignment and transcription errors.
- The training subset is not necessarily representative of the complete FalAR corpus.
- The parliamentary speech domain limits linguistic and acoustic diversity.
- Development and test sets contain only eight speakers each.
- Numerical characters are underrepresented in the training data.
- Automatic validation does not guarantee perfect transcription accuracy or perceptual audio quality.
- Speaker balance and acoustic quality have not been systematically assessed.

## 11. Current Status

The data preparation pipeline has been completed successfully, with zero validation errors or warnings. The dataset, text normalization rules, and shared vocabulary are fixed for the baseline experiments.

The same dataset partitions will be used across Wav2Vec 2.0, Conformer, and E-Branchformer to ensure consistent evaluation conditions.

GPU integration, model training, and recognition performance evaluation are the next stages of the project.
