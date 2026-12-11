# Data Download Report: 2026-12-02, 15:22

The numbers below are measured from the files on disk. Hours are the sum of the clip durations stored in each file.
Storage: `D:\STT-60db-data\raw\`. Every complete file was checked: either its SHA-256 matches Hugging Face, or (for subsets) every clip decodes.

## 1. Summary

| | Hours | Clips | Size |
|---|---|---|---|
| **Downloaded and complete** | **18.31 h** | **10,611** | **1.39 GB** |
| Downloading now (Hindi validation, 5 of 7 blocks) | about 1.0 of 1.38 h | | about 56 of 79 MB |
| Development samples (pipeline tests only, not training data) | 0.03 h | 10 | 0.6 MB |

**Of the 18.31 h, only 4.04 h is training data** (Hinglish). The rest is test data, which may never be used for training.
There is **no Hindi or English training data yet**. Those two files download last, after the test and validation files.

## 2. By language and role

| Language | Training | Validation | Test | Total |
|---|---|---|---|---|
| **Hinglish** (MUCS) | 4.04 h (2,297 clips, 23 speakers) | taken from train by speaker at split time | 5.65 h (3,136 clips, 30 speakers, official test set) | **9.69 h** |
| **Hindi** (Shrutilipi) | 0 h (not started) | about 1.0 / 1.38 h (downloading) | 2.45 h (1,300 clips, subset) | **2.45 h** (+1.0 h in progress) |
| **English** (People's Speech) | 0 h (not started) | 0 h (waiting) | 6.16 h (3,878 clips, 9 recordings) | **6.16 h** |
| **Total** | **4.04 h** | about 1.0 h | **14.27 h** | **18.31 h** |

## 3. File list

| Language | Role | File | Clips | Hours | Size | Type |
|---|---|---|---|---|---|---|
| Hinglish | test | `data/test-00000-of-00002.parquet` | 1,568 | 2.96 | 281 MB | full, SHA-256 verified |
| Hinglish | test | `data/test-00001-of-00002.parquet` | 1,568 | 2.70 | 256 MB | full, SHA-256 verified |
| Hinglish | train | `data/train-00000-of-00023.parquet` | 2,297 | 4.04 | 371 MB | full, SHA-256 verified |
| Hindi | test | `hindi/train-00112-of-00196.parquet` | 1,300 | 2.45 | 156 MB | subset: 13 of 38 blocks, spread across the file |
| English | test | `clean/test-00001-of-00009.parquet` | 3,878 | 6.16 | 358 MB | full, SHA-256 verified |

## 4. Still to download (reduced pilot)

| # | File | Role | Hours | Size | Status |
|---|---|---|---|---|---|
| 1 | Hindi `train-00029` (subset) | validation | 1.38 h | about 79 MB | 5 of 7 blocks done |
| 2 | English `validation-00003` (subset) | validation | about 1.2 h | about 120 MB | waiting |
| 3 | English `test-00008` (subset) | test | about 1.5 h | about 85 MB | waiting |
| 4 | Hindi `train-00001` | training | about 7 h | 477 MB | waiting |
| 5 | English `train-00119` | training | about 7 h | 430 MB | waiting |

At about 25–35 KB/s: validation and test files about **2 h**, training files about **8–10 h** more.

## 5. Expected pilot after all downloads (before quality filters)

| Language | Training | Validation | Test |
|---|---|---|---|
| Hindi | about 7 h | 1 h (from 1.38 h) | 2 h (from 2.45 h) |
| English | about 7 h | 1 h (from about 1.2 h) | 2 h (from 6.16 + 1.5 h, max 15 min per recording) |
| Hinglish | about 3 h (4.04 h minus validation speakers and leaked texts) | about 1 h (whole speakers) | 5.65 h (official, complete) |
| **Total** | **about 17 h** | **about 3 h** | **about 9.7 h** |

**Note:** about 17 h of training data is much less than the original plan of about 60 h (20 h per language). This is enough to build and compare models in Phase 4, but accuracy will be limited, especially for Hinglish (about 3 h).
More training files can be added later, with no change to the frozen test set. With a faster connection, adding the planned extra training files takes 20–40 minutes.

## 6. Quality of the downloaded audio (measured)

- All clips decode. 0 broken files. All are 16 kHz mono.
- Hinglish: no speaker overlap between the training file and the test set. 127 training clips repeat test sentences word for word; they are removed from training.
- English test file: only 9 source recordings. Two of them make up 45% of its audio, which is why a 2nd test file and the 15-minute cap per recording were added.
- English: 16% of clips are quiet (below −40 dBFS).
