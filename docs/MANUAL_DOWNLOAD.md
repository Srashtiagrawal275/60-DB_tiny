# Manual dataset download list

Download each file below and save it in the project's **`dataset/`** folder, keeping the folder names shown in **Save as**.
Example: `dataset/hi_shrutilipi/hindi/train-00112-of-00196.parquet`.

When you're done, tell me. I'll check every file's SHA-256 checksum against Hugging Face before using it.
A file that doesn't match (for example a broken or partial download) is rejected, never used.

**Download first:** the **test** and **validation** files (they make the evaluation sets). Then the train files.

## English: People's Speech (`clean`)

| Split | Size | Save as | Link |
|---|---|---|---|
| validation | 480 MB | `dataset/en_peoples_speech/clean/validation-00003-of-00005.parquet` | [download](https://huggingface.co/datasets/MLCommons/peoples_speech/resolve/f10597c5d3d3a63f8b6827701297c3afdf178272/clean/validation-00003-of-00005.parquet) |
| train | 430 MB | `dataset/en_peoples_speech/clean/train-00119-of-00804.parquet` | [download](https://huggingface.co/datasets/MLCommons/peoples_speech/resolve/f10597c5d3d3a63f8b6827701297c3afdf178272/clean/train-00119-of-00804.parquet) |
| train | 455 MB | `dataset/en_peoples_speech/clean/train-00451-of-00804.parquet` | [download](https://huggingface.co/datasets/MLCommons/peoples_speech/resolve/f10597c5d3d3a63f8b6827701297c3afdf178272/clean/train-00451-of-00804.parquet) |
| train | 423 MB | `dataset/en_peoples_speech/clean/train-00796-of-00804.parquet` | [download](https://huggingface.co/datasets/MLCommons/peoples_speech/resolve/f10597c5d3d3a63f8b6827701297c3afdf178272/clean/train-00796-of-00804.parquet) |

## Hinglish: MUCS 2021

| Split | Size | Save as | Link |
|---|---|---|---|
| train | 420 MB | `dataset/hien_mucs/data/train-00001-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00001-of-00023.parquet) |
| train | 392 MB | `dataset/hien_mucs/data/train-00002-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00002-of-00023.parquet) |
| train | 381 MB | `dataset/hien_mucs/data/train-00003-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00003-of-00023.parquet) |
| train | 387 MB | `dataset/hien_mucs/data/train-00014-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00014-of-00023.parquet) |
| train | 414 MB | `dataset/hien_mucs/data/train-00018-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00018-of-00023.parquet) |
| train | 414 MB | `dataset/hien_mucs/data/train-00019-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00019-of-00023.parquet) |
| train | 414 MB | `dataset/hien_mucs/data/train-00021-of-00023.parquet` | [download](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/3c66ee127a7b0e0a746d4df1002858567135edc1/data/train-00021-of-00023.parquet) |

## Hindi: Shrutilipi (gated: log in to Hugging Face and accept the terms first)

| Split | Size | Save as | Link |
|---|---|---|---|
| test | 457 MB | `dataset/hi_shrutilipi/hindi/train-00112-of-00196.parquet` | [download](https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/f4beb2f2cfaeae5a8fc28808f85165fec1cb19b3/hindi/train-00112-of-00196.parquet) |
| validation | 472 MB | `dataset/hi_shrutilipi/hindi/train-00029-of-00196.parquet` | [download](https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/f4beb2f2cfaeae5a8fc28808f85165fec1cb19b3/hindi/train-00029-of-00196.parquet) |
| train | 477 MB | `dataset/hi_shrutilipi/hindi/train-00001-of-00196.parquet` | [download](https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/f4beb2f2cfaeae5a8fc28808f85165fec1cb19b3/hindi/train-00001-of-00196.parquet) |
| train | 478 MB | `dataset/hi_shrutilipi/hindi/train-00023-of-00196.parquet` | [download](https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/f4beb2f2cfaeae5a8fc28808f85165fec1cb19b3/hindi/train-00023-of-00196.parquet) |
| train | 465 MB | `dataset/hi_shrutilipi/hindi/train-00149-of-00196.parquet` | [download](https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/f4beb2f2cfaeae5a8fc28808f85165fec1cb19b3/hindi/train-00149-of-00196.parquet) |

## Already downloaded (do not download again)

- `en_peoples_speech/clean/test-00001-of-00009.parquet`
- `hien_mucs/data/test-00000-of-00002.parquet`
- `hien_mucs/data/test-00001-of-00002.parquet`
- `hien_mucs/data/train-00000-of-00023.parquet`

**Total to download:** 6.8 GB in 16 files.
Checksums are in `experiments/phase2_logs/manual_download_list.json`.
