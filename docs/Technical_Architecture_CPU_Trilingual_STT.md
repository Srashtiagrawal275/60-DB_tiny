# Technical Architecture & Execution Plan: CPU-Trained Trilingual STT (Hindi, English, Hinglish)

## 1. Objective & Engineering Constraints

-   **Target Languages:** Hindi (Devanagari), Indian English (Latin),
    and Code-Switched Hinglish (Mixed Devanagari + Latin).

-   **Training Constraint:** Trained **100% from scratch** (random
    weight initialization; zero pretrained checkpoints) strictly on
    **CPU**.

-   **Model Footprint:** \~26M parameters in FP32 (\~104 MB during
    training); **\~26--30 MB** post-quantization for low-latency
    CPU/edge inference.

-   ## **Target Accuracy:** 14%--20% WER on clean/near-field speech (Kathbath / Svarah / MUCS test splits) when paired with an external KenLM 4-gram decoder; 22%--30% WER on spontaneous/noisy Hinglish.

    ## 2. Model Architecture: FastConformer-CTC (\~26M Parameters)

    Autoregressive encoder--decoder models (e.g., Whisper) are rejected
    due to sequential decoding overhead and high memory/compute cost
    during CPU training. A **non-autoregressive Conformer-CTC** with
    **8x temporal subsampling** provides the highest accuracy-per-FLOP
    ratio on CPU. \### 2.1 Acoustic Frontend

-   **Sample Rate:** 16,000 Hz, 16-bit mono PCM.

-   **Feature Extraction:** 80-dimensional log-Mel filterbanks
    (`n_fft=512`, `win_length=400` \[25 ms\], `hop_length=160` \[10
    ms\], `f_min=0`, `f_max=8000`).

-   **Normalization:** Per-utterance Cepstral Mean and Variance
    Normalization (CMVN) applied across time frames. \### 2.2
    Subsampling & Encoder Backbone

-   **Subsampling Module (8x reduction):**

-   3-stage depthwise-separable 2D convolutional subsampling block
    (`stride=2` per stage, `kernel_size=3`, channels `256`).

-   Compresses input frame rate from **100 Hz (10 ms)** down to **12.5
    Hz (80 ms)** before self-attention, reducing attention matrix memory
    and compute by **4x** compared to standard 4x subsampling while
    maintaining sufficient temporal resolution for subword CTC alignment
    (\~4--5 tokens/sec typical speech rate).

-   **Conformer Encoder Stack:**

-   **Layers ($N$):** 12 Conformer blocks

-   **Model Dimension ($d_{\text{model}}$):** 256

-   **Attention Heads ($H$):** 4 ($d_{\text{head}} = 64$) with Relative
    Positional Encodings (Transformer-XL style)

-   **Feed-Forward Expansion:** 4x ($d_{\text{ff}} = 1024$), Swish
    activation, Macaron-style half-step residual connections

-   **Convolution Module:** Pointwise Conv $\rightarrow$ GLU
    $\rightarrow$ 1D Depthwise Conv (`kernel_size=9`) $\rightarrow$
    BatchNorm $\rightarrow$ Swish $\rightarrow$ Pointwise Conv

-   **Dropout:** `0.1` across attention, feed-forward, and convolution
    modules

-   **Projection Head:**

-   Single linear layer mapping
    $d_{\text{model}} (256) \rightarrow V (2,049)$ logits + LogSoftmax
    for CTC loss. \### 2.3 Parameter & Memory Budget \| Component \|
    Parameters \| FP32 Size \| \| :--- \| :--- \| :--- \| \| 8x
    Depthwise Subsampling \| \~0.65M \| 2.6 MB \| \| 12x Conformer
    Blocks (`d=256`) \| \~24.85M \| 99.4 MB \| \| Linear CTC Head
    (`256 -> 2049`) \| \~0.52M \| 2.1 MB \| \| **Total** \| **\~26.02M**
    \| **\~104.1 MB** \|

-   ## **CPU Training RAM Requirement:** \~1.6--2.5 GB for model weights, gradients, AdamW states ($16\text{ bytes/param} \approx 416\text{ MB}$), and micro-batch activations---comfortably fitting within 16 GB--32 GB system RAM.

    ## 3. Tokenizer & Bilingual Script Normalization

    Code-switched Hinglish degrades rapidly if identical phonetic words
    split inconsistently across Devanagari and Latin scripts. \### 3.1
    Text Normalization Rules (Deterministic Pipeline)

1.  **Script Convention:** Hindi lexical items in **Devanagari**;
    English lexical items in **Latin** (lowercase).
2.  **Punctuation & Symbols:** Strip all punctuation except apostrophes
    inside English contractions (`don't`, `it's`). Normalize Unicode
    Devanagari via **NFC** (resolving nukta/chandrabindu decomposition
    inconsistencies).
3.  **Numeral Expansion:** Convert all digits to spoken words matching
    utterance language (`25` $\rightarrow$ `पच्चीस` in Hindi contexts,
    `twenty five` in English contexts).
4.  **Homophone Disambiguation Lexicon:** Enforce a curated dictionary
    (\~300 high-frequency words) so Hindi function words (`पर`, `बस`,
    `सर`, `कर`, `कल`, `अब`) never leak into Latin (`par`, `bus`, `sir`,
    `kar`, `kal`, `ab`) during transcript preprocessing. \### 3.2
    Vocabulary Design

-   **Algorithm:** SentencePiece **Unigram** (`character_coverage=1.0`,
    `split_by_whitespace=True`, `byte_fallback=False`).

-   **Vocabulary Size ($V$):** **2,048 subword tokens** + 1 `<blank>`
    token (ID `0`) = **2,049 total output classes**.

-   \~1,100 Devanagari subwords/characters

-   \~900 Latin subwords/characters

-   `<unk>`, `<s>`, `</s>`, `<pad>` special tokens

-   ## **CTC Frame-to-Token Ratio Check:** At 12.5 Hz (80 ms/frame), a 2,048-subword vocabulary averages \~2.2--2.8 tokens/second in Hinglish speech, yielding a healthy **\~4.5--5.5 frames per token**---well above the CTC minimum threshold of 2 frames/token.

    ## 4. Curated Dataset Plan (400 Hours Total)

    On CPU, dataset cleanliness and acoustic diversity outweigh raw
    scale. All utterances are filtered to **1.0s -- 12.0s** duration to
    eliminate memory spikes from quadratic attention on long sequences.
    \### 4.1 Dataset Mix \| Domain \| Open-Source Datasets \| Target
    Hours \| Notes \| \| :--- \| :--- \| :--- \| :--- \| \| **Hindi** \|
    **IndicVoices (Hindi)**, **Kathbath**, **Shrutilipi** \| 160 hrs \|
    Multi-dialect conversational + read speech \| \| **Indian English**
    \| **Svarah**, **NPTEL2020**, **Common Voice (IN)** \| 130 hrs \|
    Accented conversational, academic, and read speech \| \| **Hinglish
    (Code-Mixed)** \| **MUCS 2021 (Hindi-English)** + curated bilingual
    splits \| 100 hrs \| Authentic intra-sentential code-switching \| \|
    **Noise / Non-Speech** \| **MUSAN** / **DNS Challenge** noise +
    silence \| 10 hrs \| Mapped to empty transcript `""` to suppress
    silence hallucinations \| \| **Total** \| \| **400 hrs** \|
    \~180,000--210,000 utterances \| \### 4.2 Data Quality Filters
    (Mandatory Before Training)

-   **Duration Bounds:** Discard `< 1.0s` and `> 12.0s`.

-   **Token-to-Frame Sanity Filter:** Discard any utterance where
    `num_frames < 2 * num_tokens` (prevents `inf`/`nan` CTC loss
    spikes).

-   **SNR / Clipping Check:** Remove clipped audio (`peak >= 0.999` for
    \>5 consecutive samples) and near-silent corrupted files
    (`RMS < -55 dBFS` with non-empty transcripts).

-   ## **Offline Feature Pre-Computation:** Extract and save 80-bin log-Mel features in `float16` (`WebDataset` `.tar` shards or `LMDB`) prior to training. Eliminates \~35% CPU overhead spent decoding FLAC/WAV files per epoch.

    ## 5. CPU Training Protocol

    ### 5.1 Runtime & Hardware Optimization

-   **Backend:** PyTorch 2.x with OneDNN (`MKLDNN`) enabled.

-   **Precision:** `torch.bfloat16` via `torch.amp.autocast('cpu')` if
    host CPU supports **AVX-512 BF16** or **Intel AMX**; otherwise
    strict `float32`.

-   **Thread Pinning:** \`\`\`bash export
    OMP_NUM_THREADS=`<PHYSICAL_CORES>`{=html} export
    MKL_NUM_THREADS=`<PHYSICAL_CORES>`{=html} export
    KMP_AFFINITY=granularity=fine,compact,1,0
