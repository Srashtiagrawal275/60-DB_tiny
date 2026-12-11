# Data Requirements for 22 Indian Languages

**Date:** 2026-12-03

**Question:** I want to train the model on 22 Indian languages. How much data is needed for better accuracy in all 22 languages?

---

## Short answer

Plan on roughly **6,000 hours of transcribed speech in total**, unevenly split: more for the major languages, less for the low-resource ones. That is about **450 GB to download**. It cannot be trained on the laptop; it needs a cloud GPU and cloud storage.

All accuracy figures below are **rough estimates** based on published results for multilingual streaming models trained from scratch (CTC, no language model). They are not guarantees.

---

## 1. Hours per language and expected accuracy

CER = share of characters wrong. WER = share of words wrong. Lower is better.

| Data per language | Expected CER | Expected WER | Output quality |
|---|---|---|---|
| 20–50 h | 20–35% | 50–80% | Rough |
| **100 h** | 10–15% | 30–45% | Usable for drafts |
| **300–500 h** | 5–10% | 18–30% | Good |
| 1,000 h+ | 4–7% | 12–22% | Strong |

**Why this target works with uneven data:** training all languages together in one model helps the low-resource ones. Assamese learns from Bengali, Maithili and Dogri from Hindi, Konkani from Marathi. So the small languages can get by with less data.

**Note on WER:** for Tamil, Malayalam, Telugu and Kannada, words are long and combine several parts, so WER always looks much worse than CER. CER is the fairer score for those four.

---

## 2. Recommended plan

| Group | Languages | Hours each | Total |
|---|---|---|---|
| **Major (12)** | Hindi, Bengali, Marathi, Telugu, Tamil, Gujarati, Urdu, Kannada, Odia, Malayalam, Punjabi, Assamese | 300–500 h | ~4,800 h |
| **Low-resource (10)** | Maithili, Santali, Kashmiri, Nepali, Sindhi, Konkani, Dogri, Manipuri, Bodo, Sanskrit | 50–100 h | ~1,000 h |
| **Extra** | English (Indian accent) + Hinglish | ~500 + 90 h | ~600 h |
| **Total** | | | **~6,400 h** |

---

## 3. Size and requirements

| Item | Amount |
|---|---|
| Download (compressed audio) | **~450 GB** (about 0.07 GB per hour of audio) |
| Disk after preparation | ~400–750 GB, so **about 1 TB of space** (D: has 141 GB) |
| Download time at the current ~40 KB/s | **~4 months** (not practical) |
| Download time on a cloud server | a few hours |
| Model size | **~30M parameters: ~120 MB full size, ~30 MB after compression (INT8 quantization)**. The 28 MB pilot model is too small for 22 languages. |
| Training on the laptop GPU (RTX 3050, 4 GB) | months (not practical) |
| Training on cloud GPUs (e.g. 8× A100) | about 3–7 days, roughly **$1,500–3,000** for one full run (rates vary by provider) |

---

## 4. Where the data can come from

These are public sources known to cover Indian languages. **The exact hours and licences must be checked before any download;** they have not been verified for this project yet.

| Source | Coverage | Notes |
|---|---|---|
| **AI4Bharat IndicVoices** | All 22 languages | Natural, conversational speech. Main source for the low-resource languages. |
| **AI4Bharat Shrutilipi** | About 12 languages | Large amounts of radio news. Transcripts are noisy (like the current Hindi pilot data). |
| **AI4Bharat Kathbath** | About 12 languages | Read speech, clean. |
| **Google FLEURS** | Many languages, about 10 h each | Small, but good for validation and test sets. |
| **Mozilla Common Voice, MUCS 2021, SPRING-INX** | Some languages | Extra data where available. |

**The hard part is the low-resource languages** (Bodo, Dogri, Santali, Kashmiri, Sindhi, Manipuri, Sanskrit). Public data for them may only be **tens of hours**, below the 50–100 h target. For those, data may need to be collected or bought, or lower accuracy accepted at first.

---

## 5. Suggested order

1. **Finish the current pilot** (Hindi, English, Hinglish) to prove the model and training process work.
2. **Check what each public dataset actually has,** per language: hours, licence and transcript quality. This can be done through the Hugging Face API without large downloads.
3. **Stage B:** the 12 major languages, about 4,800 h, trained on a cloud GPU.
4. **Stage C:** add the 10 low-resource languages, about 1,000 h, plus any collected data.

---

## 6. Decisions needed from the owner

- Cloud GPU budget.
- Whether data can be collected or bought for the low-resource languages.
- Script to use for **Manipuri** (Bengali or Meetei Mayek) and **Sindhi** (Arabic or Devanagari).
