# Model 2 V5 automated clip shortlist

**Human review pending.** [Play 40 clips](../reports/model2_v5_clip_shortlist.html) in order (4.1 minutes). [Review CSV](../reports/model2_v5_clip_shortlist.csv) · [All scores](../reports/model2_v5_all_scores.csv).

Inspected 181,525 unique clips, 314.840443 hours by sample count. The candidate at `experiments/v5/model2_cleanup/candidate_train_manifest.jsonl` matches the prior listening summary SHA-256 `a4337a0f665a508622d5e8c169a50bd846a3cefaa3411c611fcc5539a4487a8c`. The project has no recorded human approval for this candidate. The earlier 598 MUCS review candidates have zero ID overlap. No excluded rows or additional corpora were sampled.

## Risk distribution

Bands are descriptive. The 20+ column overlaps the two highest bands. Category counts overlap each other. Source rows include all languages for that source.

|Group|Clips|Hours|Mean|0|1–9|10–19|20–29|30+|20+ share|Text|Audio|Language|Spelling|Source|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|All|181525|314.84|3.66|115632|30029|31205|3986|673|2.57%|10704|22300|1309|8394|34979|
|hi|72900|124.05|4.03|43548|13607|13999|1569|177|2.40%|7282|6736|57|3892|15479|
|en|71935|122.85|1.72|58993|6037|6240|530|135|0.92%|1652|7795|115|1228|3770|
|hi-en|36690|67.94|6.74|13091|10385|10966|1887|361|6.13%|1770|7769|1137|3274|15730|
|hien_mucs_v1|28934|52.95|7.11|9682|7887|9548|1520|297|6.28%|628|5128|1252|1198|15730|
|hi_shrutilipi_v1|16892|31.55|10.77|1209|4277|10367|947|92|6.15%|1089|222|0|1105|15479|
|vaani_hi-en|7958|15.21|5.45|3436|2578|1509|370|65|5.47%|1148|2780|0|2078|0|
|en_nptel|12144|25.89|5.08|5775|3211|2592|448|118|4.66%|889|2634|0|390|3770|
|vaani_hi|10309|14.52|4.3|5296|2963|1728|268|54|3.12%|1507|3258|0|1392|0|
|hi_indicvoices|17066|33.56|2.71|11076|4379|1249|331|31|2.12%|4048|2480|0|119|0|
|vaani_en|9907|11.46|2.4|7150|1363|1321|61|12|0.74%|251|2511|0|159|0|
|en_cv27_india|1210|1.42|2.58|961|24|221|3|1|0.33%|8|237|0|12|0|
|en_nisp|9207|25.86|0.61|8587|384|227|9|0|0.10%|298|249|0|82|0|
|hi_cv27|2215|2.97|1.08|1967|136|110|2|0|0.09%|67|99|57|36|0|
|hi_kathbath|25439|39.03|0.69|23152|1749|517|21|0|0.08%|536|650|0|1167|0|
|en_cv21_india|39265|58.0|0.71|36493|975|1788|6|3|0.02%|200|2025|0|583|0|
|nisp_hi|979|2.43|0.97|848|103|28|0|0|0.00%|35|27|0|73|0|

## Recurring signals

Each count is clips with the signal. Multiple signals can occur together. Spelling changes and energetic boundaries are review cues, including many legitimate cases.

- end (35,096)
- start (28,789)
- Repeat (7,681)
- Nasal (5,338)
- Level (2,406)
- UK (2,248)
- Silence (1,933)
- Fragment (1,919)
- Fast (1,081)
- Ambiguous (888)
- Relabel (622)
- Joined scripts (518)
- Saturation (289)
- Formatting (259)
- Low contrast (240)
- CTC discrepancy (151)
- Short MUCS (115)
- Meaning (96)
- Latin in Hindi (57)
- Other (57)
- Sparse active audio (35)
- CTC edge gap (14)
- Initials (3)

## How to interpret the scores

Sum of five capped components. Within a component only the strongest cue counts, except for up to three corroborating CTC points. The score is a listening priority, with no calibrated probability or automatic decision.

- Transcript (30) checks empty targets, >4.6 words/s or >22 nonspace characters/s, sparse text (<0.9 words/s and <5 characters/s over ≥4 seconds with >55% activity and <30% silence), adjacent repetitions, character runs, formatting and fragment endings. Earlier CTC word gaps can only supplement an independent text flag. Exact model prefixes (MUCS) or suffixes (NPTEL) of ?3 words with a longer target are recorded separately without points. A model can omit real words. Rates depend on script and speech style.
- Audio (25) checks RMS outside −38 to −8 dBFS, >65% quiet 10 ms frames below −50 dBFS, >0.1% samples above 0.999 magnitude, low live-frame energy spread (<13 dB) and boundary energy. Spread and activity come from the checksum-verified earlier audit (95th minus 10th percentile live frame energy). Zero spread is unknown. Saturation is a distortion proxy. Other distortion and actual background SNR remain unknown.
- Source (15) exclusively receives Shrutilipi edges, NPTEL starts and MUCS Hinglish endings. Other edges go to audio. An edge triggers when the loudest 10 ms in the outer 30 ms exceeds both −48 dBFS and P90 minus 6 dB, or the absolute endpoint exceeds 0.08. Magnitude determines severity. A loud endpoint can be intact speech.
- Language (20) checks Hindi with Latin terms, English with Devanagari or multiple Roman Hindi cues, mixed targets with weak switch evidence, joined scripts and borderline MUCS labels. Names, loans and technical terms are plausible. Spoken language remains unverified.
- Spelling (10) compares existing targets with the project normalizer and highlights changed words, ambiguous English terms and nasal contrasts such as हंस (swan) versus हँस (laugh). No text was rewritten. UK and Nasal counts indicate changes, not mistakes.

## Selection and provenance

Run `python scripts/v5_shortlist_audio.py` then `python scripts/v5_shortlist_report.py` from the project root. The first pass reads signed 16-bit packed PCM. Rate and channels are the project format (16 kHz mono). Original container channels are unknown. The WAVs preserve each selected training slice byte for byte. Where audio_src is absent the original audio path points to the pack. The CSV retains the available source locator, pack offset, raw text, pre-cleanup target and normalized target. Group is the speaker proxy, including NPTEL courses and Shrutilipi shards.

The fixed plan in select() first reserves spelling contrasts, language cases and source boundaries, then transcript and audio examples. Within source or signal pools, rank by component, total, then ID descending. Check the first 100 per pool, falling back to the category. Limit each source to three per bucket (five for language). Require unique groups and PCM hashes, reject text similarity >0.82 and similar-duration envelopes with correlation >0.94. These filters cannot exclude all near duplicates. Seed 20261220 assigns random ranks to zero-score rows in manifest order for controls across Vaani, Common Voice and Kathbath. Controls are unverified. The targeted sample cannot estimate error prevalence.

Source 5 · Audio 8 · Transcript 10 · Language 8 · Spelling 4 · Control 5

## Listening order

|#|Clip|Source / language|Seconds|Primary|Score|Evidence|
|---|---|---|---:|---|---:|---|
|[1](../reports/v5_review_audio/01.wav)|`hien_mucs_v1:data/train-00005-of-00023.parquet:462`|hien_mucs_v1 / hi-en|11.55|Source|54|Repeated echo space dollar dollar  ·  start -8.81 dBFS vs P90 -6.71, endpoint 0.50995  ·  end -7.75 dBFS vs P90 -6.71, endpoint 0.27844|
|[2](../reports/v5_review_audio/02.wav)|`hi_shrutilipi_v1:hindi/train-00040-of-00196.parquet:475`|hi_shrutilipi_v1 / hi|3.76|Source|53|5.05 words/s, 16.2 nonspace characters/s  ·  start -10.21 dBFS vs P90 -10.45, endpoint 0.15369  ·  end -18.53 dBFS vs P90 -10.45, endpoint 0.11191  ·  Energy spread 11.5 dB  ·  मां → माँ|
|[3](../reports/v5_review_audio/03.wav)|`en_nptel:En-Indic/train-00014-of-00028.parquet:16865`|en_nptel / en|2.0|Source|50|5.00 words/s, 18.5 nonspace characters/s  ·  start -9.36 dBFS vs P90 -6.17, endpoint 0.18048  ·  end -16.59 dBFS vs P90 -6.17, endpoint 0.20563|
|[4](../reports/v5_review_audio/04.wav)|`en_nptel:En-Indic/train-00001-of-00028.parquet:19027`|en_nptel / en|14.56|Source|48|Repeated v k  ·  start -16.07 dBFS vs P90 -23.43, endpoint 0.1868  ·  end -14.01 dBFS vs P90 -23.43, endpoint 0.19226|
|[5](../reports/v5_review_audio/05.wav)|`hi_shrutilipi_v1:hindi/train-00026-of-00196.parquet:151`|hi_shrutilipi_v1 / hi|1.36|Audio|48|5.15 words/s, 16.2 nonspace characters/s  ·  start -8.29 dBFS vs P90 -8.22, endpoint 0.24942  ·  end -9.13 dBFS vs P90 -8.22, endpoint 0.18268  ·  Energy spread 10.6 dB|
|[6](../reports/v5_review_audio/06.wav)|`en_nptel:En-Indic/train-00001-of-00028.parquet:55567`|en_nptel / en|17.84|Transcript|46|Repeated initiation starting from the  ·  start -20.41 dBFS vs P90 -23.77, endpoint 0.10345  ·  end -21.28 dBFS vs P90 -23.77, endpoint 0.08569|
|[7](../reports/v5_review_audio/07.wav)|`hien_mucs_v1:data/train-00018-of-00023.parquet:898`|hien_mucs_v1 / hi-en|11.55|Language|44|start -5.01 dBFS vs P90 -6.2, endpoint 0.86554  ·  end -5.48 dBFS vs P90 -6.2, endpoint 0.21201  ·  Joined scripts हैंselect|
|[8](../reports/v5_review_audio/08.wav)|`hi_indicvoices:hindi/train-00011-of-00082.parquet:5157`|hi_indicvoices / hi|1.024|Transcript|37|5.86 words/s, 8.8 nonspace characters/s  ·  Repeated ओ के  ·  Possible unfinished ending ओ के ओ के ओ के  ·  CTC suggests extra target words (length ratio 0.889)  ·  start -22.36 dBFS vs P90 -23.96, endpoint 0.08386|
|[9](../reports/v5_review_audio/09.wav)|`hi_shrutilipi_v1:hindi/train-00038-of-00196.parquet:1434`|hi_shrutilipi_v1 / hi|4.16|Audio|37|Possible unfinished ending  तैयारियों की समीक्षा की  ·  start -5.53 dBFS vs P90 -7.61, endpoint 0.72711  ·  end -12.0 dBFS vs P90 -7.61, endpoint 0.15686  ·  Energy spread 7.6 dB|
|[10](../reports/v5_review_audio/10.wav)|`hien_mucs_v1:data/train-00020-of-00023.parquet:814`|hien_mucs_v1 / hi-en|4.55|Transcript|35|Repeated formation of bond  ·  end -20.21 dBFS vs P90 -16.41, endpoint 0.02274  ·  MUCS en to hi-en, 2 Devanagari token(s)|
|[11](../reports/v5_review_audio/11.wav)|`hien_mucs_v1:data/train-00010-of-00023.parquet:2009`|hien_mucs_v1 / hi-en|4.55|Language|29|end -15.35 dBFS vs P90 -21.14, endpoint 0.17929  ·  Joined scripts जैसेswitch  ·  MUCS en to hi-en, 1 Devanagari token(s)|
|[12](../reports/v5_review_audio/12.wav)|`vaani:IISc_VaaniProject_M_Punjab_Kapurthala_Isha80396fe05718_80396114509000099151_GENERIC_0972_9870_13800.wav`|vaani_hi / hi|3.93|Spelling|28|Repeated ईंटों का  ·  बांध → बाँध  ·  Check sense of बांध|
|[13](../reports/v5_review_audio/13.wav)|`vaani:IISc_VaaniProject_M_UttarPradesh_JyotibaPhuleNagar_95776788_0633540000_GENERIC_0621_13653_15360.wav`|vaani_hi / hi|1.7066875|Transcript|28|5.86 words/s, 17.0 nonspace characters/s  ·  CTC suggests extra target words (length ratio 0.724)  ·  start -9.91 dBFS vs P90 -11.24, endpoint 0.00497|
|[14](../reports/v5_review_audio/14.wav)|`hi_indicvoices:hindi/train-00045-of-00082.parquet:1901`|hi_indicvoices / hi|6.88|Transcript|27|Repeated ठीक है ठीक है  ·  CTC suggests extra target words (length ratio 0.96)|
|[15](../reports/v5_review_audio/15.wav)|`hi_indicvoices:hindi/train-00045-of-00082.parquet:1715`|hi_indicvoices / hi|2.368|Transcript|27|Repeated ठीक है ठीक है  ·  CTC suggests extra target words (length ratio 0.731)|
|[16](../reports/v5_review_audio/16.wav)|`vaani:IISc_VaaniProject_S_AndhraPradesh_Anantpur_98550_11297750_Anantpur-SPECIFIC_00357_166_9541.wav`|vaani_hi / hi|9.375|Spelling|26|Repeated बड़ी  ·  RMS -40.85 dBFS  ·  बांध → बाँध  ·  Check sense of बांध  ·  वहां → वहाँ|
|[17](../reports/v5_review_audio/17.wav)|`vaani:IISc_VaaniProject_K_Tripura_WestTripura_WestTripura844425030229134_035_WestTripura-SPECIFIC_01232_18860_20418.wav`|vaani_hi-en / hi-en|1.558|Transcript|26|5.78 words/s, 10.9 nonspace characters/s  ·  CTC suggests extra target words (length ratio 0.529)|
|[18](../reports/v5_review_audio/18.wav)|`hien_mucs_v1:data/train-00005-of-00023.parquet:2014`|hien_mucs_v1 / hi-en|4.55|Audio|26|start -23.33 dBFS vs P90 -11.4, endpoint 0.18207  ·  end -11.57 dBFS vs P90 -11.4, endpoint 0.12762  ·  72.97% quiet frames|
|[19](../reports/v5_review_audio/19.wav)|`hien_mucs_v1:data/train-00007-of-00023.parquet:73`|hien_mucs_v1 / en|2.55|Language|25|end -17.89 dBFS vs P90 -19.19, endpoint 0.26895  ·  Short MUCS English segment, verify spoken context  ·  Check sense of check|
|[20](../reports/v5_review_audio/20.wav)|`hi_kathbath:hindi/train-00022-of-00032.parquet:1363`|hi_kathbath / hi|6.9195625|Transcript|24|Repeated योजना का वित्त पोषण|
|[21](../reports/v5_review_audio/21.wav)|`hi_kathbath:hindi/train-00018-of-00032.parquet:1806`|hi_kathbath / hi|5.4335|Audio|23|2.105% near full scale, possible distortion|
|[22](../reports/v5_review_audio/22.wav)|`hi_indicvoices:hindi/train-00056-of-00082.parquet:707`|hi_indicvoices / hi|3.616|Audio|23|Repeated गाँव  ·  0.87977% near full scale, possible distortion|
|[23](../reports/v5_review_audio/23.wav)|`nisp_en:Mal_0004_Eng_f_0163.wav`|en_nisp / en|12.75|Transcript|21|Repeated dug and they|
|[24](../reports/v5_review_audio/24.wav)|`hi_cv27:common_voice_hi_34096485.mp3`|hi_cv27 / hi|8.856|Language|20|Check names vs switching: micromax eros now canvas plex tab|
|[25](../reports/v5_review_audio/25.wav)|`hi_cv27:common_voice_hi_26071321.mp3`|hi_cv27 / hi|5.688|Language|20|Check names vs switching: virtusa consulting services pvt ltd|
|[26](../reports/v5_review_audio/26.wav)|`hi_kathbath:hindi/train-00028-of-00032.parquet:2708`|hi_kathbath / hi|6.19975|Audio|19|0.95568% near full scale, possible distortion|
|[27](../reports/v5_review_audio/27.wav)|`hi_kathbath:hindi/train-00031-of-00032.parquet:1101`|hi_kathbath / hi|13.421125|Transcript|18|10 words in 13.42s, activity 65%  ·  CTC suggests untranscribed speech (length ratio 0.938)|
|[28](../reports/v5_review_audio/28.wav)|`hi_indicvoices:hindi/train-00004-of-00082.parquet:4081`|hi_indicvoices / hi|2.43|Audio|18|0.81533% near full scale, possible distortion|
|[29](../reports/v5_review_audio/29.wav)|`hi_kathbath:hindi/train-00028-of-00032.parquet:1992`|hi_kathbath / hi|7.058875|Audio|17|0.48786% near full scale, possible distortion|
|[30](../reports/v5_review_audio/30.wav)|`hi_cv27:common_voice_hi_27396603.mp3`|hi_cv27 / hi|5.508|Language|16|Check names vs switching: mi super sale xiaomi|
|[31](../reports/v5_review_audio/31.wav)|`hi_cv27:common_voice_hi_25154355.mp3`|hi_cv27 / hi|5.976|Language|16|Check names vs switching: resbird technologies pvt ltd|
|[32](../reports/v5_review_audio/32.wav)|`vaani:IISc_VaaniProject_M_Chhattisgarh_Sarguja_Sona07236_1223320000_GENERIC_1209_5294_11584.wav`|vaani_hi-en / hi-en|6.29|Spelling|15|start -14.61 dBFS vs P90 -11.98, endpoint 0.01083  ·  end -16.99 dBFS vs P90 -11.98, endpoint 0.04303  ·  color → colour  ·  Check sense of हंस|
|[33](../reports/v5_review_audio/33.wav)|`en_nptel:En-Indic/train-00014-of-00028.parquet:54683`|en_nptel / en|2.72|Source|15|Target begins before exact CTC suffix by so now (unscored CTC comparison)  ·  start -11.89 dBFS vs P90 -7.49, endpoint 0.33722|
|[34](../reports/v5_review_audio/34.wav)|`hien_mucs_v1:data/train-00020-of-00023.parquet:136`|hien_mucs_v1 / hi-en|7.55|Language|14|Joined scripts करेंthis  ·  MUCS en to hi-en, 2 Devanagari token(s)|
|[35](../reports/v5_review_audio/35.wav)|`vaani:IISc_VaaniProject_S_AndhraPradesh_Vishakapattanam_121048_12304418_Vishakapattanam-SPECIFIC_01441_211_10959.wav`|vaani_hi-en / hi-en|10.748|Spelling|10|Check sense of check  ·  Check sense of हंस|
|[36](../reports/v5_review_audio/36.wav)|`vaani:IISc_VaaniProject_M_Bihar_Vaishali_Anja08987_1737090000_GENERIC_1040_13965_19234.wav`|vaani_hi / hi|5.26925|Control|0|Seeded zero-score reference|
|[37](../reports/v5_review_audio/37.wav)|`vaani:IISc_VaaniProject_K_ArunachalPradesh_Longding_Longding844425030213142_041_Longding-SPECIFIC_00871_1476_6796.wav`|vaani_en / en|5.32|Control|0|Seeded zero-score reference|
|[38](../reports/v5_review_audio/38.wav)|`vaani:IISc_VaaniProject_S_AndhraPradesh_Vishakapattanam_99854_11038660_Vishakapattanam-SPECIFIC_00073_329_7473.wav`|vaani_hi-en / hi-en|7.144|Control|0|Seeded zero-score reference|
|[39](../reports/v5_review_audio/39.wav)|`en_cv21:common_voice_en_543079.mp3`|en_cv21_india / en|5.544|Control|0|Seeded zero-score reference|
|[40](../reports/v5_review_audio/40.wav)|`hi_kathbath:hindi/train-00022-of-00032.parquet:1564`|hi_kathbath / hi|4.5975625|Control|0|Seeded zero-score reference|
