# December 22 checkpoint decision

WER / CER in percent on the same offline development panel.

|Model|English|Hinglish|Hindi|
|---|---|---|---|
|avg|31.48 / 14.97|30.51 / 16.77|25.43 / 11.07|
|36450|33.72 / 15.82|32.76 / 18.51|28.02 / 12.68|
|clean36460|35.57 / 16.81|32.44 / 18.03|27.57 / 12.12|
|noise36460|35.79 / 17.04|32.36 / 17.97|27.65 / 12.17|
|clean36470|33.68 / 15.51|32.62 / 18.46|25.32 / 11.89|
|noise36470|34.32 / 15.72|32.46 / 18.29|25.5 / 12.08|
|clean36480|33.92 / 15.51|32.32 / 18.04|26.99 / 12.88|
|noise36480|34.57 / 15.61|32.66 / 18.4|27.37 / 13.23|
|clean36490|33.97 / 15.67|31.77 / 17.59|26.16 / 11.96|
|noise36490|34.46 / 15.93|32.4 / 18.06|26.55 / 12.01|
|clean36500|33.9 / 15.48|31.46 / 17.29|26.01 / 11.99|
|noise36500|34.35 / 15.24|31.9 / 17.56|26.66 / 12.39|

Retain the average. Clean 36470 improved Hindi final word accuracy by 26.05 points, but the paired 95% speaker interval for Hindi WER change spans -0.99 to +0.75 points. Hindi CER rose 0.82 points. No intermediate checkpoint warrants promotion.

## Training diagnosis

At 36450 the 150 randomly selected pilot Vaani clips per language scored 17.78% English, 18.21% Hinglish and 19.21% Hindi WER. The corresponding development results were 33.72%, 32.76% and 28.02%. These samples differ in difficulty and potentially label conventions. The gap suggests weaker recognition on new speech. It cannot establish overfitting or a capacity limit.

The loaded network has 16,256,669 parameters. The earlier related 16,250,525-parameter C1 passed the 664-clip fit test. A larger Conformer changed the loss and decoder too. This is not a controlled test of increasing width. Keep architecture unchanged.

## Training decision and experiment design

1. Review the private 90-clip sample. Report mismatches among judged clips, uncertain counts and Wilson intervals separately by language. Weight overall rates by screened clip counts. Verify corrections independently before editing labels. Do not extrapolate accent or microphone identity.
2. Reserve speaker-disjoint phone validation recordings covering clean, traffic, competing voices, fast and combined speech. Keep evaluation noise sources separate from training. Freeze the release test set.
3. On private Kaggle compare matched 250-update continuations from the same 36200 state using the existing schedule and a quarter learning rate. Use identical batches, no new augmentation, checkpoints every ten updates and a watcher. Track train and development WER and CER every 50 updates, plus final words, language switches and mobile latency. Compare against the frozen average as well as the other branch.
4. If better optimization fails, compare current and wider encoders from scratch on identical training data, tokenizer, decoder, seed and audio budgets. Measure exported size, peak phone memory and streaming speed. Do not infer capacity from a short pilot alone.
5. Only test targeted noise and speed changes separately after a clean baseline is stable. Hold full training until independent improvements repeat without language regressions. Release target below 10% WER and CER per language. No training submitted by this audit.
