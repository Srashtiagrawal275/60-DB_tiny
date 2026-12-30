---
title: 60db Model 2
emoji: 🎤
colorFrom: blue
colorTo: green
sdk: gradio
python_version: "3.11"
app_file: app.py
pinned: false
---
# 60db Model 2 V5
Record or upload up to 60 seconds of speech. The Space transcribes the clip after recording stops. Hindi, Indian English and Hinglish share one decoder.

The equal-weight average of updates 36,200 and 36,450 achieved 71.06% word accuracy on 1,714 Vaani development clips. Word accuracy means 100% minus the word error rate. On 14 separately reviewed microphone clips it scored 35.82%. Neither figure predicts accuracy for a new user.

Audio is sent to this private Space for processing. Use only audio you have permission to share. The app does not log transcripts or train on submissions. Gradio may retain temporary uploads until cleanup.

Includes Zipformer2 components from icefall under Apache 2.0. See src/models/zipformer2/LICENSE and PATCHES.md.
