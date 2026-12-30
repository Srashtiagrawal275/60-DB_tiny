"""Stream the existing 300 validation fixtures to the browser test over a pipe."""
from pathlib import Path
import csv, base64, json
import numpy as np

reports=Path(__file__).resolve().parents[1]/'reports'
with np.load(reports/'model2_v5_averaged_qualification/dev_audio.npz') as audio, (reports/'model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig') as f:
    for i,row in enumerate(csv.DictReader(f)):
        samples=audio[row['id']]
        assert samples.dtype==np.int16
        print(json.dumps([i,row['offline'].strip(),base64.b64encode(samples.tobytes()).decode()]))
