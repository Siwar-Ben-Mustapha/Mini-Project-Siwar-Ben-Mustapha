"""Predict data/test with model.pt (GPU if available) and write submission.csv + test_probs.pt (cache used by the app).
    python predict_test.py
This only writes files. It does NOT contact the leaderboard: submitting is done by hand, in the Submit tab."""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from model import CLASSES, load_model, predict

MODEL = sys.argv[1] if len(sys.argv) > 1 else "model.pt"          # optional: python predict_test.py versions/v2/model.pt versions/v2
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
model = load_model(MODEL)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
files = sorted(Path("data/test").glob("*.jpg"))
probs = torch.cat([predict(model, [Image.open(f).convert("RGB") for f in files[i:i + 32]]) for i in range(0, len(files), 32)])
ids = [f.stem for f in files]
torch.save({"model_md5": hashlib.md5(Path(MODEL).read_bytes()).hexdigest(), "ids": ids, "probs": probs}, str(OUT / "test_probs.pt"))
pd.DataFrame({"id": ids, "prediction": [CLASSES[k] for k in probs.argmax(1).tolist()]}).to_csv(OUT / "submission.csv", index=False)
print(len(ids), "images ->", "submission.csv;", "predicted per class:", torch.bincount(probs.argmax(1), minlength=5).tolist())
