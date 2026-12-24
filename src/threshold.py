"""Dobor progu 'unknown' na zbiorze walidacyjnym (wymaganie kategorii A).

Skanuje progi prawdopodobienstwa klasy 'defect'; ponizej progu odpowiedz to
'unknown'. Kryterium: maksymalizacja macro-F1 na val przy odrzuceniu
ponizej progu (odrzuczone licza sie jako osobna klasa 'unknown' w F1).
"""
import json

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.dataset import ELPVDataset

strategy = "layer4"
ds = ELPVDataset(DATA_DIR / "val.csv", train=False)
loader = DataLoader(ds, batch_size=64, shuffle=False)
sess = ort.InferenceSession(str(MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"),
                            providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name

probs, labels = [], []
for x, y in loader:
    out = sess.run(None, {name: x.numpy()})[0]
    p = np.exp(out - out.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    probs.append(p[:, 1])
    labels.append(y.numpy())
p_defect = np.concatenate(probs)
y_true = np.concatenate(labels)

best = None
for thr in np.arange(0.05, 0.96, 0.01):
    pred = np.where(p_defect >= thr, (p_defect >= 0.5).astype(int), 2)  # 2 = unknown
    f1 = f1_score(y_true, pred, average="macro")
    if best is None or f1 > best[1]:
        best = (thr, f1)

threshold = round(float(best[0]), 2)
info = dict(
    strategy=strategy,
    unknown_threshold=threshold,
    val_macro_f1_with_unknown=round(float(best[1]), 4),
    rejection_rate_val=round(float((p_defect < threshold).mean()), 4),
)
with open(RESULTS_DIR / "model_info.json", "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))
