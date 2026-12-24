"""Analiza bledow: 10 najgorszych przykladow z testu (etap: repozytorium)."""
import json

import numpy as np
import onnxruntime as ort
import pandas as pd
from torch.utils.data import DataLoader

from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.dataset import ELPVDataset

strategy = "layer4"
ds = ELPVDataset(DATA_DIR / "test.csv", train=False)
loader = DataLoader(ds, batch_size=64, shuffle=False)
sess = ort.InferenceSession(str(MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"),
                            providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name

probs, labels, images = [], [], []
for x, y in loader:
    out = sess.run(None, {name: x.numpy()})[0]
    probs.append(out)
    labels.append(y.numpy())
    images.append(x.numpy())
probs = np.concatenate(probs)
labels = np.concatenate(labels)
images = np.concatenate(images)

p_defect = probs[:, 1]
pred = (p_defect > 0.5).astype(int)
wrong = pred != labels
srt = np.sort(probs, axis=1)
margin = srt[:, -1] - srt[:, -2]

# Najgorsze = bledne predykcje o najwiekszym marginesie (pewne bledy)
idx = np.where(wrong)[0]
idx = idx[np.argsort(-margin[idx])][:10]

df = pd.read_csv(DATA_DIR / "test.csv")
rows = []
for i in idx:
    rows.append(dict(
        image=df.iloc[i]["image"],
        true_label=int(labels[i]),
        pred_label=int(pred[i]),
        p_defect=round(float(p_defect[i]), 4),
        margin=round(float(margin[i]), 4),
    ))

with open(RESULTS_DIR / "error_analysis.json", "w") as f:
    json.dump(rows, f, indent=2)

# Wizualizacja
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
for ax, i in zip(axes.flat, idx):
    img = images[i].transpose(1, 2, 0)
    img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
    img = np.clip(img, 0, 1)
    ax.imshow(img.squeeze() if img.shape[0] == 3 else img)
    ax.set_title(f"{df.iloc[i]['image'][-12:]}
t={labels[i]} p={pred[i]}\nmargin={margin[i]:.2f}",
                 fontsize=8)
    ax.axis("off")
fig.suptitle("10 najgorszych bledow na zbiorze testowym (strategia layer4)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "figures" / "worst_errors.png", dpi=120)
print(json.dumps(rows, indent=2))
