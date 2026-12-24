"""Baseline bez uczenia glebokiego (etap 2): klasa wiekszosciowa i srednia z train."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import DATA_DIR, RESULTS_DIR

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "val.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

y_test = test["label"].values

# 1) Klasa wiekszosciowa z train
majority = train["label"].mode()[0]
pred_majority = np.full_like(y_test, majority)

# 2) Oracle: prog 0.5 na kolumnie "probability" ze zbioru.
# UWAGA: kolumna probability w zbiorze ELPV wycieka etykiecie (acc=1.0),
# wiec to nie jest prawdziwy baseline bez DL - tylko gorna granica.
pred_prob = (test["probability"] > 0.5).astype(int)

results = {
    "majority_class": {
        "class": int(majority),
        "test_acc": round(accuracy_score(y_test, pred_majority), 4),
        "test_f1_macro": round(f1_score(y_test, pred_majority, average="macro"), 4),
    },
    "oracle_probability_leak": {
        "test_acc": round(accuracy_score(y_test, pred_prob), 4),
        "test_f1_macro": round(f1_score(y_test, pred_prob, average="macro"), 4),
        "note": "kolumna probability w zbiorze wycieka etykiecie; acc=1.0 to gorna granica, nie baseline",
    },
}
with open(RESULTS_DIR / "metrics_baselines.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
