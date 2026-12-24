"""Kwantyzacja INT8 (etap 6): statyczna z kalibracja na probkach train + dynamiczna."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                       QuantType, quantize_dynamic, quantize_static)
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.config import CALIB_SAMPLES, DATA_DIR, MODELS_DIR, RESULTS_DIR, SEED
from src.dataset import ELPVDataset


class CalibReader(CalibrationDataReader):
    def __init__(self, loader, n):
        self.data = iter(loader)
        self.n = n
        self.count = 0

    def get_next(self):
        if self.count >= self.n:
            return None
        try:
            images, _ = next(self.data)
        except StopIteration:
            return None
        self.count += 1
        return {"input": images.numpy()}


def eval_ort(model_path, ds):
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    preds, labels = [], []
    for images, y in loader:
        out = sess.run(None, {name: images.numpy()})[0]
        preds.append(out.argmax(1))
        labels.append(y.numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return dict(acc=round(accuracy_score(labels, preds), 4),
                f1_macro=round(f1_score(labels, preds, average="macro"), 4))


def quantize(strategy: str):
    fp32_path = MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"
    int8_path = MODELS_DIR / f"resnet18_{strategy}_int8.onnx"
    dyn_path = MODELS_DIR / f"resnet18_{strategy}_dynamic.onnx"

    np.random.seed(SEED)
    calib_ds = ELPVDataset(DATA_DIR / "train.csv", train=False)
    idx = np.random.permutation(len(calib_ds))[:CALIB_SAMPLES]
    calib_subset = type(calib_ds)  # placeholder
    import pandas as pd
    df = pd.read_csv(DATA_DIR / "train.csv").iloc[idx]
    calib_df_path = RESULTS_DIR / "calib_subset.csv"
    df.to_csv(calib_df_path, index=False)
    calib_ds2 = ELPVDataset(calib_df_path, train=False)
    calib_loader = DataLoader(calib_ds2, batch_size=32, shuffle=False)

    quantize_static(
        str(fp32_path), str(int8_path),
        calibration_data_reader=CalibReader(calib_loader, CALIB_SAMPLES),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QUInt8,
    )
    quantize_dynamic(str(fp32_path), str(dyn_path), weight_type=QuantType.QUInt8)

    test_ds = ELPVDataset(DATA_DIR / "test.csv", train=False)
    metrics = dict(
        strategy=strategy,
        fp32=eval_ort(fp32_path, test_ds),
        int8_static=eval_ort(int8_path, test_ds),
        int8_dynamic=eval_ort(dyn_path, test_ds),
        sizes_mb=dict(
            fp32=round(fp32_path.stat().st_size / 1e6, 2),
            int8_static=round(int8_path.stat().st_size / 1e6, 2),
            int8_dynamic=round(dyn_path.stat().st_size / 1e6, 2),
        ),
        calib_samples=CALIB_SAMPLES,
    )
    drop = metrics["fp32"]["f1_macro"] - metrics["int8_static"]["f1_macro"]
    metrics["f1_drop_static_pp"] = round(drop * 100, 2)
    with open(RESULTS_DIR / f"quantization_{strategy}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    import sys
    quantize(sys.argv[1] if len(sys.argv) > 1 else "layer4")
