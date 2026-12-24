"""Test zgodnosci PyTorch <-> ONNX Runtime na CALYM zbiorze testowym (etap 4)."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.dataset import ELPVDataset
from src.model import create_model, configure_strategy


def run_consistency(strategy: str):
    ds = ELPVDataset(DATA_DIR / "test.csv", train=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = create_model(pretrained=(strategy != "scratch"))
    model, _ = configure_strategy(model, strategy)
    model.load_state_dict(torch.load(f"checkpoints/resnet18_{strategy}.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()

    sess = ort.InferenceSession(str(MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"),
                                providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    torch_logits, onnx_logits, labels = [], [], []
    with torch.inference_mode():
        for images, y in loader:
            t_out = model(images).numpy()
            o_out = sess.run(None, {input_name: images.numpy()})[0]
            torch_logits.append(t_out)
            onnx_logits.append(o_out)
            labels.append(y.numpy())

    T = np.concatenate(torch_logits)
    O = np.concatenate(onnx_logits)
    y = np.concatenate(labels)

    abs_diff = np.abs(T - O)
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())

    # Wymaganie: np.testing.assert_allclose(rtol=1e-3, atol=1e-5)
    try:
        np.testing.assert_allclose(T, O, rtol=1e-3, atol=1e-5)
        allclose_ok = True
    except AssertionError as e:
        allclose_ok = False
        allclose_err = str(e)

    pred_t = T.argmax(1)
    pred_o = O.argmax(1)
    agree = float((pred_t == pred_o).mean())

    # Analiza rozbieznych predykcji: czy na granicy decyzji?
    srt = np.sort(O, axis=1)
    margin = srt[:, -1] - srt[:, -2]  # roznica miedzy dwiema najlepszymi klasami
    mism = pred_t != pred_o
    analysis = dict(
        n_mismatch=int(mism.sum()),
        mismatch_margin_mean=float(margin[mism].mean()) if mism.any() else None,
        overall_margin_mean=float(margin.mean()),
        mismatch_margin_median=float(np.median(margin[mism])) if mism.any() else None,
    )

    result = dict(strategy=strategy, n_test=len(y),
                  max_output_diff=max_diff, mean_output_diff=mean_diff,
                  assert_allclose_ok=allclose_ok,
                  prediction_agreement=agree,
                  mismatch_analysis=analysis)
    with open(RESULTS_DIR / f"consistency_{strategy}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys
    run_consistency(sys.argv[1] if len(sys.argv) > 1 else "layer4")
