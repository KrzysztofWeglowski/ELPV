"""FastAPI: POST /predict, GET /health, GET /model-info (etap 7).

Preprocessing bez PyTorch/torchvision - tylko NumPy + Pillow (src/preprocess.py).
Wariant modelu (fp32/int8) wybierany zmienna srodowiskowa MODEL_VARIANT.
Model ladowany raz przy starcie.
"""
import json
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.preprocess import preprocess_image

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MAX_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/bmp", "image/tiff", "image/x-png"}

VARIANT = os.environ.get("MODEL_VARIANT", "fp32").lower()

app = FastAPI(title="ELPV Defect API", version="1.0.0")

_state = {}


def _load_model():
    import onnxruntime as ort
    path = MODELS_DIR / f"resnet18_layer4_{VARIANT}.onnx"
    if not path.exists():
        path = MODELS_DIR / f"resnet18_layer4_fp32.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    info_path = RESULTS_DIR / "model_info.json"
    info = json.load(open(info_path)) if info_path.exists() else {}
    _state.update(sess=sess, input_name=sess.get_inputs()[0].name,
                  path=str(path), info=info,
                  threshold=info.get("unknown_threshold", 0.5))


@app.on_event("startup")
def startup():
    _load_model()


@app.get("/health")
def health():
    return {"status": "ok", "variant": VARIANT}


@app.get("/model-info")
def model_info():
    info = dict(_state.get("info", {}))
    info["variant"] = VARIANT
    info["model_file"] = _state.get("path")
    return info


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415,
                            detail=f"Nieobslugiwany typ: {file.content_type}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"Plik wiekszy niz {MAX_BYTES // (1024*1024)} MB")
    try:
        x = preprocess_image(data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Uszkodzony obraz: {e}")

    out = _state["sess"].run(None, {_state["input_name"]: x})[0][0]
    probs = np.exp(out - out.max())
    probs = probs / probs.sum()
    top2 = np.argsort(-probs)[:2]
    classes = ["no_defect", "defect"]
    p_defect = float(probs[1])
    if p_defect < _state["threshold"]:
        prediction = "unknown"
    else:
        prediction = classes[int(top2[0])]
    return {
        "prediction": prediction,
        "probabilities": {c: round(float(probs[i]), 4)
                          for i, c in enumerate(classes)},
        "top_k": [{"class": classes[i], "prob": round(float(probs[i]), 4)}
                  for i in top2],
        "threshold": _state["threshold"],
    }
