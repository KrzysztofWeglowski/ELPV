"""Test zgodnosci PyTorch <-> ONNX Runtime na przykladowych wejsciach z repo."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import create_model, configure_strategy
from src.preprocess import preprocess_image

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.png"))
ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "resnet18_layer4_fp32.onnx"
CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "resnet18_layer4.pth"


@pytest.mark.skipif(not SAMPLES, reason="brak przykladow w data/samples")
def test_onnx_matches_torch():
    model = create_model(pretrained=True)
    model, _ = configure_strategy(model, "layer4")
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    model.eval()

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    for path in SAMPLES:
        x = preprocess_image(path.read_bytes())
        t_out = model(torch.from_numpy(x)).numpy()
        o_out = sess.run(None, {name: x})[0]
        np.testing.assert_allclose(t_out, o_out, rtol=1e-3, atol=1e-5)
        assert t_out.argmax(1) == o_out.argmax(1)


def test_dynamic_batch():
    """Eksport z dynamicznym batchem - batch 4 musi dzialac."""
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.stack([preprocess_image(p.read_bytes()) for p in SAMPLES[:3]])
    out = sess.run(None, {name: x})[0]
    assert out.shape == (len(SAMPLES[:3]), 2)
