"""Test zgodnosci preprocessingu API (NumPy/Pillow) z preprocessingiem treningowym."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import eval_transform
from src.preprocess import preprocess_image
from PIL import Image

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.png"))


@pytest.mark.skipif(not SAMPLES, reason="brak przykladow")
def test_api_preprocess_matches_torchvision():
    tf = eval_transform()
    for path in SAMPLES:
        raw = path.read_bytes()
        api_tensor = preprocess_image(raw)
        tv_tensor = tf(Image.open(path).convert("L")).unsqueeze(0).numpy()
        np.testing.assert_allclose(api_tensor, tv_tensor, rtol=1e-5, atol=1e-6)
