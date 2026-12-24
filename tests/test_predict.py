"""Test POST /predict na przykladowych wejsciach z repozytorium (etap 9)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import app

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.png"))
client = TestClient(app)


@pytest.mark.skipif(not SAMPLES, reason="brak przykladow w data/samples")
def test_predict_samples():
    for path in SAMPLES:
        r = client.post("/predict", files={"file": (path.name, path.read_bytes(), "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert body["prediction"] in {"defect", "no_defect", "unknown"}
        assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    assert "variant" in r.json()


def test_bad_content_type():
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_too_large_file():
    r = client.post("/predict", files={"file": ("big.png", b"\x89PNG" + b"0" * (6 * 1024 * 1024), "image/png")})
    assert r.status_code == 413


def test_corrupt_image():
    r = client.post("/predict", files={"file": ("bad.png", b"not an image", "image/png")})
    assert r.status_code == 422
