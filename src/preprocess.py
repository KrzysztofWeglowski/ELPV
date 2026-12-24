"""Wspolny preprocessing w NumPy/Pillow - bez torch/torchvision.

Uzywany przez API (etap 7) oraz przez test zgodnosci z preprocessingiem
treningowym (torchvision.transforms). Musi dac dokladnie te same wejscia
co ELPVDataset z transformacja eval:
  Resize((224,224)) [PIL BILINEAR] -> Grayscale(3ch) -> ToTensor (/255)
  -> Normalize(ImageNet mean/std)
"""
import numpy as np
from PIL import Image

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Zwraca tensor (1, 3, 224, 224) float32, znormalizowany ImageNetem."""
    img = Image.open(image_bytes)
    img = img.convert("L")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...]
