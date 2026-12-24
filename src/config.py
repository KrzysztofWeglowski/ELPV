from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001
SEED = 42

# Benchmark: jawnie ustawiona liczba watkow (wymaganie pipeline'u)
BENCH_THREADS = 4
BENCH_WARMUP = 10
BENCH_RUNS_B1 = 200
BENCH_RUNS_B8 = 100

# Kalibracja INT8 (wymaganie: 100-500 probek z train)
CALIB_SAMPLES = 300

# ONNX export
OPSET = 17

for d in [CHECKPOINT_DIR, RESULTS_DIR, MODELS_DIR, SAMPLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)
