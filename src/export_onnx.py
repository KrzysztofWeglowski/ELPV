"""Eksport modelu do ONNX (etap 3): dynamiczny batch, onnx.checker, zrzut grafu."""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch.utils.data import DataLoader

from src.config import DATA_DIR, MODELS_DIR, OPSET, RESULTS_DIR
from src.dataset import ELPVDataset
from src.model import create_model, configure_strategy


def export(strategy: str, ckpt: Path) -> Path:
    model = create_model(pretrained=(strategy != "scratch"))
    model, _ = configure_strategy(model, strategy)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    out_path = MODELS_DIR / f"resnet18_{strategy}_fp32.onnx"

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,  # klasyczny eksporter TorchScript
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    info = dict(
        strategy=strategy,
        path=str(out_path),
        opset=OPSET,
        exporter=f"torch.onnx.export (TorchScript, dynamo=False), torch {torch.__version__}",
        inputs=[(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                for i in onnx_model.graph.input],
        outputs=[(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
                 for o in onnx_model.graph.output],
        n_nodes=len(onnx_model.graph.node),
        size_mb=round(out_path.stat().st_size / 1e6, 2),
    )
    with open(RESULTS_DIR / f"onnx_info_{strategy}.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
    return out_path


if __name__ == "__main__":
    strategy = sys.argv[1] if len(sys.argv) > 1 else "layer4"
    ckpt = Path(f"checkpoints/resnet18_{strategy}.pth")
    export(strategy, ckpt)
