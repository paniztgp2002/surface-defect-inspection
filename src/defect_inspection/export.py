"""Export a trained CNN to ONNX for serving, and check it gives the same answers as PyTorch.

Usage:
    python -m defect_inspection.export --model mobilenet_v3_small

The API runs the ONNX file with onnxruntime, so the server doesn't need PyTorch (a much smaller image).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch

from defect_inspection.data import CLASSES, DATA_DIR, OK_CLASS, load_splits
from defect_inspection.preprocess import IMAGE_SIZE, load_image, to_array
from defect_inspection.train import MODEL_DIR, RUN_DIR, build_model

ONNX_PATH = MODEL_DIR / "defect_classifier.onnx"
INFO_PATH = MODEL_DIR / "model_info.json"


def choose_model() -> str:
    """Pick the CNN with the best validation macro F1; on a near tie (within 0.01), the faster one wins."""
    runs = [json.loads(p.read_text()) for p in RUN_DIR.glob("*.json")]
    runs = [r for r in runs if (MODEL_DIR / f"{r['model']}.pt").exists()]
    best = max(r["best_validation_macro_f1"] for r in runs)
    close = [r for r in runs if r["best_validation_macro_f1"] >= best - 0.01]
    return min(close, key=lambda r: r["cpu_latency_ms"])["model"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="auto", help="a model name, or 'auto' for the best validation macro F1")
    args = parser.parse_args()
    if args.model == "auto":
        args.model = choose_model()
        print(f"chosen on validation: {args.model}")

    model = build_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(MODEL_DIR / f"{args.model}.pt", map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model, dummy, ONNX_PATH, input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False,
    )

    test = load_splits().query("split == 'test'")
    batch = np.stack([to_array(load_image(DATA_DIR / p)) for p in test["path"]]).astype(np.float32)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(None, {"image": batch})[0]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(batch)).numpy()
    max_diff = float(np.abs(onnx_logits - torch_logits).max())
    same_predictions = float((onnx_logits.argmax(1) == torch_logits.argmax(1)).mean())

    single = batch[:1]
    session.run(None, {"image": single})
    start = time.perf_counter()
    for _ in range(100):
        session.run(None, {"image": single})
    latency = (time.perf_counter() - start) / 100 * 1000

    info = {
        "model": args.model,
        "classes": CLASSES,
        "ok_class": OK_CLASS,
        "image_size": IMAGE_SIZE,
        "onnx_size_mb": round(ONNX_PATH.stat().st_size / 1e6, 1),
        "onnx_cpu_latency_ms": round(latency, 2),
        "max_logit_difference_vs_pytorch": round(max_diff, 6),
        "same_prediction_share_vs_pytorch": same_predictions,
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    assert same_predictions == 1.0, "ONNX and PyTorch disagree on some test images"


if __name__ == "__main__":
    main()
