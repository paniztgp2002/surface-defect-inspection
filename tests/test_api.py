"""API and preprocessing tests. They build a tiny stand-in ONNX model, so CI needs no trained weights or PyTorch."""

import io
import json

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from defect_inspection.preprocess import IMAGE_SIZE, to_array

CLASSES = ["free", "blowhole", "break", "crack", "fray", "uneven"]


def tiny_model(path, free_bias: float):
    """Global average pool + linear layer. `free_bias` controls how sure it is that a tile is defect-free."""
    weights = np.zeros((3, len(CLASSES)), dtype=np.float32)
    bias = np.zeros(len(CLASSES), dtype=np.float32)
    bias[0] = free_bias
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("Gemm", ["flat", "W", "B"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, IMAGE_SIZE, IMAGE_SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", len(CLASSES)])],
        [helper.make_tensor("W", TensorProto.FLOAT, weights.shape, weights.ravel()), helper.make_tensor("B", TensorProto.FLOAT, bias.shape, bias)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8  # readable by any recent onnxruntime
    onnx.save(model, path / "defect_classifier.onnx")
    (path / "model_info.json").write_text(json.dumps({"model": "tiny", "classes": CLASSES, "ok_class": "free", "image_size": IMAGE_SIZE}))


def client_with(tmp_path, monkeypatch, free_bias):
    tiny_model(tmp_path, free_bias)
    import defect_inspection.api as api

    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api.get_model.cache_clear()
    return TestClient(api.app)


def jpeg(size=(300, 250)) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, size[::-1], dtype=np.uint8)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_confident_defect_free_tile_passes(tmp_path, monkeypatch):
    client = client_with(tmp_path, monkeypatch, free_bias=10.0)
    body = client.post("/inspect", files={"image": ("t.jpg", jpeg(), "image/jpeg")}).json()
    assert body["predicted"] == "free"
    assert body["decision"] == "pass"
    assert abs(sum(s["probability"] for s in body["scores"]) - 1) < 1e-3


def test_unsure_tile_goes_to_inspector(tmp_path, monkeypatch):
    client = client_with(tmp_path, monkeypatch, free_bias=1.0)  # about 35% sure it is defect-free
    body = client.post("/inspect", files={"image": ("t.jpg", jpeg(), "image/jpeg")}).json()
    assert body["decision"] == "send_to_inspector"


def test_rejects_non_image(tmp_path, monkeypatch):
    client = client_with(tmp_path, monkeypatch, free_bias=10.0)
    assert client.post("/inspect", files={"image": ("t.txt", b"not an image", "text/plain")}).status_code == 422


def test_samples_index_lists_every_class(tmp_path, monkeypatch):
    client = client_with(tmp_path, monkeypatch, free_bias=10.0)
    labels = {r["label"] for r in client.get("/samples-index").json()}
    assert labels == set(CLASSES)


@pytest.mark.parametrize("size", [(100, 400), (640, 230)])
def test_preprocessing_shape_and_normalization(size):
    array = to_array(Image.new("L", size, color=128))
    assert array.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert array.dtype == np.float32
    assert np.allclose(array[0], (128 / 255 - 0.485) / 0.229, atol=1e-4)
