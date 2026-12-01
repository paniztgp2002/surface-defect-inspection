"""Classical computer vision baseline: HOG features + logistic regression. No deep learning, runs on a laptop CPU.

Usage:
    python -m defect_inspection.classic_baseline
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from defect_inspection.data import CLASSES, DATA_DIR, load_splits
from defect_inspection.metrics import evaluate
from defect_inspection.preprocess import IMAGE_SIZE, load_image
from defect_inspection.train import MODEL_DIR, RUN_DIR

NAME = "hog_logistic_regression"


def hog_features(path) -> np.ndarray:
    image = np.asarray(load_image(path).resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    return hog(image, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def main() -> None:
    splits = load_splits()
    features = {name: np.stack([hog_features(DATA_DIR / p) for p in part["path"]]) for name, part in splits.groupby("split")}
    labels = {name: part["label"].map(CLASSES.index).to_numpy() for name, part in splits.groupby("split")}

    best = None
    for c in (0.01, 0.1, 1.0, 10.0):  # chosen on validation macro F1
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
        model.fit(features["train"], labels["train"])
        score = f1_score(labels["validation"], model.predict(features["validation"]), average="macro")
        if best is None or score > best[0]:
            best = (score, c, model)
    val_f1, c, model = best

    start = time.perf_counter()
    model.fit(features["train"], labels["train"])
    train_seconds = time.perf_counter() - start
    result = evaluate(model.predict_proba(features["test"]), labels["test"])

    test_paths = splits.loc[splits["split"] == "test", "path"].tolist()[:100]
    start = time.perf_counter()
    for p in test_paths:
        model.predict_proba(hog_features(DATA_DIR / p)[None, :])
    latency = (time.perf_counter() - start) / len(test_paths) * 1000

    MODEL_DIR.mkdir(exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{NAME}.joblib")
    run = {
        "model": NAME,
        "pretrained": False,
        "train_device": "cpu",
        "train_seconds": round(train_seconds, 1),
        "best_validation_macro_f1": round(float(val_f1), 4),
        "settings": {"C": c},
        "cpu_latency_ms": round(latency, 2),
        "size_mb": round((MODEL_DIR / f"{NAME}.joblib").stat().st_size / 1e6, 1),
        "test": result,
    }
    (RUN_DIR / f"{NAME}.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({k: v for k, v in run.items() if k != "test"} | {k: result[k] for k in ("accuracy", "macro_f1", "defect_recall", "false_alarm_rate")}))


if __name__ == "__main__":
    main()
