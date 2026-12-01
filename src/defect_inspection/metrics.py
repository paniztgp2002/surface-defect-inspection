"""Evaluation shared by every model: overall scores plus the numbers an inspection line cares about."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from defect_inspection.data import CLASSES, OK_CLASS

OK_INDEX = CLASSES.index(OK_CLASS)
REVIEW_THRESHOLDS = (0.5, 0.7, 0.9, 0.97)


def evaluate(probabilities: np.ndarray, true_ids: np.ndarray) -> dict:
    predicted = probabilities.argmax(axis=1)
    is_defect = true_ids != OK_INDEX
    flagged = predicted != OK_INDEX
    return {
        "accuracy": round(float(accuracy_score(true_ids, predicted)), 4),
        "macro_f1": round(float(f1_score(true_ids, predicted, average="macro")), 4),
        # Missing a defect ships a bad part, so defect recall matters more than overall accuracy.
        "defect_recall": round(float(flagged[is_defect].mean()), 4),
        "false_alarm_rate": round(float(flagged[~is_defect].mean()), 4),
        "recall_by_class": {c: round(float(r), 3) for c, r in zip(CLASSES, recall_score(true_ids, predicted, labels=range(len(CLASSES)), average=None, zero_division=0))},
        "confusion_matrix": confusion_matrix(true_ids, predicted, labels=range(len(CLASSES))).tolist(),
        "review_policy": review_table(probabilities, true_ids),
    }


def review_table(probabilities: np.ndarray, true_ids: np.ndarray) -> list[dict]:
    """A tile passes automatically only if the model is at least `threshold` sure it is defect-free.

    Everything else goes to a person. Higher thresholds catch more defects but send more good tiles to review.
    """
    is_defect = true_ids != OK_INDEX
    rows = []
    for t in REVIEW_THRESHOLDS:
        auto_pass = probabilities[:, OK_INDEX] >= t
        rows.append(
            {
                "threshold": t,
                "defects_missed": int((auto_pass & is_defect).sum()),
                "defect_recall": round(float((~auto_pass)[is_defect].mean()), 4),
                "good_tiles_sent_to_review": round(float((~auto_pass)[~is_defect].mean()), 4),
            }
        )
    return rows
