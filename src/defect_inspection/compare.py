"""Collect every model run into one comparison report (reports/results.md)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "reports" / "runs"
ORDER = ["hog_logistic_regression", "small_cnn", "mobilenet_v3_small", "resnet18"]


def load_runs(run_dir: Path = RUN_DIR) -> list[dict]:
    runs = [json.loads(p.read_text()) for p in run_dir.glob("*.json")]
    return sorted(runs, key=lambda r: ORDER.index(r["model"]) if r["model"] in ORDER else len(ORDER))


def render(runs: list[dict], deployed: str | None = None) -> str:
    lines = [
        "# Model comparison (held-out test tiles, grouped split)",
        "",
        "| Model | Pretrained | Accuracy | Macro F1 | Defect recall | False alarm rate | CPU latency (ms) | Size (MB) | Train time (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        t = r["test"]
        name = r["model"] + (" (deployed)" if r["model"] == deployed else "")
        train = f"{r['train_seconds']} ({r['train_device']})" if r["train_device"] != "cpu" else f"{r['train_seconds']} (cpu)"
        lines.append(
            f"| {name} | {'yes' if r['pretrained'] else 'no'} | {t['accuracy']:.3f} | {t['macro_f1']:.3f} | {t['defect_recall']:.3f} | "
            f"{t['false_alarm_rate']:.3f} | {r['cpu_latency_ms']} | {r['size_mb']} | {train} |"
        )
    lines += ["", "## Recall by defect type", "", "| Model | " + " | ".join(runs[0]["test"]["recall_by_class"]) + " |", "|---|" + "---|" * len(runs[0]["test"]["recall_by_class"])]
    for r in runs:
        lines.append(f"| {r['model']} | " + " | ".join(f"{v:.2f}" for v in r["test"]["recall_by_class"].values()) + " |")
    lines += ["", "## Review policy (a tile passes only if the model is this sure it is defect-free)", ""]
    for r in runs:
        lines += [f"**{r['model']}**", "", "| Threshold | Defects missed | Defect recall | Good tiles sent to review |", "|---|---|---|---|"]
        lines += [f"| {p['threshold']} | {p['defects_missed']} | {p['defect_recall']:.1%} | {p['good_tiles_sent_to_review']:.1%} |" for p in r["test"]["review_policy"]]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    info_path = ROOT / "models" / "model_info.json"
    deployed = json.loads(info_path.read_text())["model"] if info_path.exists() else None
    (ROOT / "reports" / "results.md").write_text(render(load_runs(), deployed))
    print((ROOT / "reports" / "results.md").read_text())


if __name__ == "__main__":
    main()
