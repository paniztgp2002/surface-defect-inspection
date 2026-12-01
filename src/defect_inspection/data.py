"""Download the magnetic tile surface defect dataset and make a fixed train/validation/test split.

1,344 grayscale images of magnetic tiles in 6 classes: 5 defect types and defect-free ("free").
Source: Huang, Qiu and Yuan, "Surface defect saliency of magnetic tile", The Visual Computer, 2020.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

REPO_URL = "https://github.com/abin24/Magnetic-tile-defect-datasets..git"
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "magnetic_tile"
SPLIT_PATH = ROOT / "splits" / "tile_splits.csv"  # committed, so every run and machine uses the same split

CLASSES = ["free", "blowhole", "break", "crack", "fray", "uneven"]
OK_CLASS = "free"
DUPLICATE_SIMILARITY = 0.97


def download_if_missing(data_dir: Path = DATA_DIR) -> Path:
    if not data_dir.exists():
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(data_dir)], check=True)
    return data_dir


def list_images(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per image. Each class folder also holds .png masks, which are not used here."""
    rows = []
    for folder in sorted(data_dir.glob("MT_*")):
        label = folder.name.removeprefix("MT_").lower()
        for path in sorted((folder / "Imgs").glob("*.jpg")):
            rows.append({"path": str(path.relative_to(data_dir)), "label": label})
    return pd.DataFrame(rows)


def near_duplicate_groups(images: pd.DataFrame, data_dir: Path = DATA_DIR, threshold: float = DUPLICATE_SIMILARITY) -> np.ndarray:
    """Group images that show the same tile.

    The dataset photographs each tile several times under different exposures (files exp1 to exp6 with
    different numbers), so a random split puts near-copies of a test image in the training set. Images are
    compared as small, mean-centred thumbnails; any pair with cosine similarity above `threshold` is joined,
    and connected pairs form one group.
    """
    def thumbnail(path):
        pixels = np.asarray(Image.open(data_dir / path).convert("L").resize((24, 24)), dtype=np.float32).ravel()
        pixels -= pixels.mean()
        return pixels / (np.linalg.norm(pixels) + 1e-6)

    vectors = np.stack([thumbnail(p) for p in images["path"]])
    _, groups = connected_components(csr_matrix(vectors @ vectors.T > threshold), directed=False)
    return groups


def make_splits(images: pd.DataFrame, groups: np.ndarray, seed: int = 42) -> pd.DataFrame:
    """About 70/15/15, stratified by class, with every group of near-duplicates kept in one split."""
    images = images.assign(group=groups)
    group_label = images.groupby("group")["label"].agg(lambda s: s.mode().iloc[0])
    rng = np.random.default_rng(seed)
    assignment = {}
    for label in sorted(group_label.unique()):
        ids = group_label[group_label == label].index.to_numpy().copy()
        rng.shuffle(ids)
        sizes = images[images["group"].isin(ids)].groupby("group").size()
        total, filled = sizes.sum(), {"test": 0, "validation": 0}
        for gid in ids:
            target = next((s for s in ("test", "validation") if filled[s] < 0.15 * total), "train")
            assignment[gid] = target
            if target != "train":
                filled[target] += sizes[gid]
    images["split"] = images["group"].map(assignment)
    return images.sort_values(["split", "label", "path"]).reset_index(drop=True)


def load_splits() -> pd.DataFrame:
    """The split is saved once and reused, so every model is compared on exactly the same images."""
    download_if_missing()
    if not SPLIT_PATH.exists():
        images = list_images()
        make_splits(images, near_duplicate_groups(images)).to_csv(SPLIT_PATH, index=False)
    return pd.read_csv(SPLIT_PATH)
