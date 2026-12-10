"""Data access for the release scripts: split, patch paths, normalization and run names."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

# Names used in the article and the Zenodo deposit -> variant keys used inside dgrr_net/core.py.
MODELS = {
    "dgrr_net": "E2c",
    "global_only_conditioning": "E2a",
    "local_only_conditioning": "E2b",
    "without_naip": "no_optical",
    "without_terrain_derivatives": "no_derivatives",
}
SEEDS = (42, 123, 2026)
SPLIT_SHA256 = "7bcb1b3433c8edb5b3d18ebe555ccdead684810cc18f22c7ba84adc7f55a8d91"
COUNTS = {"train": 107, "val": 27, "test": 25, "unused_buffer": 54}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_split(split_csv, patches_dir, verify_hashes=None) -> pd.DataFrame:
    """Read split.csv and point each row at <patches_dir>/<roi_id>/<patch_name>.

    split.csv stores the original Colab path in `patch_file`; only the file name is used.
    If verify_hashes is a CSV (configs/patch_sha256.csv), every patch is checked against it.
    """
    split_csv = Path(split_csv)
    if sha256(split_csv) != SPLIT_SHA256:
        raise ValueError("split.csv differs from the published split (SHA-256 mismatch)")
    df = pd.read_csv(split_csv)
    if df.split.value_counts().to_dict() != COUNTS:
        raise ValueError("unexpected partition counts")
    root = Path(patches_dir)
    df["patch_file"] = [str(root / r / n) for r, n in zip(df.roi_id, df.patch_name)]
    if verify_hashes:
        ref = pd.read_csv(verify_hashes).set_index(["roi_id", "patch_name"])["sha256"]
        for row in df[df.split != "unused_buffer"].itertuples(index=False):
            if sha256(row.patch_file) != ref.loc[(row.roi_id, row.patch_name)]:
                raise ValueError(f"patch differs from the published patch: {row.patch_file}")
    return df


def load_normalization(path) -> dict:
    """Return {'x_mean','x_std','y_mean','y_std'} from the Zenodo normalization.json or the raw form."""
    d = json.loads(Path(path).read_text())
    if "channels" in d:
        ch = sorted(d["channels"], key=lambda c: c["index"])
        return dict(x_mean=[c["mean"] for c in ch], x_std=[c["std"] for c in ch],
                    y_mean=d["residual_target"]["mean_m"], y_std=d["residual_target"]["std_m"])
    return {k: d[k] for k in ("x_mean", "x_std", "y_mean", "y_std")}


def training_config(path=None) -> dict:
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "training.json"
    return json.loads(path.read_text())
