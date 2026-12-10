# ==================================================================================================
# GDEMSR TRACK-1 — PHASE-8B
# BICUBIC PROVENANCE RESOLUTION + SRCNN-DEM TRAINING AND SCREENING EVALUATION
#
# This phase:
#   1. Verifies the completed Phase-8A protocol and registry.
#   2. Audits project assets/code for a defensible native-30 m or bicubic-interpolation provenance.
#   3. Never fabricates a bicubic baseline by downsampling the already interpolated srtm_bc surface.
#   4. Trains the registered single-modal SRCNN-DEM baseline on Protocol-A train patches only.
#   5. Selects the checkpoint using pooled validation elevation MAE only.
#   6. Produces frozen validation/test predictions and screening elevation metrics.
#   7. Records parameter count, inference latency and peak GPU memory.
#
# IMPORTANT:
#   - No test-set tuning or checkpoint selection is performed.
#   - Final terrain and hydrology metrics remain reserved for the unified Phase-8F evaluator.
#   - The run may complete with bicubic still pending; Phase-8F must not claim a bicubic result until
#     provenance or an aligned native 30 m source is verified.
# ==================================================================================================

# --------------------------------------------------------------------------------------------------
# 0. Mount Google Drive
# --------------------------------------------------------------------------------------------------
from pathlib import Path

try:
    from google.colab import drive

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    else:
        print("Google Drive already mounted.")
except ImportError:
    print("Not running inside Google Colab; assuming project paths are already accessible.")


# --------------------------------------------------------------------------------------------------
# 1. Imports
# --------------------------------------------------------------------------------------------------
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------------------------------
# 2. Frozen configuration
# --------------------------------------------------------------------------------------------------
PHASE = "Phase-8B"
STAGE = "bicubic_provenance_and_srcnn_dem"
SEED = 42
PATCH_SIZE = 256
EXPECTED_TEST_PATCHES = 25
EXPECTED_TEST_VALID_PIXELS = 1_627_964
EXPECTED_SPLIT_COUNTS = {
    "train": 107,
    "val": 27,
    "test": 25,
    "unused_buffer": 54,
}

# Registered Phase-8A training contract.
MAX_EPOCHS = 80
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5
GRADIENT_CLIP_NORM = 5.0
MIN_EPOCHS_BEFORE_STOP = 20
EARLY_STOPPING_PATIENCE = 15
RESIDUAL_L1_WEIGHT = 1.0
SLOPE_L1_WEIGHT = 0.5
NUM_WORKERS = 2
USE_MIXED_PRECISION = True

# Rerun behavior. A previously completed, configuration-compatible SRCNN run is reused.
REUSE_COMPLETED_RUN = True
FORCE_RETRAIN = False

# Provenance scanning limits.
MAX_TEXT_FILE_BYTES = 20 * 1024 * 1024
MAX_PROVENANCE_SNIPPETS = 250
SEARCH_EXTENSIONS = {".py", ".ipynb", ".txt", ".md", ".json", ".yaml", ".yml"}
RASTER_EXTENSIONS = {".tif", ".tiff", ".img", ".vrt", ".npy", ".npz", ".h5", ".hdf5"}


# --------------------------------------------------------------------------------------------------
# 3. Authoritative paths
# --------------------------------------------------------------------------------------------------
TRACK_ROOT = Path("/content/drive/MyDrive/GDEMSR/DEM_SR_Track1")
PHASE5_ROOT = TRACK_ROOT / "phase5_multiroi_b4b_crossroi"
PHASE7_ROOT = TRACK_ROOT / "phase7_hydrological_terrain_evaluation"
PHASE8_ROOT = TRACK_ROOT / "phase8_standard_baseline_benchmark"
COLAB_GDEMSR_ROOT = Path("/content/drive/MyDrive/Colab Notebooks/GDEMSR")

SPLIT_PATH = (
    PHASE5_ROOT
    / "splits"
    / "phase5_protocolA_pooled_multiroi_spatial_split.csv"
)
NORM_STATS_PATH = (
    PHASE5_ROOT
    / "models"
    / "A_pooled_multiroi_spatial_B4b_lambda0p25"
    / "norm_stats.json"
)

PHASE8A_CONTRACT_PATH = PHASE8_ROOT / "configs" / "phase8A_protocol_contract.json"
PHASE8A_REGISTRY_JSON = PHASE8_ROOT / "registry" / "phase8A_baseline_registry.json"
PHASE8A_REGISTRY_CSV = PHASE8_ROOT / "registry" / "phase8A_baseline_registry.csv"
PHASE8A_MANIFEST_PATH = PHASE8_ROOT / "manifests" / "phase8A_completion_manifest.json"

MODEL_ROOT = PHASE8_ROOT / "models" / "srcnn_dem"
PREDICTION_ROOT = PHASE8_ROOT / "predictions" / "srcnn_dem"
METRIC_ROOT = PHASE8_ROOT / "metrics" / "srcnn_dem"
LOG_ROOT = PHASE8_ROOT / "logs" / "srcnn_dem"
REPORT_ROOT = PHASE8_ROOT / "reports"
MANIFEST_ROOT = PHASE8_ROOT / "manifests"
FROZEN_INPUT_ROOT = PHASE8_ROOT / "frozen_inputs"
CODE_SNAPSHOT_ROOT = PHASE8_ROOT / "code_snapshots"

for path in [
    MODEL_ROOT,
    PREDICTION_ROOT / "val",
    PREDICTION_ROOT / "test",
    METRIC_ROOT,
    LOG_ROOT,
    REPORT_ROOT,
    MANIFEST_ROOT,
    FROZEN_INPUT_ROOT,
    CODE_SNAPSHOT_ROOT,
]:
    path.mkdir(parents=True, exist_ok=True)

BEST_CHECKPOINT_PATH = MODEL_ROOT / "best_model.pt"
LAST_CHECKPOINT_PATH = MODEL_ROOT / "last_model.pt"
TRAINING_HISTORY_PATH = LOG_ROOT / "phase8B_srcnn_training_history.csv"
RUN_CONFIG_PATH = MODEL_ROOT / "phase8B_srcnn_run_config.json"
RUN_SUMMARY_PATH = METRIC_ROOT / "phase8B_srcnn_run_summary.json"
PER_PATCH_METRICS_PATH = METRIC_ROOT / "phase8B_srcnn_per_patch_elevation_metrics.csv"
PER_ROI_METRICS_PATH = METRIC_ROOT / "phase8B_srcnn_per_roi_elevation_metrics.csv"
POOLED_METRICS_PATH = METRIC_ROOT / "phase8B_srcnn_pooled_elevation_metrics.csv"
EFFICIENCY_PATH = METRIC_ROOT / "phase8B_srcnn_efficiency.json"

PROVENANCE_CANDIDATES_PATH = FROZEN_INPUT_ROOT / "phase8B_bicubic_native_lr_candidates.csv"
PROVENANCE_SNIPPETS_PATH = FROZEN_INPUT_ROOT / "phase8B_bicubic_provenance_snippets.csv"
PROVENANCE_JSON_PATH = REPORT_ROOT / "phase8B_bicubic_provenance.json"
PROVENANCE_REPORT_PATH = REPORT_ROOT / "phase8B_bicubic_provenance_report.md"
COMPLETION_MANIFEST_PATH = MANIFEST_ROOT / "phase8B_completion_manifest.json"


# --------------------------------------------------------------------------------------------------
# 4. General utilities
# --------------------------------------------------------------------------------------------------
def utc_now():
    return datetime.now(timezone.utc).isoformat()


def to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, sort_keys=False)


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_sha256(payload):
    encoded = json.dumps(
        to_jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_patch_path(raw_path):
    path = Path(str(raw_path))
    if path.exists():
        return path

    # Support paths stored relative to Track-1 or Phase-5.
    candidates = [
        TRACK_ROOT / path,
        PHASE5_ROOT / path,
        TRACK_ROOT / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def scalar_to_str(value):
    array = np.asarray(value)
    if array.shape == ():
        value = array.item()
    elif array.size == 1:
        value = array.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def masked_sum(values, mask):
    return values[mask].sum(dtype=np.float64) if np.any(mask) else 0.0


# --------------------------------------------------------------------------------------------------
# 5. Verify Phase-8A and frozen contracts
# --------------------------------------------------------------------------------------------------
required_assets = [
    SPLIT_PATH,
    NORM_STATS_PATH,
    PHASE8A_CONTRACT_PATH,
    PHASE8A_REGISTRY_JSON,
    PHASE8A_MANIFEST_PATH,
]
missing_assets = [str(path) for path in required_assets if not path.exists()]
if missing_assets:
    raise FileNotFoundError(
        "Phase-8B cannot start; required assets are missing:\n - "
        + "\n - ".join(missing_assets)
    )

phase8a_manifest = read_json(PHASE8A_MANIFEST_PATH)
if str(phase8a_manifest.get("status", "")).lower() not in {"completed", "complete"}:
    raise RuntimeError(
        f"Phase-8A manifest is not completed: {phase8a_manifest.get('status')}"
    )

phase8a_contract = read_json(PHASE8A_CONTRACT_PATH)
registry = read_json(PHASE8A_REGISTRY_JSON)
split_df = pd.read_csv(SPLIT_PATH)
norm_stats = read_json(NORM_STATS_PATH)

split_counts = split_df["split"].value_counts().to_dict()
if split_counts != EXPECTED_SPLIT_COUNTS:
    raise RuntimeError(f"Frozen split counts changed: {split_counts}")

x_mean = np.asarray(norm_stats["x_mean"], dtype=np.float32)
x_std = np.asarray(norm_stats["x_std"], dtype=np.float32)
y_mean = float(norm_stats["y_mean"])
y_std = float(norm_stats["y_std"])
if x_mean.shape != (10,) or x_std.shape != (10,):
    raise RuntimeError("Expected 10-channel x_mean/x_std in frozen normalization.")
if not np.isfinite(x_std).all() or np.any(x_std <= 0) or not np.isfinite(y_std) or y_std <= 0:
    raise RuntimeError("Frozen normalization contains invalid standard deviations.")

split_sha256 = sha256_file(SPLIT_PATH)
norm_sha256 = sha256_file(NORM_STATS_PATH)
contract_dataset = phase8a_contract.get("dataset", {})
if contract_dataset.get("split_sha256") not in {None, split_sha256}:
    raise RuntimeError("Split SHA-256 differs from the Phase-8A frozen contract.")
if contract_dataset.get("normalization_sha256") not in {None, norm_sha256}:
    raise RuntimeError("Normalization SHA-256 differs from the Phase-8A frozen contract.")


# --------------------------------------------------------------------------------------------------
# 6. Bicubic/native-LR provenance audit
# --------------------------------------------------------------------------------------------------
def looks_like_native_lr_candidate(path):
    name = path.name.lower()
    tokens = ["srtm", "dem", "elev", "elevation"]
    resolution_tokens = ["30m", "30_m", "native", "lowres", "low_res", "lr_"]
    return any(token in name for token in tokens) and any(
        token in name for token in resolution_tokens
    )


def scan_native_lr_candidates(search_roots):
    rows = []
    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            try:
                if not path.is_file() or path.suffix.lower() not in RASTER_EXTENSIONS:
                    continue
                if not looks_like_native_lr_candidate(path):
                    continue
                resolved = str(path.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                rows.append(
                    {
                        "path": str(path),
                        "name": path.name,
                        "suffix": path.suffix.lower(),
                        "size_bytes": int(path.stat().st_size),
                        "modified_utc": datetime.fromtimestamp(
                            path.stat().st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "automatic_alignment_verified": False,
                        "role": "candidate_only_not_accepted_as_baseline_source",
                    }
                )
            except (OSError, PermissionError):
                continue
    return rows


def extract_searchable_text(path):
    if path.stat().st_size > MAX_TEXT_FILE_BYTES:
        return None
    suffix = path.suffix.lower()
    try:
        if suffix == ".ipynb":
            notebook = read_json(path)
            pieces = []
            for cell in notebook.get("cells", []):
                source = cell.get("source", [])
                if isinstance(source, list):
                    pieces.append("".join(source))
                else:
                    pieces.append(str(source))
            return "\n".join(pieces)
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def classify_interpolation_snippet(snippet_lower):
    cubic_patterns = [
        r"\bbicubic\b",
        r"inter_cubic",
        r"resampling\.cubic",
        r"resampling\.cubicspline",
        r"order\s*=\s*3",
        r"method\s*=\s*['\"]cubic['\"]",
        r"kind\s*=\s*['\"]cubic['\"]",
    ]
    bilinear_patterns = [
        r"\bbilinear\b",
        r"inter_linear",
        r"resampling\.bilinear",
        r"order\s*=\s*1",
        r"method\s*=\s*['\"]linear['\"]",
    ]
    nearest_patterns = [
        r"\bnearest\b",
        r"inter_nearest",
        r"resampling\.nearest",
        r"order\s*=\s*0",
    ]

    if any(re.search(pattern, snippet_lower) for pattern in cubic_patterns):
        return "cubic_keyword"
    if any(re.search(pattern, snippet_lower) for pattern in bilinear_patterns):
        return "bilinear_keyword"
    if any(re.search(pattern, snippet_lower) for pattern in nearest_patterns):
        return "nearest_keyword"
    return "unspecified_interpolation"


def scan_provenance_snippets(search_roots):
    rows = []
    keywords = re.compile(
        r"srtm_bc|bicubic|bilinear|inter_cubic|inter_linear|resampl|reproject|"
        r"zoom\s*\(|resize\s*\(|warp|30\s*m|30m",
        flags=re.IGNORECASE,
    )

    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            try:
                if not path.is_file() or path.suffix.lower() not in SEARCH_EXTENSIONS:
                    continue
                # Exclude Phase-8 output reports to avoid self-evidence on reruns.
                if PHASE8_ROOT in path.parents:
                    continue
                text = extract_searchable_text(path)
                if not text:
                    continue
                lines = text.splitlines()
                for line_index, line in enumerate(lines):
                    if not keywords.search(line):
                        continue
                    start = max(0, line_index - 3)
                    end = min(len(lines), line_index + 4)
                    snippet = "\n".join(lines[start:end]).strip()
                    snippet_lower = snippet.lower()
                    interpolation_class = classify_interpolation_snippet(snippet_lower)
                    has_srtm_context = bool(re.search(r"srtm|dem|elev", snippet_lower))
                    has_srtm_bc = "srtm_bc" in snippet_lower
                    rows.append(
                        {
                            "path": str(path),
                            "line_number_approx": int(line_index + 1),
                            "interpolation_class": interpolation_class,
                            "has_srtm_or_dem_context": has_srtm_context,
                            "has_srtm_bc_context": has_srtm_bc,
                            "snippet": snippet[:4000],
                        }
                    )
                    if len(rows) >= MAX_PROVENANCE_SNIPPETS:
                        return rows
            except (OSError, PermissionError):
                continue
    return rows


provenance_search_roots = [TRACK_ROOT, COLAB_GDEMSR_ROOT]
native_candidate_rows = scan_native_lr_candidates(provenance_search_roots)
provenance_snippet_rows = scan_provenance_snippets(provenance_search_roots)

native_candidates_df = pd.DataFrame(native_candidate_rows)
if native_candidates_df.empty:
    native_candidates_df = pd.DataFrame(
        columns=[
            "path",
            "name",
            "suffix",
            "size_bytes",
            "modified_utc",
            "automatic_alignment_verified",
            "role",
        ]
    )
native_candidates_df.to_csv(PROVENANCE_CANDIDATES_PATH, index=False)

provenance_snippets_df = pd.DataFrame(provenance_snippet_rows)
if provenance_snippets_df.empty:
    provenance_snippets_df = pd.DataFrame(
        columns=[
            "path",
            "line_number_approx",
            "interpolation_class",
            "has_srtm_or_dem_context",
            "has_srtm_bc_context",
            "snippet",
        ]
    )
provenance_snippets_df.to_csv(PROVENANCE_SNIPPETS_PATH, index=False)

strong_cubic_evidence = provenance_snippets_df[
    (provenance_snippets_df.get("interpolation_class") == "cubic_keyword")
    & (
        provenance_snippets_df.get("has_srtm_bc_context", False)
        | provenance_snippets_df.get("has_srtm_or_dem_context", False)
    )
]
strong_bilinear_evidence = provenance_snippets_df[
    (provenance_snippets_df.get("interpolation_class") == "bilinear_keyword")
    & (
        provenance_snippets_df.get("has_srtm_bc_context", False)
        | provenance_snippets_df.get("has_srtm_or_dem_context", False)
    )
]

# Conservative rule: automatic text evidence is useful for review but never alone certifies exact
# geospatial alignment. Only a direct srtm_bc+cubic code context may establish that the frozen SRTM
# surface itself is the bicubic product. Otherwise the status remains pending/manual review.
direct_srtm_bc_cubic = strong_cubic_evidence[
    strong_cubic_evidence.get("has_srtm_bc_context", False) == True  # noqa: E712
]

if len(direct_srtm_bc_cubic) > 0 and len(strong_bilinear_evidence[
    strong_bilinear_evidence.get("has_srtm_bc_context", False) == True  # noqa: E712
]) == 0:
    bicubic_status = "provisionally_verified_srtm_bc_cubic_requires_snippet_review"
    bicubic_resolution = (
        "Code evidence directly links srtm_bc with cubic interpolation. Review the saved snippets; "
        "after human confirmation, Bicubic may be represented by the frozen srtm_bc prediction."
    )
elif len(native_candidate_rows) > 0:
    bicubic_status = "native_lr_candidates_found_alignment_not_verified"
    bicubic_resolution = (
        "Candidate native/30 m raster assets were found, but grid, bias correction, patch extraction "
        "and pixel alignment have not been verified. No bicubic metric was generated automatically."
    )
elif len(strong_bilinear_evidence) > 0:
    bicubic_status = "evidence_suggests_non_cubic_interpolation"
    bicubic_resolution = (
        "Project code contains SRTM/DEM bilinear interpolation evidence. The frozen srtm_bc surface "
        "must not be relabelled as bicubic without stronger provenance."
    )
else:
    bicubic_status = "blocked_pending_native_30m_source_or_verified_cubic_provenance"
    bicubic_resolution = (
        "No aligned native 30 m source or sufficiently direct cubic provenance was verified. "
        "No bicubic prediction or metric was fabricated."
    )

bicubic_provenance = {
    "phase": PHASE,
    "stage": STAGE,
    "audited_at_utc": utc_now(),
    "status": bicubic_status,
    "resolution": bicubic_resolution,
    "native_lr_candidate_count": len(native_candidate_rows),
    "provenance_snippet_count": len(provenance_snippet_rows),
    "direct_srtm_bc_cubic_snippet_count": int(len(direct_srtm_bc_cubic)),
    "srtm_or_dem_cubic_snippet_count": int(len(strong_cubic_evidence)),
    "srtm_or_dem_bilinear_snippet_count": int(len(strong_bilinear_evidence)),
    "candidate_table": str(PROVENANCE_CANDIDATES_PATH),
    "snippet_table": str(PROVENANCE_SNIPPETS_PATH),
    "scientific_rule": (
        "Do not create a pseudo-bicubic baseline by downsampling and re-upsampling the existing "
        "1 m srtm_bc surface. An accepted bicubic baseline requires aligned native/bias-corrected "
        "30 m samples or verified provenance that srtm_bc itself was generated cubically."
    ),
}
write_json(PROVENANCE_JSON_PATH, bicubic_provenance)

with open(PROVENANCE_REPORT_PATH, "w", encoding="utf-8") as handle:
    handle.write("# Phase-8B Bicubic Provenance Audit\n\n")
    handle.write(f"- **Status:** `{bicubic_status}`\n")
    handle.write(f"- **Resolution:** {bicubic_resolution}\n")
    handle.write(f"- Native-LR candidate files: {len(native_candidate_rows)}\n")
    handle.write(f"- Saved provenance snippets: {len(provenance_snippet_rows)}\n")
    handle.write(f"- Direct `srtm_bc` + cubic snippets: {len(direct_srtm_bc_cubic)}\n")
    handle.write(f"- DEM/SRTM + bilinear snippets: {len(strong_bilinear_evidence)}\n\n")
    handle.write("No bicubic metric is generated unless the input provenance is defensible.\n")


# --------------------------------------------------------------------------------------------------
# 7. Dataset
# --------------------------------------------------------------------------------------------------
class ProtocolAPatchDataset(Dataset):
    def __init__(self, dataframe, x_mean0, x_std0, y_mean, y_std):
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.x_mean0 = float(x_mean0)
        self.x_std0 = float(x_std0)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        patch_path = resolve_patch_path(row["patch_file"])
        with np.load(patch_path, allow_pickle=True) as data:
            x_raw = data["x"].astype(np.float32)
            residual = data["residual"].astype(np.float32)
            dep3 = data["dep3"].astype(np.float32)
            srtm_bc = data["srtm_bc"].astype(np.float32)
            stored_valid = data["valid"].astype(bool)
            stored_roi = scalar_to_str(data["roi_id"])

        if x_raw.shape != (10, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f"Unexpected x shape in {patch_path}: {x_raw.shape}")

        # Frozen Phase-6/7/8 evaluation mask. All external baselines use this same support.
        valid = stored_valid & np.isfinite(x_raw).all(axis=0)

        # Convolution cannot receive NaNs, including outside evaluation support.
        input_dem = x_raw[0].copy()
        input_dem[~np.isfinite(input_dem)] = self.x_mean0
        input_norm = (input_dem - self.x_mean0) / self.x_std0

        residual_clean = residual.copy()
        residual_clean[~np.isfinite(residual_clean)] = self.y_mean
        target_norm = (residual_clean - self.y_mean) / self.y_std

        srtm_clean = srtm_bc.copy()
        srtm_clean[~np.isfinite(srtm_clean)] = 0.0
        dep3_clean = dep3.copy()
        dep3_clean[~np.isfinite(dep3_clean)] = 0.0

        return {
            "input": torch.from_numpy(input_norm[None, ...].astype(np.float32)),
            "target_norm": torch.from_numpy(target_norm[None, ...].astype(np.float32)),
            "target_residual_m": torch.from_numpy(residual_clean[None, ...].astype(np.float32)),
            "srtm_bc": torch.from_numpy(srtm_clean[None, ...].astype(np.float32)),
            "reference_dem": torch.from_numpy(dep3_clean[None, ...].astype(np.float32)),
            "valid": torch.from_numpy(valid[None, ...]),
            "patch_name": str(row["patch_name"]),
            "patch_id": str(row["patch_id"]),
            "roi_id": str(row["roi_id"]),
            "stored_roi_id": stored_roi,
            "patch_file": str(patch_path),
        }


train_df = split_df[split_df["split"] == "train"].copy()
val_df = split_df[split_df["split"] == "val"].copy()
test_df = split_df[split_df["split"] == "test"].copy()

if (len(train_df), len(val_df), len(test_df)) != (107, 27, 25):
    raise RuntimeError("Protocol-A train/val/test counts changed before training.")

train_dataset = ProtocolAPatchDataset(train_df, x_mean[0], x_std[0], y_mean, y_std)
val_dataset = ProtocolAPatchDataset(val_df, x_mean[0], x_std[0], y_mean, y_std)
test_dataset = ProtocolAPatchDataset(test_df, x_mean[0], x_std[0], y_mean, y_std)

loader_generator = torch.Generator()
loader_generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
    generator=loader_generator,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)


# --------------------------------------------------------------------------------------------------
# 8. SRCNN-DEM architecture and loss
# --------------------------------------------------------------------------------------------------
class SRCNNDem(nn.Module):
    """Classical SRCNN adapted to one-channel DEM residual prediction."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=9, padding=4, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
        )
        self.reconstruction = nn.Conv2d(
            32, 1, kernel_size=5, padding=2, bias=True
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.reconstruction(self.features(x))


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def masked_l1(prediction, target, valid):
    valid = valid.bool()
    count = valid.sum()
    if int(count.item()) == 0:
        return prediction.sum() * 0.0
    return torch.abs(prediction - target)[valid].mean()


def masked_gradient_l1(pred_residual_m, target_residual_m, valid):
    """
    First-order terrain-gradient loss in metres per 1 m pixel.

    Because the same srtm_bc base is added to prediction and target, the gradient difference of the
    reconstructed DEMs equals the gradient difference of their residual corrections. Pairwise masks
    require both adjacent pixels to belong to the frozen valid support.
    """
    valid = valid.bool()

    pred_dx = pred_residual_m[:, :, :, 1:] - pred_residual_m[:, :, :, :-1]
    true_dx = target_residual_m[:, :, :, 1:] - target_residual_m[:, :, :, :-1]
    mask_dx = valid[:, :, :, 1:] & valid[:, :, :, :-1]

    pred_dy = pred_residual_m[:, :, 1:, :] - pred_residual_m[:, :, :-1, :]
    true_dy = target_residual_m[:, :, 1:, :] - target_residual_m[:, :, :-1, :]
    mask_dy = valid[:, :, 1:, :] & valid[:, :, :-1, :]

    terms = []
    if int(mask_dx.sum().item()) > 0:
        terms.append(torch.abs(pred_dx - true_dx)[mask_dx].mean())
    if int(mask_dy.sum().item()) > 0:
        terms.append(torch.abs(pred_dy - true_dy)[mask_dy].mean())

    if not terms:
        return pred_residual_m.sum() * 0.0
    return torch.stack(terms).mean()


# --------------------------------------------------------------------------------------------------
# 9. Training and pooled validation functions
# --------------------------------------------------------------------------------------------------
def autocast_context(device, enabled):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=enabled)
    return nullcontext()


def run_train_epoch(model, loader, optimizer, scaler, device, use_amp):
    model.train()
    sums = {"loss": 0.0, "residual_l1": 0.0, "slope_l1": 0.0, "batches": 0}

    for batch in loader:
        input_tensor = batch["input"].to(device, non_blocking=True)
        target_norm = batch["target_norm"].to(device, non_blocking=True)
        target_residual_m = batch["target_residual_m"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            pred_norm = model(input_tensor)
            pred_residual_m = pred_norm * y_std + y_mean
            residual_l1 = masked_l1(pred_norm, target_norm, valid)
            slope_l1 = masked_gradient_l1(
                pred_residual_m, target_residual_m, valid
            )
            loss = (
                RESIDUAL_L1_WEIGHT * residual_l1
                + SLOPE_L1_WEIGHT * slope_l1
            )

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SRCNN training loss encountered.")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        sums["loss"] += float(loss.detach().cpu())
        sums["residual_l1"] += float(residual_l1.detach().cpu())
        sums["slope_l1"] += float(slope_l1.detach().cpu())
        sums["batches"] += 1

    denominator = max(1, sums["batches"])
    return {
        "train_loss": sums["loss"] / denominator,
        "train_residual_l1": sums["residual_l1"] / denominator,
        "train_slope_l1": sums["slope_l1"] / denominator,
    }


@torch.inference_mode()
def evaluate_pooled(model, loader, device, use_amp=False):
    model.eval()
    abs_sum = 0.0
    squared_sum = 0.0
    signed_sum = 0.0
    pixel_count = 0

    for batch in loader:
        input_tensor = batch["input"].to(device, non_blocking=True)
        srtm_bc = batch["srtm_bc"].to(device, non_blocking=True)
        reference_dem = batch["reference_dem"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True).bool()

        with autocast_context(device, use_amp):
            pred_norm = model(input_tensor)
        pred_residual_m = pred_norm.float() * y_std + y_mean
        pred_dem = srtm_bc.float() + pred_residual_m
        error = pred_dem - reference_dem.float()

        values = error[valid]
        if values.numel() == 0:
            continue
        abs_sum += float(torch.abs(values).sum().cpu())
        squared_sum += float(torch.square(values).sum().cpu())
        signed_sum += float(values.sum().cpu())
        pixel_count += int(values.numel())

    if pixel_count == 0:
        raise RuntimeError("Evaluation loader contains zero valid pixels.")

    return {
        "valid_pixels": pixel_count,
        "mae": abs_sum / pixel_count,
        "rmse": math.sqrt(squared_sum / pixel_count),
        "bias": signed_sum / pixel_count,
    }


# --------------------------------------------------------------------------------------------------
# 10. Freeze run configuration and train/reuse SRCNN
# --------------------------------------------------------------------------------------------------
seed_everything(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = bool(USE_MIXED_PRECISION and device.type == "cuda")

model = SRCNNDem().to(device)
parameter_count = count_trainable_parameters(model)
if parameter_count != 57_281:
    raise RuntimeError(
        f"SRCNN parameter count changed: expected 57,281, found {parameter_count}."
    )
if parameter_count > 100_000:
    raise RuntimeError("SRCNN exceeds the frozen 100,000-parameter budget.")

run_config = {
    "phase": PHASE,
    "stage": STAGE,
    "created_at_utc": utc_now(),
    "architecture": {
        "name": "SRCNN-DEM",
        "layers": [
            "Conv2d(1,64,kernel_size=9,padding=4)+ReLU",
            "Conv2d(64,32,kernel_size=5,padding=2)+ReLU",
            "Conv2d(32,1,kernel_size=5,padding=2)",
        ],
        "trainable_parameters": parameter_count,
    },
    "input": "global-normalized srtm_bc only",
    "target": "global-normalized residual correction",
    "normalization": {
        "x_channel": 0,
        "x_mean": float(x_mean[0]),
        "x_std": float(x_std[0]),
        "y_mean": y_mean,
        "y_std": y_std,
        "source_sha256": norm_sha256,
    },
    "split_sha256": split_sha256,
    "training": {
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "eta_min": ETA_MIN,
        "mixed_precision": use_amp,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "early_stopping_min_epoch": MIN_EPOCHS_BEFORE_STOP,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "checkpoint_metric": "pooled_validation_elevation_mae",
        "test_set_selection": False,
    },
    "loss": {
        "residual_l1_weight": RESIDUAL_L1_WEIGHT,
        "slope_gradient_l1_weight": SLOPE_L1_WEIGHT,
        "slope_definition": (
            "masked first-order adjacent-pixel gradient L1 on denormalized residual metres; "
            "equivalent to reconstructed-DEM gradient error because srtm_bc is shared"
        ),
    },
    "validity_rule": "stored valid mask AND finite values in every stored x channel",
}
run_config_hash_payload = dict(run_config)
run_config_hash_payload.pop("created_at_utc", None)
run_config_hash = stable_json_sha256(run_config_hash_payload)
run_config["run_config_sha256"] = run_config_hash
write_json(RUN_CONFIG_PATH, run_config)

reuse_run = False
existing_completion = None
if COMPLETION_MANIFEST_PATH.exists():
    try:
        existing_completion = read_json(COMPLETION_MANIFEST_PATH)
    except Exception:
        existing_completion = None

if (
    REUSE_COMPLETED_RUN
    and not FORCE_RETRAIN
    and BEST_CHECKPOINT_PATH.exists()
    and existing_completion
    and str(existing_completion.get("srcnn_status", "")).lower() == "completed"
):
    checkpoint = torch.load(BEST_CHECKPOINT_PATH, map_location=device, weights_only=False)
    checkpoint_config_hash = checkpoint.get("run_config_sha256")
    if checkpoint_config_hash == run_config_hash:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        reuse_run = True
        print("Reusing configuration-compatible completed SRCNN checkpoint.")

history_rows = []
best_epoch = None
best_val_metrics = None
stopped_epoch = None

if not reuse_run:
    # Preserve any previous partial outputs rather than silently replacing them.
    if BEST_CHECKPOINT_PATH.exists() or LAST_CHECKPOINT_PATH.exists() or TRAINING_HISTORY_PATH.exists():
        backup_dir = MODEL_ROOT / "superseded_partial_runs" / datetime.now().strftime("%Y%m%dT%H%M%S")
        backup_dir.mkdir(parents=True, exist_ok=True)
        for old_path in [BEST_CHECKPOINT_PATH, LAST_CHECKPOINT_PATH, TRAINING_HISTORY_PATH]:
            if old_path.exists():
                shutil.move(str(old_path), str(backup_dir / old_path.name))

    model = SRCNNDem().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=ETA_MIN
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_mae = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_metrics = run_train_epoch(
            model, train_loader, optimizer, scaler, device, use_amp
        )
        val_metrics = evaluate_pooled(model, val_loader, device, use_amp=False)

        if not all(np.isfinite(value) for value in val_metrics.values()):
            raise FloatingPointError("Non-finite SRCNN validation metric encountered.")

        current_lr = float(optimizer.param_groups[0]["lr"])
        improved = val_metrics["mae"] < best_val_mae - 1e-12
        if improved:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            epochs_without_improvement = 0
            torch.save(
                {
                    "phase": PHASE,
                    "stage": STAGE,
                    "saved_at_utc": utc_now(),
                    "epoch": epoch,
                    "model_name": "SRCNN-DEM",
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "validation_metrics": val_metrics,
                    "parameter_count": parameter_count,
                    "run_config": run_config,
                    "run_config_sha256": run_config_hash,
                    "split_sha256": split_sha256,
                    "normalization_sha256": norm_sha256,
                },
                BEST_CHECKPOINT_PATH,
            )
        else:
            epochs_without_improvement += 1

        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        history_row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            **train_metrics,
            "val_valid_pixels": val_metrics["valid_pixels"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_bias": val_metrics["bias"],
            "improved": improved,
            "epochs_without_improvement": epochs_without_improvement,
            "epoch_seconds": epoch_seconds,
        }
        history_rows.append(history_row)
        pd.DataFrame(history_rows).to_csv(TRAINING_HISTORY_PATH, index=False)

        torch.save(
            {
                "phase": PHASE,
                "stage": STAGE,
                "saved_at_utc": utc_now(),
                "epoch": epoch,
                "model_name": "SRCNN-DEM",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "validation_metrics": val_metrics,
                "parameter_count": parameter_count,
                "run_config": run_config,
                "run_config_sha256": run_config_hash,
                "split_sha256": split_sha256,
                "normalization_sha256": norm_sha256,
            },
            LAST_CHECKPOINT_PATH,
        )

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"loss={train_metrics['train_loss']:.6f} "
            f"(res={train_metrics['train_residual_l1']:.6f}, "
            f"slope={train_metrics['train_slope_l1']:.6f}) | "
            f"val MAE={val_metrics['mae']:.6f}, "
            f"RMSE={val_metrics['rmse']:.6f}, bias={val_metrics['bias']:.6f} | "
            f"best={best_val_mae:.6f}@{best_epoch}"
        )

        if (
            epoch >= MIN_EPOCHS_BEFORE_STOP
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        ):
            stopped_epoch = epoch
            print(
                f"Early stopping at epoch {epoch}; no validation-MAE improvement for "
                f"{EARLY_STOPPING_PATIENCE} epochs."
            )
            break

    if not BEST_CHECKPOINT_PATH.exists():
        raise RuntimeError("SRCNN training ended without a best checkpoint.")

    checkpoint = torch.load(BEST_CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    best_epoch = int(checkpoint["epoch"])
    best_val_metrics = checkpoint["validation_metrics"]
else:
    checkpoint = torch.load(BEST_CHECKPOINT_PATH, map_location=device, weights_only=False)
    best_epoch = int(checkpoint["epoch"])
    best_val_metrics = checkpoint["validation_metrics"]
    if TRAINING_HISTORY_PATH.exists():
        history_rows = pd.read_csv(TRAINING_HISTORY_PATH).to_dict(orient="records")
        if history_rows:
            stopped_epoch = int(history_rows[-1]["epoch"])


# --------------------------------------------------------------------------------------------------
# 11. Save predictions and detailed elevation metrics
# --------------------------------------------------------------------------------------------------
def slope_rmse_screening(pred_dem, ref_dem, valid):
    """Screening-only slope RMSE in degrees using 1 m central differences."""
    if pred_dem.shape != ref_dem.shape or pred_dem.shape != valid.shape:
        raise ValueError("Slope arrays must have the same shape.")

    pred = pred_dem.astype(np.float64)
    ref = ref_dem.astype(np.float64)
    valid = valid.astype(bool)

    pred_dx = 0.5 * (pred[1:-1, 2:] - pred[1:-1, :-2])
    pred_dy = 0.5 * (pred[2:, 1:-1] - pred[:-2, 1:-1])
    ref_dx = 0.5 * (ref[1:-1, 2:] - ref[1:-1, :-2])
    ref_dy = 0.5 * (ref[2:, 1:-1] - ref[:-2, 1:-1])

    interior_valid = (
        valid[1:-1, 1:-1]
        & valid[1:-1, 2:]
        & valid[1:-1, :-2]
        & valid[2:, 1:-1]
        & valid[:-2, 1:-1]
    )
    if not np.any(interior_valid):
        return float("nan"), 0

    pred_slope = np.degrees(np.arctan(np.sqrt(pred_dx**2 + pred_dy**2)))
    ref_slope = np.degrees(np.arctan(np.sqrt(ref_dx**2 + ref_dy**2)))
    difference = pred_slope[interior_valid] - ref_slope[interior_valid]
    return float(np.sqrt(np.mean(difference**2))), int(difference.size)


@torch.inference_mode()
def save_split_predictions_and_metrics(model, dataset, split_name, device):
    model.eval()
    output_dir = PREDICTION_ROOT / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove only prior SRCNN prediction NPZs for the same split.
    for old_file in output_dir.glob("*.npz"):
        old_file.unlink()

    rows = []
    pooled_abs_sum = 0.0
    pooled_sq_sum = 0.0
    pooled_signed_sum = 0.0
    pooled_count = 0

    single_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    for batch in single_loader:
        input_tensor = batch["input"].to(device, non_blocking=True)
        pred_norm = model(input_tensor).float()
        pred_residual_m = pred_norm * y_std + y_mean
        pred_dem = batch["srtm_bc"].to(device).float() + pred_residual_m

        pred_dem_np = pred_dem[0, 0].cpu().numpy().astype(np.float32)
        pred_residual_np = pred_residual_m[0, 0].cpu().numpy().astype(np.float32)
        reference_np = batch["reference_dem"][0, 0].numpy().astype(np.float32)
        srtm_np = batch["srtm_bc"][0, 0].numpy().astype(np.float32)
        valid_np = batch["valid"][0, 0].numpy().astype(bool)

        error = pred_dem_np.astype(np.float64) - reference_np.astype(np.float64)
        valid_error = error[valid_np]
        valid_count = int(valid_error.size)
        if valid_count == 0:
            raise RuntimeError(f"Zero valid pixels in {batch['patch_name'][0]}")

        abs_sum = float(np.abs(valid_error).sum(dtype=np.float64))
        sq_sum = float(np.square(valid_error).sum(dtype=np.float64))
        signed_sum = float(valid_error.sum(dtype=np.float64))
        mae = abs_sum / valid_count
        rmse = math.sqrt(sq_sum / valid_count)
        bias = signed_sum / valid_count
        slope_rmse, slope_pixels = slope_rmse_screening(
            pred_dem_np, reference_np, valid_np
        )

        patch_name = batch["patch_name"][0]
        patch_id = batch["patch_id"][0]
        roi_id = batch["roi_id"][0]
        output_path = output_dir / f"{patch_name}.npz"
        np.savez_compressed(
            output_path,
            prediction_dem=pred_dem_np,
            prediction_residual=pred_residual_np,
            reference_dem=reference_np,
            srtm_bc=srtm_np,
            valid=valid_np.astype(np.uint8),
            roi_id=np.array(roi_id),
            patch_id=np.array(patch_id),
            patch_name=np.array(patch_name),
            model_id=np.array("srcnn_dem"),
            checkpoint_epoch=np.array(best_epoch, dtype=np.int32),
        )

        rows.append(
            {
                "model_id": "srcnn_dem",
                "split": split_name,
                "roi_id": roi_id,
                "patch_id": patch_id,
                "patch_name": patch_name,
                "valid_pixels": valid_count,
                "mae": mae,
                "rmse": rmse,
                "bias": bias,
                "screening_slope_rmse_deg": slope_rmse,
                "screening_slope_pixels": slope_pixels,
                "prediction_file": str(output_path),
            }
        )

        pooled_abs_sum += abs_sum
        pooled_sq_sum += sq_sum
        pooled_signed_sum += signed_sum
        pooled_count += valid_count

    pooled = {
        "model_id": "srcnn_dem",
        "split": split_name,
        "valid_pixels": pooled_count,
        "mae": pooled_abs_sum / pooled_count,
        "rmse": math.sqrt(pooled_sq_sum / pooled_count),
        "bias": pooled_signed_sum / pooled_count,
        "checkpoint_epoch": best_epoch,
    }
    return rows, pooled


val_rows, val_pooled = save_split_predictions_and_metrics(
    model, val_dataset, "val", device
)
test_rows, test_pooled = save_split_predictions_and_metrics(
    model, test_dataset, "test", device
)

if test_pooled["valid_pixels"] != EXPECTED_TEST_VALID_PIXELS:
    raise RuntimeError(
        f"SRCNN test support changed: {test_pooled['valid_pixels']} vs "
        f"{EXPECTED_TEST_VALID_PIXELS}."
    )
if len(test_rows) != EXPECTED_TEST_PATCHES:
    raise RuntimeError(
        f"SRCNN test prediction count changed: {len(test_rows)} vs {EXPECTED_TEST_PATCHES}."
    )

all_metric_rows = pd.DataFrame(val_rows + test_rows)
all_metric_rows.to_csv(PER_PATCH_METRICS_PATH, index=False)

per_roi_rows = []
for (split_name, roi_id), group in all_metric_rows.groupby(["split", "roi_id"], sort=True):
    weights = group["valid_pixels"].to_numpy(dtype=np.float64)
    per_roi_rows.append(
        {
            "model_id": "srcnn_dem",
            "split": split_name,
            "roi_id": roi_id,
            "patches": int(len(group)),
            "valid_pixels": int(weights.sum()),
            "pooled_mae_from_patch_sums_not_available": np.nan,
            "valid_weighted_patch_mae": float(np.average(group["mae"], weights=weights)),
            "valid_weighted_patch_rmse": float(np.average(group["rmse"], weights=weights)),
            "valid_weighted_patch_bias": float(np.average(group["bias"], weights=weights)),
            "macro_patch_mae": float(group["mae"].mean()),
            "macro_patch_rmse": float(group["rmse"].mean()),
            "macro_patch_bias": float(group["bias"].mean()),
        }
    )
pd.DataFrame(per_roi_rows).to_csv(PER_ROI_METRICS_PATH, index=False)
pd.DataFrame([val_pooled, test_pooled]).to_csv(POOLED_METRICS_PATH, index=False)


# --------------------------------------------------------------------------------------------------
# 12. Efficiency measurement
# --------------------------------------------------------------------------------------------------
@torch.inference_mode()
def measure_efficiency(model, device, repeats=100, warmup=20):
    model.eval()
    sample = torch.zeros((1, 1, PATCH_SIZE, PATCH_SIZE), dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(sample)
        torch.cuda.synchronize(device)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        times_ms = []
        for _ in range(repeats):
            start_event.record()
            _ = model(sample)
            end_event.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(start_event.elapsed_time(end_event)))
        peak_memory_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        for _ in range(warmup):
            _ = model(sample)
        times_ms = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(sample)
            times_ms.append((time.perf_counter() - start) * 1000.0)
        peak_memory_bytes = None

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "input_shape": [1, 1, PATCH_SIZE, PATCH_SIZE],
        "warmup_runs": warmup,
        "timed_runs": repeats,
        "latency_mean_ms": float(np.mean(times_ms)),
        "latency_std_ms": float(np.std(times_ms)),
        "latency_median_ms": float(np.median(times_ms)),
        "peak_gpu_memory_bytes": peak_memory_bytes,
        "peak_gpu_memory_mib": (
            peak_memory_bytes / (1024**2) if peak_memory_bytes is not None else None
        ),
        "trainable_parameters": parameter_count,
    }


efficiency = measure_efficiency(model, device)
write_json(EFFICIENCY_PATH, efficiency)


# --------------------------------------------------------------------------------------------------
# 13. Update registry and write completion outputs
# --------------------------------------------------------------------------------------------------
def update_baseline_entry(registry_payload, model_id, updates):
    found = False
    for entry in registry_payload.get("baselines", []):
        if entry.get("model_id") == model_id:
            entry.update(to_jsonable(updates))
            found = True
            break
    if not found:
        raise KeyError(f"Baseline {model_id} not found in Phase-8 registry.")


update_baseline_entry(
    registry,
    "srcnn_dem",
    {
        "status": "completed",
        "parameter_count": parameter_count,
        "checkpoint": str(BEST_CHECKPOINT_PATH),
        "best_epoch": best_epoch,
        "validation_mae": val_pooled["mae"],
        "validation_rmse": val_pooled["rmse"],
        "test_screening_mae": test_pooled["mae"],
        "test_screening_rmse": test_pooled["rmse"],
        "test_screening_bias": test_pooled["bias"],
        "prediction_root": str(PREDICTION_ROOT),
        "final_terrain_hydrology_status": "pending_phase8F_unified_evaluator",
    },
)
update_baseline_entry(
    registry,
    "bicubic",
    {
        "status": bicubic_status,
        "provenance_report": str(PROVENANCE_REPORT_PATH),
        "notes": bicubic_resolution,
        "metric_status": "not_generated_without_verified_provenance",
    },
)
registry["last_updated_at_utc"] = utc_now()
registry["last_completed_stage"] = STAGE
write_json(PHASE8A_REGISTRY_JSON, registry)
pd.DataFrame(registry.get("baselines", [])).to_csv(PHASE8A_REGISTRY_CSV, index=False)

run_summary = {
    "phase": PHASE,
    "stage": STAGE,
    "completed_at_utc": utc_now(),
    "srcnn_status": "completed",
    "reused_completed_run": reuse_run,
    "parameter_count": parameter_count,
    "best_epoch": best_epoch,
    "stopped_epoch": stopped_epoch,
    "best_validation_metrics": best_val_metrics,
    "validation_pooled_metrics": val_pooled,
    "test_screening_pooled_metrics": test_pooled,
    "efficiency": efficiency,
    "bicubic_status": bicubic_status,
    "bicubic_resolution": bicubic_resolution,
    "final_metric_qualification": (
        "Elevation results are screening outputs from the Phase-8B prediction pipeline. "
        "Final terrain and hydrology values must be generated by the frozen Phase-8F unified evaluator."
    ),
}
write_json(RUN_SUMMARY_PATH, run_summary)

completion_status = "COMPLETED_WITH_BICUBIC_PENDING"
completion_manifest = {
    "phase": PHASE,
    "stage": STAGE,
    "status": completion_status,
    "completed_at_utc": utc_now(),
    "srcnn_status": "completed",
    "training_performed": not reuse_run,
    "reused_completed_run": reuse_run,
    "bicubic_status": bicubic_status,
    "hard_gates": {
        "phase8A_completed": True,
        "split_counts_verified": split_counts == EXPECTED_SPLIT_COUNTS,
        "split_sha256_verified": True,
        "normalization_sha256_verified": True,
        "srcnn_parameter_budget_verified": parameter_count <= 100_000,
        "validation_checkpoint_selection_only": True,
        "test_prediction_count_verified": len(test_rows) == EXPECTED_TEST_PATCHES,
        "test_valid_pixels_verified": test_pooled["valid_pixels"] == EXPECTED_TEST_VALID_PIXELS,
        "no_test_tuning": True,
    },
    "srcnn": {
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "checkpoint": str(BEST_CHECKPOINT_PATH),
        "checkpoint_sha256": sha256_file(BEST_CHECKPOINT_PATH),
        "run_config": str(RUN_CONFIG_PATH),
        "run_config_sha256": run_config_hash,
        "validation_metrics": val_pooled,
        "test_screening_metrics": test_pooled,
        "efficiency": efficiency,
    },
    "bicubic": bicubic_provenance,
    "outputs": {
        "training_history": str(TRAINING_HISTORY_PATH),
        "per_patch_metrics": str(PER_PATCH_METRICS_PATH),
        "per_roi_metrics": str(PER_ROI_METRICS_PATH),
        "pooled_metrics": str(POOLED_METRICS_PATH),
        "efficiency": str(EFFICIENCY_PATH),
        "predictions": str(PREDICTION_ROOT),
        "bicubic_provenance_json": str(PROVENANCE_JSON_PATH),
        "bicubic_provenance_report": str(PROVENANCE_REPORT_PATH),
        "bicubic_candidates": str(PROVENANCE_CANDIDATES_PATH),
        "bicubic_snippets": str(PROVENANCE_SNIPPETS_PATH),
        "registry_json": str(PHASE8A_REGISTRY_JSON),
        "registry_csv": str(PHASE8A_REGISTRY_CSV),
        "run_summary": str(RUN_SUMMARY_PATH),
    },
    "next_stage": (
        "Phase-8C — EDSR-lite-DEM training. Bicubic provenance remains a mandatory open item "
        "for the final Phase-8F benchmark if not verified here."
    ),
}
write_json(COMPLETION_MANIFEST_PATH, completion_manifest)


# --------------------------------------------------------------------------------------------------
# 14. Console summary
# --------------------------------------------------------------------------------------------------
print("\n" + "=" * 120)
print("PHASE-8B — BICUBIC PROVENANCE + SRCNN-DEM")
print("=" * 120)
print("Python                  :", platform.python_version())
print("PyTorch                 :", torch.__version__)
print("Device                  :", device)
if device.type == "cuda":
    print("GPU                     :", torch.cuda.get_device_name(0))
print("Status                  :", completion_status)
print("SRCNN status            : COMPLETED")
print("Training performed      :", "NO (reused)" if reuse_run else "YES")
print("Parameters              :", f"{parameter_count:,}")
print("Best epoch              :", best_epoch)
print("Validation pixels       :", f"{val_pooled['valid_pixels']:,}")
print("Validation MAE          :", f"{val_pooled['mae']:.6f} m")
print("Validation RMSE         :", f"{val_pooled['rmse']:.6f} m")
print("Validation bias         :", f"{val_pooled['bias']:.6f} m")
print("Test patches            :", f"{len(test_rows)} / {EXPECTED_TEST_PATCHES}")
print("Test-valid pixels       :", f"{test_pooled['valid_pixels']:,} / {EXPECTED_TEST_VALID_PIXELS:,}")
print("Test screening MAE      :", f"{test_pooled['mae']:.6f} m")
print("Test screening RMSE     :", f"{test_pooled['rmse']:.6f} m")
print("Test screening bias     :", f"{test_pooled['bias']:.6f} m")
print("Inference latency       :", f"{efficiency['latency_mean_ms']:.3f} ms/patch")
print("Peak GPU memory         :", (
    f"{efficiency['peak_gpu_memory_mib']:.2f} MiB"
    if efficiency["peak_gpu_memory_mib"] is not None
    else "not applicable"
))
print("Bicubic status          :", bicubic_status)
print("Native-LR candidates    :", len(native_candidate_rows))
print("Direct cubic snippets   :", len(direct_srtm_bc_cubic))
print("Bilinear snippets       :", len(strong_bilinear_evidence))
print("\nSaved outputs:")
print("Best checkpoint         :", BEST_CHECKPOINT_PATH)
print("Training history        :", TRAINING_HISTORY_PATH)
print("Predictions             :", PREDICTION_ROOT)
print("Pooled metrics          :", POOLED_METRICS_PATH)
print("Per-patch metrics       :", PER_PATCH_METRICS_PATH)
print("Bicubic report          :", PROVENANCE_REPORT_PATH)
print("Completion manifest     :", COMPLETION_MANIFEST_PATH)
print("\nPhase-8B SRCNN hard gates passed.")
if completion_status == "COMPLETED_WITH_BICUBIC_PENDING":
    print("Bicubic remains an explicitly registered open provenance item; no metric was fabricated.")
print("NEXT: Phase-8C — train EDSR-lite-DEM under the same frozen deterministic protocol.")
