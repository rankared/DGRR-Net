# @title Track-1 Phase-9B.2 Corrected V2 — FDSR-DEM Frozen Protocol-A Training and Elevation Evaluation
# =============================================================================
# PHASE-9B.2 CORRECTED V2
#
# MODEL:
#   FDSR-DEM
#
# CLASSIFICATION:
#   OFFICIAL_CODE_DERIVED_TARGET_GRID_PROTOCOL_A1_ADAPTATION
#
# TASK:
#   Target-grid residual DEM refinement.
#
# INPUT:
#   x[0]   = SRTM_BC DEM
#   x[4:7] = NAIP RGB
#
# OUTPUT:
#   Signed DEM residual.
#
# PHYSICAL PREDICTION:
#   prediction_dem_m =
#       srtm_bc_m + outputs["residual"] * x_std[0]
#
# IMPORTANT:
#   FDSR internally adds its residual to the NORMALIZED DEM input.
#   Therefore its residual is in normalized DEM coordinates.
#
#   residual_m = residual_network * x_std[0]
#
#   The legacy residual-target y_mean/y_std are provenance only.
#
# CORRECTED-V2 AUDIT FIXES
# -----------------------------------------------------------------------------
# 1. Correct residual scale:
#      x_std[0], not y_std.
#
# 2. Correct prediction filename handling:
#      never produce ".npz.npz".
#
# 3. Correct early-gradient gate:
#      no arbitrary scalar-percentage threshold.
#      After the first zero-head optimizer update:
#        - every connected trainable tensor must have a finite gradient;
#        - representative upstream parameter groups must have nonzero gradient.
#
# 4. Complete rerun archival:
#      archive checkpoints, predictions, metrics, logs, reports and prior
#      Phase-9B.2 completion manifest together.
#
# ADDITIONAL SAFETY
# -----------------------------------------------------------------------------
# - separate non-shuffled preflight loader;
# - training shuffle RNG is untouched until epoch 1;
# - semantic residual = dep3 - srtm_bc preflight;
# - normalized DEM reconstruction = srtm_bc preflight;
# - FDSR internal prediction coordinate consistency gate;
# - validation-only checkpoint selection;
# - test Dataset not created until best checkpoint SHA is frozen;
# - explicit post-checkpoint evaluation failure manifest;
# - prediction SHA-256 inventory;
# - final efficiency uses a validation patch, not a second test-label pass;
# - hydrology evaluation remains deferred to the frozen Phase-7 evaluator.
#
# GOVERNANCE
# -----------------------------------------------------------------------------
# This program refuses to train unless Phase-9B.2A-V2 has approved:
#   - this source revision;
#   - this exact source SHA-256;
#   - this frozen training contract.
# =============================================================================

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 0. EXPERIMENT IDENTITY
# =============================================================================

PHASE = "Phase-9B.2"

CORRECTED_VERSION = "V3"

SOURCE_REVISION_ID = (
    "phase9B2_fdsr_dem_corrected_v3_20260821"
)

STAGE = (
    "fdsr_dem_frozen_protocolA_training_elevation"
)

MODEL_ID = "fdsr_dem"

DISPLAY_NAME = "FDSR-DEM"

SEED = 42

PATCH_SIZE = 256


# =============================================================================
# 1. FROZEN PROTOCOL CONSTANTS
# =============================================================================

EXPECTED_SPLIT_SHA256 = (
    "7bcb1b3433c8edb5b3d18ebe555ccdead684810cc18f22c7ba84adc7f55a8d91"
)

EXPECTED_PHASE9B1_MANIFEST_SHA256 = (
    "79d218e03bfdcd29998716ecc79510630956377b0940f1002057036e97268993"
)

EXPECTED_PHASE9B1_MODEL_CONTRACT_SHA256 = (
    "96fd67d63ea35b4c7c16f7dd4dc0d363854782f6e488f25dcfbf1271a3e2c39e"
)

EXPECTED_ADAPTED_SOURCE_SHA256 = (
    "da38e86dc5ddfd9e1782d9dc11f8ade771947d30f94494448d671e21851ac03c"
)

EXPECTED_INITIAL_CHECKPOINT_SHA256 = (
    "c7dca4ae959e9f32ba65daf856814dde9b9b8f947260b0d12eee76d073a92a94"
)

EXPECTED_FDSR_COMMIT = (
    "4397c1833e3c6e306db888b260f5ce21da67351f"
)


EXPECTED_SPLIT_COUNTS = {
    "train": 107,
    "val": 27,
    "test": 25,
    "unused_buffer": 54,
}

EXPECTED_TOTAL_PATCHES = 213

EXPECTED_VAL_PATCHES = 27

EXPECTED_TEST_PATCHES = 25

EXPECTED_VAL_VALID_PIXELS = 1_764_644

EXPECTED_TEST_VALID_PIXELS = 1_627_964


EXPECTED_TOTAL_PARAMETERS = 601_105

EXPECTED_OPTIMIZED_PARAMETERS = 598_801


KNOWN_SOURCE_DISCONNECTED_PARAMETERS = {
    "rgb_cbl4.conv.conv_h2l.weight",
    "rgb_cbl4.conv.conv_l2l.weight",
}


# =============================================================================
# 2. FROZEN TRAINING BUDGET
# =============================================================================

MAX_EPOCHS = 80

BATCH_SIZE = 2

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

ETA_MIN = 1e-5

GRADIENT_CLIP_NORM = 5.0

MIN_EPOCHS_BEFORE_STOP = 20

EARLY_STOPPING_PATIENCE = 15

# Early connectivity must be demonstrated after AMP has produced
# a real update of the initially zero residual head.
MAX_EARLY_GRADIENT_BATCHES = 16

NUM_WORKERS = 0

USE_MIXED_PRECISION = True

LOSS_NAME = "masked_physical_residual_L1"

SLOPE_LOSS_WEIGHT = 0.0

REUSE_COMPLETED_RUN = True

FORCE_RETRAIN = False

REQUIRE_PHASE9B2A_V3_ACCEPTANCE = True


# =============================================================================
# 3. PROJECT PATHS
# =============================================================================

TRACK_ROOT = Path(
    "/content/drive/MyDrive/GDEMSR/DEM_SR_Track1"
)

PHASE5_ROOT = (
    TRACK_ROOT
    / "phase5_multiroi_b4b_crossroi"
)

PHASE8_ROOT = (
    TRACK_ROOT
    / "phase8_standard_baseline_benchmark"
)

PHASE9_ROOT = (
    TRACK_ROOT
    / "phase9_sota_dem_optical_benchmark"
)

PHASE9B_ROOT = (
    PHASE9_ROOT
    / "phase9B_fdsr_dem"
)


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

PHASE8A_CONTRACT_PATH = (
    PHASE8_ROOT
    / "configs"
    / "phase8A_protocol_contract.json"
)

PHASE9B1_MANIFEST_PATH = (
    PHASE9_ROOT
    / "manifests"
    / "phase9B1_completion_manifest.json"
)

PHASE9B1_MODEL_CONTRACT_PATH = (
    PHASE9B_ROOT
    / "configs"
    / "phase9B1_fdsr_dem_model_contract.json"
)

ADAPTED_MODEL_SOURCE_PATH = (
    PHASE9B_ROOT
    / "source"
    / "fdsr_dem_protocolA1.py"
)

INITIAL_CHECKPOINT_PATH = (
    PHASE9B_ROOT
    / "models"
    / "fdsr_dem_identity_init_seed20260723.pt"
)

PHASE9B2A_V3_ACCEPTANCE_PATH = (
    PHASE9_ROOT
    / "manifests"
    / "phase9B2A_v3_acceptance_manifest.json"
)


# =============================================================================
# 4. OUTPUT PATHS
# =============================================================================

MODEL_ROOT = (
    PHASE9B_ROOT
    / "models"
    / "phase9B2_training"
)

PREDICTION_ROOT = (
    PHASE9B_ROOT
    / "predictions"
)

METRIC_ROOT = (
    PHASE9B_ROOT
    / "metrics"
)

LOG_ROOT = (
    PHASE9B_ROOT
    / "logs"
)

CONFIG_ROOT = (
    PHASE9B_ROOT
    / "configs"
)

REPORT_ROOT = (
    PHASE9B_ROOT
    / "reports"
)

ARCHIVE_ROOT = (
    PHASE9B_ROOT
    / "archived_runs"
)

MANIFEST_ROOT = (
    PHASE9_ROOT
    / "manifests"
)


BEST_CHECKPOINT_PATH = (
    MODEL_ROOT
    / "best_model.pt"
)

LAST_CHECKPOINT_PATH = (
    MODEL_ROOT
    / "last_model.pt"
)

RUN_CONFIG_PATH = (
    CONFIG_ROOT
    / "phase9B2_fdsr_dem_run_config_v3.json"
)

TRAINING_HISTORY_PATH = (
    LOG_ROOT
    / "phase9B2_fdsr_training_history_v3.csv"
)

EARLY_GRADIENT_GATE_PATH = (
    LOG_ROOT
    / "phase9B2_early_gradient_gate_v3.json"
)

PER_PATCH_METRICS_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_per_patch_elevation_metrics_v3.csv"
)

PER_ROI_METRICS_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_per_roi_elevation_metrics_v3.csv"
)

POOLED_METRICS_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_pooled_elevation_metrics_v3.csv"
)

EFFICIENCY_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_efficiency_v3.json"
)

PREDICTION_INVENTORY_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_prediction_inventory_v3.csv"
)

RUN_SUMMARY_PATH = (
    METRIC_ROOT
    / "phase9B2_fdsr_run_summary_v3.json"
)

SUMMARY_REPORT_PATH = (
    REPORT_ROOT
    / "phase9B2_fdsr_completion_summary_v3.txt"
)

FAILURE_REPORT_PATH = (
    REPORT_ROOT
    / "phase9B2_failure_report_v3.json"
)

COMPLETION_MANIFEST_PATH = (
    MANIFEST_ROOT
    / "phase9B2_completion_manifest.json"
)


# =============================================================================
# 5. GENERAL HELPERS
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            block = handle.read(
                chunk_size
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def stable_json_sha256(
    payload: Any,
) -> str:

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def read_json(
    path: Path,
) -> Dict[str, Any]:

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        return json.load(
            handle
        )


def to_jsonable(
    value: Any,
) -> Any:

    if isinstance(
        value,
        Path,
    ):
        return str(value)

    if isinstance(
        value,
        dict,
    ):
        return {
            str(k): to_jsonable(v)
            for k, v
            in value.items()
        }

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            to_jsonable(v)
            for v
            in value
        ]

    if isinstance(
        value,
        np.ndarray,
    ):
        return value.tolist()

    if isinstance(
        value,
        np.integer,
    ):
        return int(value)

    if isinstance(
        value,
        np.floating,
    ):
        return float(value)

    if isinstance(
        value,
        np.bool_,
    ):
        return bool(value)

    if isinstance(
        value,
        torch.Tensor,
    ):

        if value.numel() == 1:
            return value.detach().cpu().item()

        return (
            value
            .detach()
            .cpu()
            .tolist()
        )

    return value


def write_json(
    path: Path,
    payload: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            to_jsonable(payload),
            handle,
            indent=2,
            ensure_ascii=False,
        )

        handle.write("\n")


def state_dict_sha256(
    model: nn.Module,
) -> str:

    digest = hashlib.sha256()

    for name, tensor in sorted(
        model.state_dict().items()
    ):

        digest.update(
            name.encode("utf-8")
        )

        digest.update(
            str(tuple(tensor.shape)).encode(
                "utf-8"
            )
        )

        digest.update(
            str(tensor.dtype).encode(
                "utf-8"
            )
        )

        digest.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()


def scalar_to_str(
    value: Any,
) -> str:

    array = np.asarray(
        value
    )

    if array.shape == ():
        value = array.item()

    elif array.size == 1:
        value = array.reshape(-1)[0]

    if isinstance(
        value,
        bytes,
    ):
        value = value.decode(
            "utf-8"
        )

    return str(
        value
    )


def normalize_split_value(
    value: Any,
) -> str:

    value = (
        str(value)
        .strip()
        .lower()
    )

    mapping = {
        "validation": "val",
        "valid": "val",
        "buffer": "unused_buffer",
        "unused": "unused_buffer",
        "spatial_buffer": "unused_buffer",
    }

    return mapping.get(
        value,
        value,
    )


def find_key_recursive(
    value: Any,
    key: str,
) -> Optional[Any]:

    if isinstance(
        value,
        dict,
    ):

        if key in value:
            return value[key]

        for child in value.values():

            found = find_key_recursive(
                child,
                key,
            )

            if found is not None:
                return found

    elif isinstance(
        value,
        list,
    ):

        for child in value:

            found = find_key_recursive(
                child,
                key,
            )

            if found is not None:
                return found

    return None


def resolve_patch_path(
    raw_path: Any,
) -> Path:

    raw = Path(
        str(raw_path)
    )

    candidates = [
        raw,
        TRACK_ROOT / raw,
        PHASE5_ROOT / raw,
        PHASE5_ROOT / raw.name,
    ]

    for candidate in candidates:

        if candidate.exists():
            return candidate

    return raw


def seed_everything(
    seed: int,
) -> None:

    os.environ[
        "PYTHONHASHSEED"
    ] = str(seed)

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


def autocast_context(
    device: torch.device,
    enabled: bool,
):

    if device.type == "cuda":

        return torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=enabled,
        )

    return nullcontext()


# =============================================================================
# 6. COMPLETE PREVIOUS-RUN ARCHIVAL
# =============================================================================

def archive_path(
    path: Path,
    archive_dir: Path,
) -> None:

    if not path.exists():
        return

    target = (
        archive_dir
        / path.name
    )

    counter = 1

    while target.exists():

        target = (
            archive_dir
            / f"{path.name}_{counter}"
        )

        counter += 1

    shutil.move(
        str(path),
        str(target),
    )


def archive_previous_run_bundle(
    reason: str,
) -> Optional[Path]:

    # Keep the exact expressions below because the source-acceptance
    # audit verifies this inventory statically.

    run_owned_paths = [
        MODEL_ROOT,
        PREDICTION_ROOT / "val",
        PREDICTION_ROOT / "test",
        RUN_CONFIG_PATH,
        TRAINING_HISTORY_PATH,
        EARLY_GRADIENT_GATE_PATH,
        PER_PATCH_METRICS_PATH,
        PER_ROI_METRICS_PATH,
        POOLED_METRICS_PATH,
        EFFICIENCY_PATH,
        PREDICTION_INVENTORY_PATH,
        RUN_SUMMARY_PATH,
        SUMMARY_REPORT_PATH,
        FAILURE_REPORT_PATH,
        COMPLETION_MANIFEST_PATH,
    ]

    existing = [
        path
        for path in run_owned_paths
        if path.exists()
    ]

    if not existing:
        return None

    archive_dir = (
        ARCHIVE_ROOT
        / datetime.now().strftime(
            "%Y%m%dT%H%M%S"
        )
    )

    archive_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        archive_dir
        / "archive_reason.json",
        {
            "archived_at_utc": utc_now(),
            "reason": reason,
            "source_revision_id": (
                SOURCE_REVISION_ID
            ),
            "paths": [
                str(path)
                for path
                in existing
            ],
        },
    )

    for path in existing:

        archive_path(
            path,
            archive_dir,
        )

    return archive_dir


def ensure_output_directories() -> None:

    for path in [
        MODEL_ROOT,
        PREDICTION_ROOT / "val",
        PREDICTION_ROOT / "test",
        METRIC_ROOT,
        LOG_ROOT,
        CONFIG_ROOT,
        REPORT_ROOT,
        ARCHIVE_ROOT,
        MANIFEST_ROOT,
    ]:

        path.mkdir(
            parents=True,
            exist_ok=True,
        )


# =============================================================================
# 7. SOURCE IDENTITY
# =============================================================================

if "__file__" not in globals():

    raise RuntimeError(
        "Phase-9B.2 Corrected V2 must be executed from its saved "
        "Python source file, for example with Colab %run, so that "
        "the Phase-9B.2A-V2 approved source SHA can be verified."
    )


CURRENT_SOURCE_PATH = Path(
    __file__
).resolve()

CURRENT_SOURCE_SHA256 = (
    sha256_file(
        CURRENT_SOURCE_PATH
    )
)


# =============================================================================
# 8. HEADER
# =============================================================================

print("=" * 124)

print(
    "TRACK-1 PHASE-9B.2 CORRECTED V2 — "
    "FDSR-DEM FROZEN PROTOCOL-A TRAINING "
    "AND ELEVATION EVALUATION"
)

print("=" * 124)

print(
    "Run UTC                :",
    utc_now(),
)

print(
    "Python                 :",
    platform.python_version(),
)

print(
    "PyTorch                :",
    torch.__version__,
)

print(
    "CUDA available         :",
    torch.cuda.is_available(),
)

if torch.cuda.is_available():

    print(
        "GPU                    :",
        torch.cuda.get_device_name(0),
    )

print(
    "Source path             :",
    CURRENT_SOURCE_PATH,
)

print(
    "Source SHA-256          :",
    CURRENT_SOURCE_SHA256,
)

print(
    "Source revision         :",
    SOURCE_REVISION_ID,
)

print(
    "Pretrained weights      : PROHIBITED"
)

print(
    "Test-set tuning         : PROHIBITED"
)

print(
    "Hydrology evaluation    : DEFERRED TO PHASE-7D"
)

print()


# =============================================================================
# 9. VERIFY REQUIRED FROZEN ASSETS
# =============================================================================

required_assets = [
    SPLIT_PATH,
    NORM_STATS_PATH,
    PHASE8A_CONTRACT_PATH,
    PHASE9B1_MANIFEST_PATH,
    PHASE9B1_MODEL_CONTRACT_PATH,
    ADAPTED_MODEL_SOURCE_PATH,
    INITIAL_CHECKPOINT_PATH,
]

missing_assets = [
    str(path)
    for path in required_assets
    if not path.exists()
]

if missing_assets:

    raise FileNotFoundError(
        "Phase-9B.2 Corrected V2 cannot start.\n"
        "Missing required frozen assets:\n - "
        + "\n - ".join(
            missing_assets
        )
    )


# =============================================================================
# 10. VERIFY PHASE-9B.1 PROVENANCE
# =============================================================================

phase9b1_manifest_sha256 = (
    sha256_file(
        PHASE9B1_MANIFEST_PATH
    )
)

if (
    phase9b1_manifest_sha256
    != EXPECTED_PHASE9B1_MANIFEST_SHA256
):

    raise RuntimeError(
        "Phase-9B.1 completion manifest SHA changed.\n"
        f"Expected: {EXPECTED_PHASE9B1_MANIFEST_SHA256}\n"
        f"Found   : {phase9b1_manifest_sha256}"
    )


phase9b1_manifest = read_json(
    PHASE9B1_MANIFEST_PATH
)

if (
    str(
        phase9b1_manifest.get(
            "status",
            "",
        )
    ).upper()
    != "COMPLETED"
):

    raise RuntimeError(
        "Phase-9B.1 is not COMPLETED."
    )


if (
    phase9b1_manifest.get(
        "phase9B2_training_authorized"
    )
    is not True
):

    raise RuntimeError(
        "Phase-9B.1 did not authorize "
        "Phase-9B.2 training."
    )


model_contract_sha256 = (
    sha256_file(
        PHASE9B1_MODEL_CONTRACT_PATH
    )
)

if (
    model_contract_sha256
    != EXPECTED_PHASE9B1_MODEL_CONTRACT_SHA256
):

    raise RuntimeError(
        "Phase-9B.1 model contract SHA changed.\n"
        f"Expected: {EXPECTED_PHASE9B1_MODEL_CONTRACT_SHA256}\n"
        f"Found   : {model_contract_sha256}"
    )


phase9b1_model_contract = read_json(
    PHASE9B1_MODEL_CONTRACT_PATH
)


contract_serialized = json.dumps(
    phase9b1_model_contract,
    sort_keys=True,
)

if (
    EXPECTED_FDSR_COMMIT
    not in contract_serialized
):

    raise RuntimeError(
        "Expected official FDSR commit "
        "is absent from the Phase-9B.1 contract."
    )


contract_parameter_count = (
    find_key_recursive(
        phase9b1_model_contract,
        "parameter_count",
    )
)

if (
    contract_parameter_count is not None
    and int(contract_parameter_count)
    != EXPECTED_TOTAL_PARAMETERS
):

    raise RuntimeError(
        "Phase-9B.1 architecture parameter "
        "count changed."
    )


contract_connected_count = (
    find_key_recursive(
        phase9b1_model_contract,
        "gradient_connected_parameter_count",
    )
)

if (
    contract_connected_count is not None
    and int(contract_connected_count)
    != EXPECTED_OPTIMIZED_PARAMETERS
):

    raise RuntimeError(
        "Phase-9B.1 gradient-connected "
        "parameter count changed."
    )


adapted_source_sha256 = (
    sha256_file(
        ADAPTED_MODEL_SOURCE_PATH
    )
)

if (
    adapted_source_sha256
    != EXPECTED_ADAPTED_SOURCE_SHA256
):

    raise RuntimeError(
        "Adapted FDSR source changed."
    )


initial_checkpoint_sha256 = (
    sha256_file(
        INITIAL_CHECKPOINT_PATH
    )
)

if (
    initial_checkpoint_sha256
    != EXPECTED_INITIAL_CHECKPOINT_SHA256
):

    raise RuntimeError(
        "Phase-9B.1 identity checkpoint changed.\n"
        f"Expected: {EXPECTED_INITIAL_CHECKPOINT_SHA256}\n"
        f"Found   : {initial_checkpoint_sha256}"
    )


# =============================================================================
# 11. VERIFY SPLIT METADATA
# =============================================================================

split_df = pd.read_csv(
    SPLIT_PATH
)

if "split" not in split_df.columns:

    raise RuntimeError(
        "Frozen split CSV has no 'split' column."
    )

required_split_columns = {
    "split",
    "patch_file",
    "patch_name",
    "patch_id",
    "roi_id",
}

missing_split_columns = (
    required_split_columns
    - set(split_df.columns)
)

if missing_split_columns:

    raise RuntimeError(
        "Frozen split CSV missing columns: "
        + str(
            sorted(
                missing_split_columns
            )
        )
    )


split_df = split_df.copy()

split_df[
    "_split_norm"
] = (
    split_df[
        "split"
    ].map(
        normalize_split_value
    )
)


split_sha256 = (
    sha256_file(
        SPLIT_PATH
    )
)

if (
    split_sha256
    != EXPECTED_SPLIT_SHA256
):

    raise RuntimeError(
        "Protocol-A split SHA changed."
    )


split_counts = (
    split_df[
        "_split_norm"
    ]
    .value_counts()
    .to_dict()
)


if (
    len(split_df)
    != EXPECTED_TOTAL_PATCHES
):

    raise RuntimeError(
        "Frozen split total patch count changed."
    )


for split_name, expected_count in (
    EXPECTED_SPLIT_COUNTS.items()
):

    observed_count = int(
        split_counts.get(
            split_name,
            0,
        )
    )

    if observed_count != expected_count:

        raise RuntimeError(
            f"Frozen {split_name} count changed: "
            f"{observed_count} vs {expected_count}."
        )


# =============================================================================
# 12. VERIFY NORMALIZATION
# =============================================================================

norm_stats = read_json(
    NORM_STATS_PATH
)

normalization_sha256 = (
    sha256_file(
        NORM_STATS_PATH
    )
)


x_mean = np.asarray(
    norm_stats["x_mean"],
    dtype=np.float32,
)

x_std = np.asarray(
    norm_stats["x_std"],
    dtype=np.float32,
)


legacy_y_mean = float(
    norm_stats["y_mean"]
)

legacy_y_std = float(
    norm_stats["y_std"]
)


if (
    x_mean.shape != (10,)
    or x_std.shape != (10,)
):

    raise RuntimeError(
        "Frozen normalization must "
        "contain ten input channels."
    )


if not np.isfinite(
    x_mean
).all():

    raise RuntimeError(
        "x_mean contains non-finite values."
    )


if (
    not np.isfinite(
        x_std
    ).all()
    or np.any(
        x_std <= 0
    )
):

    raise RuntimeError(
        "x_std must be finite and positive."
    )


# -----------------------------------------------------------------------------
# CORRECTED BLOCKER 1
# -----------------------------------------------------------------------------

DEM_MEAN_M = float(x_mean[0])

DEM_STD_M = float(x_std[0])

DEM_OUTPUT_SCALE_M = DEM_STD_M


if (
    not np.isfinite(
        DEM_OUTPUT_SCALE_M
    )
    or DEM_OUTPUT_SCALE_M <= 0
):

    raise RuntimeError(
        "Invalid DEM output scale."
    )


# =============================================================================
# 13. RECONSTRUCT THE EXACT V2 FROZEN CONTRACT
# =============================================================================

# This dictionary must remain byte-for-byte semantically equivalent
# to the contract reconstructed by Phase-9B.2A-V2.

FROZEN_CONTRACT = {
    "source_revision_id": (
        SOURCE_REVISION_ID
    ),
    "protocol": (
        "Protocol-A1 target-grid "
        "residual DEM refinement"
    ),
    "split_sha256": (
        split_sha256
    ),
    "normalization_sha256": (
        normalization_sha256
    ),
    "phase9B1_manifest_sha256": (
        phase9b1_manifest_sha256
    ),
    "adapted_model_source_sha256": (
        adapted_source_sha256
    ),
    "model": {
        "model_id": "fdsr_dem",
        "input_modalities": (
            "srtm_bc + NAIP RGB"
        ),
        "dem_channel": 0,
        "rgb_channels": [
            4,
            5,
            6,
        ],
        "excluded_channels": [
            1,
            2,
            3,
            7,
            8,
            9,
        ],
        "total_parameters": (
            EXPECTED_TOTAL_PARAMETERS
        ),
        "optimized_parameters": (
            EXPECTED_OPTIMIZED_PARAMETERS
        ),
        "frozen_disconnected_parameters": (
            sorted(
                KNOWN_SOURCE_DISCONNECTED_PARAMETERS
            )
        ),
    },
    "residual_parameterization": {
        "network_coordinate": (
            "normalized DEM coordinate"
        ),
        "physical_formula": (
            "residual_m = "
            "network_residual * x_std[0]"
        ),
        "dem_mean_m": (
            DEM_MEAN_M
        ),
        "dem_std_m": (
            DEM_STD_M
        ),
        "legacy_y_mean_used": False,
        "legacy_y_std_used": False,
        "zero_head_identity": True,
    },
    "training": {
        "seed": 42,
        "max_epochs": 80,
        "batch_size": 2,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR",
        "eta_min": 1e-5,
        "gradient_clip_norm": 5.0,
        "minimum_epoch_before_stop": 20,
        "early_stopping_patience": 15,
        "loss": (
            "masked_physical_residual_L1"
        ),
        "slope_loss_weight": 0.0,
        "checkpoint_metric": (
            "pooled validation elevation MAE"
        ),
        "test_tuning": False,
        "pretrained_weights": False,
    },
    "evaluation": {
        "validation_patches": 27,
        "test_patches": 25,
        "validation_valid_pixels": (
            EXPECTED_VAL_VALID_PIXELS
        ),
        "test_valid_pixels": (
            EXPECTED_TEST_VALID_PIXELS
        ),
        "hydrology": (
            "deferred_to_frozen_Phase7D"
        ),
    },
}


FROZEN_CONTRACT_SHA256 = (
    stable_json_sha256(
        FROZEN_CONTRACT
    )
)


# =============================================================================
# 14. REQUIRE PHASE-9B.2A-V2 ACCEPTANCE
# =============================================================================

if REQUIRE_PHASE9B2A_V3_ACCEPTANCE:

    if not PHASE9B2A_V3_ACCEPTANCE_PATH.exists():

        raise RuntimeError(
            "\nPHASE-9B.2 TRAINING REMAINS LOCKED.\n\n"
            "Run Phase-9B.2A-V2 on this exact source first.\n\n"
            f"Expected manifest:\n"
            f"{PHASE9B2A_V3_ACCEPTANCE_PATH}\n\n"
            f"Current source SHA:\n"
            f"{CURRENT_SOURCE_SHA256}\n\n"
            f"Frozen contract SHA:\n"
            f"{FROZEN_CONTRACT_SHA256}\n"
        )


    acceptance = read_json(
        PHASE9B2A_V3_ACCEPTANCE_PATH
    )


    if (
        str(
            acceptance.get(
                "status",
                "",
            )
        ).upper()
        != "COMPLETED_PASSED"
    ):

        raise RuntimeError(
            "Phase-9B.2A-V2 did not pass."
        )


    if (
        acceptance.get(
            "phase9B2_training_authorized"
        )
        is not True
    ):

        raise RuntimeError(
            "Phase-9B.2A-V2 did not authorize training."
        )


    if (
        acceptance.get(
            "approved_source_revision_id"
        )
        != SOURCE_REVISION_ID
    ):

        raise RuntimeError(
            "Acceptance belongs to another "
            "source revision."
        )


    if (
        acceptance.get(
            "approved_frozen_contract_sha256"
        )
        != FROZEN_CONTRACT_SHA256
    ):

        raise RuntimeError(
            "Acceptance belongs to another "
            "frozen training contract."
        )


    if (
        acceptance.get(
            "approved_source_sha256"
        )
        != CURRENT_SOURCE_SHA256
    ):

        raise RuntimeError(
            "Acceptance source SHA does not match "
            "the Python source currently being executed.\n"
            f"Approved: {acceptance.get('approved_source_sha256')}\n"
            f"Current : {CURRENT_SOURCE_SHA256}"
        )


# =============================================================================
# 15. IMPORT FROZEN FDSR ARCHITECTURE
# =============================================================================

module_spec = (
    importlib.util.spec_from_file_location(
        "fdsr_dem_protocolA1",
        ADAPTED_MODEL_SOURCE_PATH,
    )
)

if (
    module_spec is None
    or module_spec.loader is None
):

    raise RuntimeError(
        "Could not construct FDSR module specification."
    )


fdsr_module = (
    importlib.util.module_from_spec(
        module_spec
    )
)

module_spec.loader.exec_module(
    fdsr_module
)

FDSRDEM = (
    fdsr_module.FDSRDEM
)


# =============================================================================
# 16. LOAD PRISTINE IDENTITY CHECKPOINT
# =============================================================================

initial_checkpoint = torch.load(
    INITIAL_CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False,
)


if (
    initial_checkpoint.get(
        "trained"
    )
    is not False
):

    raise RuntimeError(
        "Phase-9B.1 identity checkpoint "
        "is not marked untrained."
    )


if (
    int(
        initial_checkpoint.get(
            "training_steps",
            -1,
        )
    )
    != 0
):

    raise RuntimeError(
        "Phase-9B.1 checkpoint contains "
        "training steps."
    )


initial_state = (
    initial_checkpoint.get(
        "state_dict"
    )
)

if initial_state is None:

    initial_state = (
        initial_checkpoint.get(
            "model_state_dict"
        )
    )


if initial_state is None:

    raise RuntimeError(
        "Identity checkpoint has no state dict."
    )


model_kwargs = dict(
    initial_checkpoint.get(
        "model_kwargs",
        {},
    )
)


model = FDSRDEM(
    **model_kwargs
)


strict_result = (
    model.load_state_dict(
        initial_state,
        strict=True,
    )
)


if (
    strict_result.missing_keys
    or strict_result.unexpected_keys
):

    raise RuntimeError(
        "Strict identity checkpoint load failed."
    )


expected_initial_state_sha = (
    initial_checkpoint.get(
        "state_dict_sha256"
    )
)

if expected_initial_state_sha:

    loaded_initial_state_sha = (
        state_dict_sha256(
            model
        )
    )

    if (
        loaded_initial_state_sha
        != expected_initial_state_sha
    ):

        raise RuntimeError(
            "Loaded identity state SHA mismatch."
        )


# =============================================================================
# 17. FREEZE EXACT SOURCE-DISCONNECTED PARAMETERS
# =============================================================================

named_parameters = dict(
    model.named_parameters()
)

missing_disconnected = (
    KNOWN_SOURCE_DISCONNECTED_PARAMETERS
    - set(named_parameters)
)

if missing_disconnected:

    raise RuntimeError(
        "Expected disconnected parameters are missing:\n"
        + "\n".join(
            sorted(
                missing_disconnected
            )
        )
    )


for name in (
    KNOWN_SOURCE_DISCONNECTED_PARAMETERS
):

    named_parameters[
        name
    ].requires_grad_(False)


total_parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
)

optimized_parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)


if (
    total_parameter_count
    != EXPECTED_TOTAL_PARAMETERS
):

    raise RuntimeError(
        f"Total parameter count changed: "
        f"{total_parameter_count:,}"
    )


if (
    optimized_parameter_count
    != EXPECTED_OPTIMIZED_PARAMETERS
):

    raise RuntimeError(
        f"Optimized parameter count changed: "
        f"{optimized_parameter_count:,}"
    )


# =============================================================================
# 18. RUN CONFIGURATION IDENTITY
# =============================================================================

use_amp = bool(
    USE_MIXED_PRECISION
    and torch.cuda.is_available()
)


RUN_CONFIG_HASH_PAYLOAD = {
    "corrected_version": (
        CORRECTED_VERSION
    ),
    "source_revision_id": (
        SOURCE_REVISION_ID
    ),
    "source_sha256": (
        CURRENT_SOURCE_SHA256
    ),
    "frozen_contract_sha256": (
        FROZEN_CONTRACT_SHA256
    ),
    "split_sha256": (
        split_sha256
    ),
    "normalization_sha256": (
        normalization_sha256
    ),
    "adapted_source_sha256": (
        adapted_source_sha256
    ),
    "initial_checkpoint_sha256": (
        initial_checkpoint_sha256
    ),
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "scheduler": "CosineAnnealingLR",
    "eta_min": ETA_MIN,
    "gradient_clip_norm": (
        GRADIENT_CLIP_NORM
    ),
    "early_stopping_patience": (
        EARLY_STOPPING_PATIENCE
    ),
    "minimum_epoch_before_stop": (
        MIN_EPOCHS_BEFORE_STOP
    ),
    "loss": LOSS_NAME,
    "mixed_precision": use_amp,
    "dem_output_scale_m": (
        DEM_OUTPUT_SCALE_M
    ),
    "test_tuning": False,
}


RUN_CONFIG_SHA256 = (
    stable_json_sha256(
        RUN_CONFIG_HASH_PAYLOAD
    )
)


# =============================================================================
# 19. REUSE OR ARCHIVE PRIOR TRAINING RUN
# =============================================================================

reuse_completed_run = False

existing_completion = None


if (
    COMPLETION_MANIFEST_PATH.exists()
    and BEST_CHECKPOINT_PATH.exists()
    and REUSE_COMPLETED_RUN
    and not FORCE_RETRAIN
):

    try:

        existing_completion = read_json(
            COMPLETION_MANIFEST_PATH
        )

        existing_best = torch.load(
            BEST_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False,
        )

        compatible = (
            str(
                existing_completion.get(
                    "status",
                    "",
                )
            ).upper()
            == "COMPLETED"
            and existing_completion.get(
                "corrected_version"
            )
            == CORRECTED_VERSION
            and existing_best.get(
                "source_revision_id"
            )
            == SOURCE_REVISION_ID
            and existing_best.get(
                "source_sha256"
            )
            == CURRENT_SOURCE_SHA256
            and existing_best.get(
                "frozen_contract_sha256"
            )
            == FROZEN_CONTRACT_SHA256
            and existing_best.get(
                "run_config_sha256"
            )
            == RUN_CONFIG_SHA256
            and existing_best.get(
                "test_metrics_used_for_selection"
            )
            is False
        )

        if compatible:
            reuse_completed_run = True

    except Exception:

        reuse_completed_run = False


if not reuse_completed_run:

    archived = (
        archive_previous_run_bundle(
            reason=(
                "Starting fresh Phase-9B.2 "
                "Corrected-V2 run."
            )
        )
    )

    if archived is not None:

        print(
            "Previous Phase-9B.2 run archived:",
            archived,
        )


ensure_output_directories()


# =============================================================================
# 20. WRITE CONFIG BEFORE ANY PATCH TENSOR ACCESS
# =============================================================================

run_config = {
    "phase": PHASE,
    "corrected_version": (
        CORRECTED_VERSION
    ),
    "source_revision_id": (
        SOURCE_REVISION_ID
    ),
    "source_path": (
        str(
            CURRENT_SOURCE_PATH
        )
    ),
    "source_sha256": (
        CURRENT_SOURCE_SHA256
    ),
    "run_config_sha256": (
        RUN_CONFIG_SHA256
    ),
    "frozen_contract_sha256": (
        FROZEN_CONTRACT_SHA256
    ),
    "created_at_utc": utc_now(),
    "model": {
        "model_id": MODEL_ID,
        "display_name": DISPLAY_NAME,
        "input_modalities": (
            "srtm_bc + NAIP RGB"
        ),
        "dem_channel": 0,
        "rgb_channels": [
            4,
            5,
            6,
        ],
        "excluded_channels": [
            1,
            2,
            3,
            7,
            8,
            9,
        ],
        "total_parameters": (
            total_parameter_count
        ),
        "optimized_parameters": (
            optimized_parameter_count
        ),
        "frozen_source_disconnected": (
            sorted(
                KNOWN_SOURCE_DISCONNECTED_PARAMETERS
            )
        ),
    },
    "residual_output_mapping": {
        "network_coordinate": (
            "normalized DEM coordinate"
        ),
        "formula": (
            "pred_residual_m = "
            "model_residual * x_std[0]"
        ),
        "dem_mean_m": (
            DEM_MEAN_M
        ),
        "dem_std_m": (
            DEM_STD_M
        ),
        "dem_output_scale_m": (
            DEM_OUTPUT_SCALE_M
        ),
        "legacy_target_mean_recorded": (
            legacy_y_mean
        ),
        "legacy_target_std_recorded": (
            legacy_y_std
        ),
        "legacy_target_stats_used_for_model_output": (
            False
        ),
        "zero_head_identity_preserved": True,
    },
    "optimization": {
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "eta_min": ETA_MIN,
        "gradient_clip_norm": (
            GRADIENT_CLIP_NORM
        ),
        "minimum_epoch_before_stop": (
            MIN_EPOCHS_BEFORE_STOP
        ),
        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),
        "loss": LOSS_NAME,
        "slope_loss_weight": (
            SLOPE_LOSS_WEIGHT
        ),
        "mixed_precision": use_amp,
        "checkpoint_metric": (
            "pooled_validation_elevation_MAE_m"
        ),
        "pretrained_weights": False,
        "test_tuning": False,
    },
    "evaluation": {
        "validation_patches": (
            EXPECTED_VAL_PATCHES
        ),
        "validation_valid_pixels": (
            EXPECTED_VAL_VALID_PIXELS
        ),
        "test_patches": (
            EXPECTED_TEST_PATCHES
        ),
        "test_valid_pixels": (
            EXPECTED_TEST_VALID_PIXELS
        ),
        "hydrology": (
            "deferred_to_frozen_Phase7D"
        ),
    },
}


write_json(
    RUN_CONFIG_PATH,
    run_config,
)


# =============================================================================
# 21. DATASET
# =============================================================================

class ProtocolAFDSRDataset(
    Dataset
):

    def __init__(
        self,
        dataframe: pd.DataFrame,
        split_name: str,
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ):

        self.dataframe = (
            dataframe[
                dataframe[
                    "_split_norm"
                ]
                == split_name
            ]
            .reset_index(
                drop=True
            )
            .copy()
        )

        self.split_name = (
            split_name
        )

        self.x_mean = np.asarray(
            x_mean,
            dtype=np.float32,
        )

        self.x_std = np.asarray(
            x_std,
            dtype=np.float32,
        )


    def __len__(
        self,
    ):

        return len(
            self.dataframe
        )


    def __getitem__(
        self,
        index: int,
    ):

        row = (
            self.dataframe
            .iloc[index]
        )

        patch_path = (
            resolve_patch_path(
                row[
                    "patch_file"
                ]
            )
        )

        if not patch_path.exists():

            raise FileNotFoundError(
                f"Patch not found: {patch_path}"
            )


        with np.load(
            patch_path,
            allow_pickle=True,
        ) as data:

            required_keys = {
                "x",
                "residual",
                "dep3",
                "srtm_bc",
                "valid",
                "roi_id",
            }

            missing = (
                required_keys
                - set(
                    data.files
                )
            )

            if missing:

                raise KeyError(
                    f"{patch_path} missing keys: "
                    f"{sorted(missing)}"
                )


            x_raw = (
                data["x"]
                .astype(
                    np.float32
                )
            )

            residual = (
                data["residual"]
                .astype(
                    np.float32
                )
            )

            reference_dem = (
                data["dep3"]
                .astype(
                    np.float32
                )
            )

            srtm_bc = (
                data["srtm_bc"]
                .astype(
                    np.float32
                )
            )

            stored_valid = (
                data["valid"]
                .astype(
                    bool
                )
            )

            stored_roi_id = (
                scalar_to_str(
                    data["roi_id"]
                )
            )


        if (
            x_raw.shape
            != (
                10,
                PATCH_SIZE,
                PATCH_SIZE,
            )
        ):

            raise RuntimeError(
                f"Unexpected x shape: "
                f"{x_raw.shape}"
            )


        for name, array in {
            "residual": residual,
            "reference_dem": (
                reference_dem
            ),
            "srtm_bc": srtm_bc,
            "valid": stored_valid,
        }.items():

            if (
                array.shape
                != (
                    PATCH_SIZE,
                    PATCH_SIZE,
                )
            ):

                raise RuntimeError(
                    f"Unexpected {name} shape: "
                    f"{array.shape}"
                )


        csv_roi_id = str(
            row[
                "roi_id"
            ]
        )

        if (
            stored_roi_id
            != csv_roi_id
        ):

            raise RuntimeError(
                f"ROI mismatch in {patch_path}: "
                f"CSV={csv_roi_id}, "
                f"NPZ={stored_roi_id}"
            )


        # -------------------------------------------------------------
        # Frozen Protocol-A validity:
        # stored mask AND finiteness across all ten stored x channels.
        # -------------------------------------------------------------

        valid = (
            stored_valid
            & np.isfinite(x_raw).all(axis=0)
        )


        for name, array in {
            "residual": residual,
            "reference_dem": (
                reference_dem
            ),
            "srtm_bc": srtm_bc,
        }.items():

            if np.any(
                valid
                & ~np.isfinite(
                    array
                )
            ):

                raise RuntimeError(
                    f"{name} non-finite on "
                    f"valid support in "
                    f"{patch_path}."
                )


        # -------------------------------------------------------------
        # DEM input = x_raw[0]
        # -------------------------------------------------------------

        dem_raw = (
            x_raw[0]
            .copy()
        )

        dem_raw[
            ~np.isfinite(
                dem_raw
            )
        ] = self.x_mean[0]


        dem_norm = (
            dem_raw
            - self.x_mean[0]
        ) / self.x_std[0]


        # -------------------------------------------------------------
        # Optical input = x_raw[4:7] only.
        # -------------------------------------------------------------

        rgb_raw = (
            x_raw[4:7]
            .copy()
        )


        for local_index, global_index in enumerate(
            [
                4,
                5,
                6,
            ]
        ):

            channel = (
                rgb_raw[
                    local_index
                ]
            )

            channel[
                ~np.isfinite(
                    channel
                )
            ] = self.x_mean[
                global_index
            ]

            rgb_raw[
                local_index
            ] = channel


        rgb_norm = (
            rgb_raw
            - self.x_mean[
                4:7,
                None,
                None,
            ]
        ) / self.x_std[
            4:7,
            None,
            None,
        ]


        residual_clean = (
            residual.copy()
        )

        residual_clean[
            ~np.isfinite(
                residual_clean
            )
        ] = 0.0


        reference_clean = (
            reference_dem.copy()
        )

        reference_clean[
            ~np.isfinite(
                reference_clean
            )
        ] = 0.0


        srtm_clean = (
            srtm_bc.copy()
        )

        srtm_clean[
            ~np.isfinite(
                srtm_clean
            )
        ] = 0.0


        return {
            "rgb": (
                torch.from_numpy(
                    rgb_norm.astype(
                        np.float32
                    )
                )
            ),
            "base_dem_norm": (
                torch.from_numpy(
                    dem_norm[
                        None
                    ].astype(
                        np.float32
                    )
                )
            ),
            "target_residual_m": (
                torch.from_numpy(
                    residual_clean[
                        None
                    ].astype(
                        np.float32
                    )
                )
            ),
            "reference_dem": (
                torch.from_numpy(
                    reference_clean[
                        None
                    ].astype(
                        np.float32
                    )
                )
            ),
            "srtm_bc": (
                torch.from_numpy(
                    srtm_clean[
                        None
                    ].astype(
                        np.float32
                    )
                )
            ),
            "valid": (
                torch.from_numpy(
                    valid[
                        None
                    ]
                )
            ),
            "patch_name": str(
                row[
                    "patch_name"
                ]
            ),
            "patch_id": str(
                row[
                    "patch_id"
                ]
            ),
            "roi_id": csv_roi_id,
            "patch_file": (
                str(
                    patch_path
                )
            ),
        }


# =============================================================================
# 22. TRAIN / VALIDATION DATASETS ONLY
# =============================================================================

train_dataset = (
    ProtocolAFDSRDataset(
        dataframe=split_df,
        split_name="train",
        x_mean=x_mean,
        x_std=x_std,
    )
)

val_dataset = (
    ProtocolAFDSRDataset(
        dataframe=split_df,
        split_name="val",
        x_mean=x_mean,
        x_std=x_std,
    )
)


if (
    len(train_dataset)
    != EXPECTED_SPLIT_COUNTS[
        "train"
    ]
):

    raise RuntimeError(
        "Training patch count changed."
    )


if (
    len(val_dataset)
    != EXPECTED_VAL_PATCHES
):

    raise RuntimeError(
        "Validation patch count changed."
    )


# =============================================================================
# 23. SEPARATE NON-SHUFFLED SEMANTIC PREFLIGHT
# =============================================================================

preflight_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
    drop_last=False,
)


preflight_batch = next(
    iter(
        preflight_loader
    )
)


if (
    tuple(
        preflight_batch[
            "rgb"
        ].shape[1:]
    )
    != (
        3,
        PATCH_SIZE,
        PATCH_SIZE,
    )
):

    raise RuntimeError(
        "Unexpected RGB preflight shape."
    )


if (
    tuple(
        preflight_batch[
            "base_dem_norm"
        ].shape[1:]
    )
    != (
        1,
        PATCH_SIZE,
        PATCH_SIZE,
    )
):

    raise RuntimeError(
        "Unexpected DEM preflight shape."
    )


if not bool(
    torch.isfinite(
        preflight_batch[
            "rgb"
        ]
    ).all()
):

    raise RuntimeError(
        "Preflight RGB contains "
        "non-finite values."
    )


if not bool(
    torch.isfinite(
        preflight_batch[
            "base_dem_norm"
        ]
    ).all()
):

    raise RuntimeError(
        "Preflight DEM contains "
        "non-finite values."
    )


preflight_valid = (
    preflight_batch[
        "valid"
    ].bool()
)


if not bool(
    preflight_valid.any()
):

    raise RuntimeError(
        "Preflight contains zero valid pixels."
    )


# ------------------------------------------------------------------
# Semantic gate 1:
# de-normalized x[0] must reproduce stored srtm_bc.
# ------------------------------------------------------------------

preflight_dem_m = (
    preflight_batch[
        "base_dem_norm"
    ]
    * DEM_STD_M
    + DEM_MEAN_M
)


dem_semantic_error = torch.abs(
    preflight_dem_m
    - preflight_batch[
        "srtm_bc"
    ]
)


preflight_dem_semantic_max_error_m = float(
    dem_semantic_error[
        preflight_valid
    ]
    .max()
    .item()
)


if (
    preflight_dem_semantic_max_error_m
    > 1e-3
):

    raise RuntimeError(
        "DEM channel semantic gate failed: "
        "inverse-normalized x[0] does not "
        "match stored srtm_bc.\n"
        f"Maximum error: "
        f"{preflight_dem_semantic_max_error_m:.9f} m"
    )


# ------------------------------------------------------------------
# Semantic gate 2:
# stored residual must equal dep3 - srtm_bc.
# ------------------------------------------------------------------

expected_residual = (
    preflight_batch[
        "reference_dem"
    ]
    - preflight_batch[
        "srtm_bc"
    ]
)


residual_semantic_error = torch.abs(
    preflight_batch[
        "target_residual_m"
    ]
    - expected_residual
)


preflight_residual_semantic_max_error_m = float(
    residual_semantic_error[
        preflight_valid
    ]
    .max()
    .item()
)


if (
    preflight_residual_semantic_max_error_m
    > 1e-3
):

    raise RuntimeError(
        "Residual semantic gate failed: "
        "stored residual does not equal "
        "dep3 - srtm_bc.\n"
        f"Maximum error: "
        f"{preflight_residual_semantic_max_error_m:.9f} m"
    )


del (
    preflight_loader,
    preflight_batch,
    preflight_valid,
    preflight_dem_m,
    dem_semantic_error,
    expected_residual,
    residual_semantic_error,
)


# =============================================================================
# 24. TRAINING AND VALIDATION LOADERS
# =============================================================================

seed_everything(
    SEED
)


loader_generator = torch.Generator()

loader_generator.manual_seed(
    SEED
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    generator=loader_generator,
    drop_last=False,
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    drop_last=False,
)


# =============================================================================
# 25. LOSS
# =============================================================================

def masked_physical_residual_l1(
    predicted_residual_m: torch.Tensor,
    target_residual_m: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:

    if (
        predicted_residual_m.shape
        != target_residual_m.shape
    ):

        raise RuntimeError(
            "Prediction/target residual "
            "shape mismatch."
        )


    support = (
        valid.bool()
        & torch.isfinite(
            predicted_residual_m
        )
        & torch.isfinite(
            target_residual_m
        )
    )


    if not bool(
        support.any()
    ):

        raise RuntimeError(
            "No finite valid residual pixels."
        )


    return torch.abs(
        predicted_residual_m[
            support
        ]
        - target_residual_m[
            support
        ]
    ).mean()


# =============================================================================
# 26. FDSR PHYSICAL-COORDINATE CONSISTENCY
# =============================================================================

def assert_fdsr_coordinate_consistency(
    outputs: Dict[str, torch.Tensor],
    predicted_dem_m: torch.Tensor,
    valid: torch.Tensor,
    tolerance_m: float = 1e-3,
) -> float:

    internal_prediction_m = (
        outputs["prediction"].float()
        * DEM_STD_M
        + DEM_MEAN_M
    )


    support = valid.bool()


    if not bool(
        support.any()
    ):

        raise RuntimeError(
            "Coordinate-consistency gate "
            "has zero valid pixels."
        )


    difference = torch.abs(
        predicted_dem_m.float()
        - internal_prediction_m
    )


    internal_coordinate_max_error_m = float(
        difference[
            support
        ]
        .max()
        .detach()
        .cpu()
    )


    if (
        internal_coordinate_max_error_m
        > tolerance_m
    ):

        raise RuntimeError(
            "FDSR coordinate inconsistency: "
            f"{internal_coordinate_max_error_m:.8f} m "
            f"> {tolerance_m:.8f} m."
        )


    return (
        internal_coordinate_max_error_m
    )


# =============================================================================
# 27. CORRECTED EARLY-GRADIENT AUDIT
# =============================================================================

# Exact names are retained as audit-visible hints. Runtime resolution
# also supports prefix matching if a nested module contributes a suffix.

REPRESENTATIVE_UPSTREAM_PARAMETERS = [
    "conv_rgb1.weight",
    "conv_dp1.weight",
    "msb1.conv1.weight",
    "conv_recon1.weight",
    "residual_head.weight",
]


REPRESENTATIVE_PREFIX_GROUPS = {
    "rgb_input": "conv_rgb1",
    "dem_input": "conv_dp1",
    "multi_scale_block": "msb1",
    "reconstruction": "conv_recon1",
    "residual_head": "residual_head",
}


def audit_connected_gradients(
    model: nn.Module,
) -> Dict[str, Any]:

    trainable = {
        name: parameter
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    }


    missing_gradients = []

    nonfinite_gradients = []


    for name, parameter in (
        trainable.items()
    ):

        gradient = parameter.grad

        if gradient is None:

            missing_gradients.append(
                name
            )

            continue


        if not bool(
            torch.isfinite(
                gradient
            ).all()
        ):

            nonfinite_gradients.append(
                name
            )


    representative_status = {}


    for group_name, prefix in (
        REPRESENTATIVE_PREFIX_GROUPS.items()
    ):

        candidate_names = [
            name
            for name in trainable
            if (
                name == prefix
                or name.startswith(
                    prefix + "."
                )
            )
        ]


        group_has_finite = False

        group_has_nonzero = False


        for name in candidate_names:

            gradient = (
                trainable[
                    name
                ].grad
            )

            if gradient is None:
                continue


            if bool(
                torch.isfinite(
                    gradient
                ).all()
            ):

                group_has_finite = True


                if bool(
                    torch.any(
                        torch.abs(
                            gradient
                        )
                        > 0
                    )
                ):

                    group_has_nonzero = True


        representative_status[
            group_name
        ] = {
            "prefix": prefix,
            "matched_parameter_names": (
                candidate_names
            ),
            "finite_gradient_present": (
                group_has_finite
            ),
            "nonzero_gradient_present": (
                group_has_nonzero
            ),
        }


    representatives_pass = all(
        item[
            "matched_parameter_names"
        ]
        and item[
            "finite_gradient_present"
        ]
        and item[
            "nonzero_gradient_present"
        ]
        for item in (
            representative_status.values()
        )
    )


    passed = (
        not missing_gradients
        and not nonfinite_gradients
        and representatives_pass
    )


    return {
        "passed": passed,
        "trainable_tensor_count": (
            len(trainable)
        ),
        "missing_gradient_names": (
            sorted(
                missing_gradients
            )
        ),
        "nonfinite_gradient_names": (
            sorted(
                nonfinite_gradients
            )
        ),
        "representative_parameters": (
            representative_status
        ),
    }


# =============================================================================
# 28. POOLED VALIDATION EVALUATION
# =============================================================================

@torch.inference_mode()
def evaluate_pooled(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    expected_pixels: Optional[int] = None,
) -> Dict[str, Any]:

    model.eval()


    absolute_sum = 0.0

    squared_sum = 0.0

    signed_sum = 0.0

    pixel_count = 0

    maximum_coordinate_error_m = 0.0


    for batch in loader:

        rgb = (
            batch["rgb"]
            .to(
                device,
                non_blocking=True,
            )
        )

        base_dem_norm = (
            batch[
                "base_dem_norm"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        srtm_bc = (
            batch[
                "srtm_bc"
            ]
            .to(
                device,
                non_blocking=True,
            )
            .float()
        )

        reference_dem = (
            batch[
                "reference_dem"
            ]
            .to(
                device,
                non_blocking=True,
            )
            .float()
        )

        valid = (
            batch[
                "valid"
            ]
            .to(
                device,
                non_blocking=True,
            )
            .bool()
        )


        outputs = model(
            rgb,
            base_dem_norm,
        )


        # -------------------------------------------------------------
        # CORRECTED BLOCKER 1
        # -------------------------------------------------------------

        predicted_residual_m = outputs["residual"].float() * DEM_OUTPUT_SCALE_M


        predicted_dem = (
            srtm_bc
            + predicted_residual_m
        )


        coordinate_error = (
            assert_fdsr_coordinate_consistency(
                outputs=outputs,
                predicted_dem_m=predicted_dem,
                valid=valid,
            )
        )


        maximum_coordinate_error_m = max(
            maximum_coordinate_error_m,
            coordinate_error,
        )


        error = (
            predicted_dem
            - reference_dem
        )


        values = (
            error[
                valid
            ]
        )


        if values.numel() == 0:
            continue


        absolute_sum += float(
            torch.abs(
                values
            )
            .sum()
            .cpu()
        )

        squared_sum += float(
            torch.square(
                values
            )
            .sum()
            .cpu()
        )

        signed_sum += float(
            values
            .sum()
            .cpu()
        )

        pixel_count += int(
            values.numel()
        )


    if pixel_count == 0:

        raise RuntimeError(
            "Evaluation contains zero "
            "valid pixels."
        )


    if (
        expected_pixels is not None
        and pixel_count != expected_pixels
    ):

        raise RuntimeError(
            "Frozen evaluation support changed: "
            f"{pixel_count:,} vs "
            f"{expected_pixels:,}."
        )


    return {
        "valid_pixels": pixel_count,
        "mae": (
            absolute_sum
            / pixel_count
        ),
        "rmse": math.sqrt(
            squared_sum
            / pixel_count
        ),
        "bias": (
            signed_sum
            / pixel_count
        ),
        "internal_coordinate_max_error_m": (
            maximum_coordinate_error_m
        ),
    }


# =============================================================================
# 29. TRAIN ONE EPOCH
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    early_gradient_state: Dict[str, Any],
) -> Dict[str, Any]:

    model.train()

    loss_sum = 0.0
    batches = 0
    valid_pixels_seen = 0

    parameter_map = dict(
        model.named_parameters()
    )

    residual_head_weight = (
        parameter_map[
            "residual_head.weight"
        ]
    )

    early_gradient_state.setdefault(
        "checked",
        False,
    )

    early_gradient_state.setdefault(
        "passed",
        False,
    )

    early_gradient_state.setdefault(
        "first_successful_head_update_seen",
        False,
    )

    early_gradient_state.setdefault(
        "amp_skipped_updates_before_first_success",
        0,
    )

    early_gradient_state.setdefault(
        "post_update_audit_attempts",
        0,
    )


    for batch_index, batch in enumerate(
        loader
    ):

        rgb = (
            batch["rgb"]
            .to(
                device,
                non_blocking=True,
            )
        )

        base_dem_norm = (
            batch["base_dem_norm"]
            .to(
                device,
                non_blocking=True,
            )
        )

        target_residual_m = (
            batch["target_residual_m"]
            .to(
                device,
                non_blocking=True,
            )
        )

        valid = (
            batch["valid"]
            .to(
                device,
                non_blocking=True,
            )
            .bool()
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        with autocast_context(
            device,
            use_amp,
        ):

            outputs = model(
                rgb,
                base_dem_norm,
            )

            predicted_residual_m = outputs["residual"] * DEM_OUTPUT_SCALE_M

            loss = (
                masked_physical_residual_l1(
                    predicted_residual_m,
                    target_residual_m,
                    valid,
                )
            )


        if not bool(
            torch.isfinite(
                loss
            )
        ):

            raise FloatingPointError(
                f"Non-finite training loss at "
                f"epoch={epoch}, "
                f"batch={batch_index}."
            )


        scaler.scale(
            loss
        ).backward()

        scaler.unscale_(
            optimizer
        )


        # -------------------------------------------------------------
        # V3 CONNECTIVITY RULE
        #
        # The FDSR residual head is exactly zero at initialization.
        # Therefore upstream gradients are expected to be zero until
        # that head receives a REAL optimizer update.
        #
        # Dynamic AMP may skip early optimizer steps while reducing
        # its loss scale. Such skips are not connectivity failures.
        #
        # Once a successful nonzero residual-head update has occurred,
        # require a later finite backward pass to demonstrate nonzero
        # gradients in representative upstream modules.
        # -------------------------------------------------------------

        if (
            epoch == 1
            and early_gradient_state.get(
                "first_successful_head_update_seen",
                False,
            )
            and not early_gradient_state.get(
                "passed",
                False,
            )
        ):

            gradient_result = (
                audit_connected_gradients(
                    model
                )
            )

            early_gradient_state[
                "post_update_audit_attempts"
            ] += 1

            early_gradient_state[
                "last_post_update_gradient_audit"
            ] = gradient_result


            if gradient_result[
                "passed"
            ]:

                early_gradient_state.update(
                    {
                        "checked": True,
                        "passed": True,
                        "gradient_emergence_epoch": epoch,
                        "gradient_emergence_batch_index": (
                            batch_index
                        ),
                    }
                )

                write_json(
                    EARLY_GRADIENT_GATE_PATH,
                    early_gradient_state,
                )

                print(
                    "Early gradient-emergence gate PASSED "
                    f"at epoch={epoch}, batch={batch_index}."
                )


            else:

                missing = (
                    gradient_result[
                        "missing_gradient_names"
                    ]
                )

                nonfinite = (
                    gradient_result[
                        "nonfinite_gradient_names"
                    ]
                )


                # A structurally missing gradient after the head has
                # updated is a real connectivity failure.
                if missing:

                    write_json(
                        EARLY_GRADIENT_GATE_PATH,
                        early_gradient_state,
                    )

                    raise RuntimeError(
                        "Post-head-update connectivity gate "
                        "found missing gradients:\n"
                        + json.dumps(
                            gradient_result,
                            indent=2,
                        )
                    )


                # If all trainable gradients are finite but upstream
                # representatives remain zero, connectivity failed.
                if not nonfinite:

                    write_json(
                        EARLY_GRADIENT_GATE_PATH,
                        early_gradient_state,
                    )

                    raise RuntimeError(
                        "Post-head-update gradients are finite "
                        "but representative upstream gradients "
                        "did not emerge:\n"
                        + json.dumps(
                            gradient_result,
                            indent=2,
                        )
                    )


                # Nonfinite gradients may cause another legal AMP
                # scale reduction. Keep the bounded early audit alive.


        head_before = (
            residual_head_weight
            .detach()
            .float()
            .clone()
        )

        scale_before = float(
            scaler.get_scale()
        )


        torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter
                in model.parameters()
                if parameter.requires_grad
            ],
            GRADIENT_CLIP_NORM,
        )


        scaler.step(
            optimizer
        )

        scaler.update()


        scale_after = float(
            scaler.get_scale()
        )


        head_after = (
            residual_head_weight
            .detach()
            .float()
        )


        head_delta = float(
            torch.max(
                torch.abs(
                    head_after
                    - head_before
                )
            )
            .detach()
            .cpu()
        )


        amp_scale_decreased = (
            scale_after
            < scale_before
        )


        successful_head_update = (
            not amp_scale_decreased
            and bool(
                torch.isfinite(
                    head_after
                ).all()
            )
            and head_delta > 0.0
        )


        if (
            epoch == 1
            and not early_gradient_state.get(
                "first_successful_head_update_seen",
                False,
            )
        ):

            if successful_head_update:

                early_gradient_state.update(
                    {
                        "first_successful_head_update_seen": True,
                        "first_successful_head_update_epoch": epoch,
                        "first_successful_head_update_batch_index": (
                            batch_index
                        ),
                        "first_successful_head_update_scale_before": (
                            scale_before
                        ),
                        "first_successful_head_update_scale_after": (
                            scale_after
                        ),
                        "first_successful_head_update_max_abs_delta": (
                            head_delta
                        ),
                    }
                )

                write_json(
                    EARLY_GRADIENT_GATE_PATH,
                    early_gradient_state,
                )

                print(
                    "First successful residual-head update "
                    f"confirmed at epoch={epoch}, "
                    f"batch={batch_index}, "
                    f"scale={scale_after:.1f}."
                )


            elif amp_scale_decreased:

                early_gradient_state[
                    "amp_skipped_updates_before_first_success"
                ] += 1


        # Hard bounded window: we do not permit the connectivity
        # question to remain unresolved indefinitely.

        if (
            epoch == 1
            and (
                batch_index + 1
                >= MAX_EARLY_GRADIENT_BATCHES
            )
            and not early_gradient_state.get(
                "passed",
                False,
            )
        ):

            early_gradient_state[
                "checked"
            ] = True

            early_gradient_state[
                "passed"
            ] = False

            early_gradient_state[
                "failure_reason"
            ] = (
                "No verified post-update upstream gradient "
                "emergence within bounded early window."
            )

            write_json(
                EARLY_GRADIENT_GATE_PATH,
                early_gradient_state,
            )

            raise RuntimeError(
                "Early gradient-emergence gate did not "
                f"pass within the first "
                f"{MAX_EARLY_GRADIENT_BATCHES} minibatches.\n"
                + json.dumps(
                    early_gradient_state,
                    indent=2,
                )
            )


        loss_sum += float(
            loss.detach().cpu()
        )

        batches += 1

        valid_pixels_seen += int(
            valid.sum().item()
        )


    if (
        epoch == 1
        and not early_gradient_state.get(
            "passed",
            False,
        )
    ):

        raise RuntimeError(
            "Epoch 1 ended without a passed "
            "gradient-emergence gate."
        )


    return {
        "train_loss_m": (
            loss_sum
            / max(
                1,
                batches,
            )
        ),
        "train_batches": (
            batches
        ),
        "train_valid_pixels_seen": (
            valid_pixels_seen
        ),
    }


# =============================================================================
# 30. CHECKPOINT HELPER
# =============================================================================

def build_checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    validation_metrics: Dict[str, Any],
):

    return {
        "phase": PHASE,
        "corrected_version": (
            CORRECTED_VERSION
        ),
        "source_revision_id": (
            SOURCE_REVISION_ID
        ),
        "source_sha256": (
            CURRENT_SOURCE_SHA256
        ),
        "saved_at_utc": utc_now(),
        "epoch": epoch,
        "model_id": MODEL_ID,
        "model_kwargs": (
            model_kwargs
        ),
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "validation_metrics": (
            validation_metrics
        ),
        "total_parameter_count": (
            total_parameter_count
        ),
        "optimized_parameter_count": (
            optimized_parameter_count
        ),
        "frozen_source_parameters": (
            sorted(
                KNOWN_SOURCE_DISCONNECTED_PARAMETERS
            )
        ),
        "dem_output_scale_m": (
            DEM_OUTPUT_SCALE_M
        ),
        "frozen_contract_sha256": (
            FROZEN_CONTRACT_SHA256
        ),
        "run_config_sha256": (
            RUN_CONFIG_SHA256
        ),
        "split_sha256": (
            split_sha256
        ),
        "normalization_sha256": (
            normalization_sha256
        ),
        "adapted_source_sha256": (
            adapted_source_sha256
        ),
        "initial_checkpoint_sha256": (
            initial_checkpoint_sha256
        ),
        "test_metrics_used_for_selection": False,
    }


# =============================================================================
# 31. FAILURE RETENTION
# =============================================================================

def write_failure_state(
    status: str,
    exception: Exception,
    training_performed: bool,
    best_checkpoint_frozen: bool,
    test_access_started: bool,
):

    payload = {
        "phase": PHASE,
        "corrected_version": (
            CORRECTED_VERSION
        ),
        "source_revision_id": (
            SOURCE_REVISION_ID
        ),
        "source_sha256": (
            CURRENT_SOURCE_SHA256
        ),
        "status": status,
        "failed_at_utc": utc_now(),
        "exception_type": (
            type(
                exception
            ).__name__
        ),
        "exception_message": (
            str(
                exception
            )
        ),
        "traceback": (
            traceback.format_exc()
        ),
        "training_performed": (
            training_performed
        ),
        "best_checkpoint_frozen": (
            best_checkpoint_frozen
        ),
        "test_access_started": (
            test_access_started
        ),
        "test_metrics_used_for_selection": False,
        "frozen_contract_sha256": (
            FROZEN_CONTRACT_SHA256
        ),
        "run_config_sha256": (
            RUN_CONFIG_SHA256
        ),
        "best_checkpoint_exists": (
            BEST_CHECKPOINT_PATH.exists()
        ),
        "last_checkpoint_exists": (
            LAST_CHECKPOINT_PATH.exists()
        ),
    }


    write_json(
        FAILURE_REPORT_PATH,
        payload,
    )


    write_json(
        COMPLETION_MANIFEST_PATH,
        {
            "phase": PHASE,
            "corrected_version": (
                CORRECTED_VERSION
            ),
            "source_revision_id": (
                SOURCE_REVISION_ID
            ),
            "source_sha256": (
                CURRENT_SOURCE_SHA256
            ),
            "status": status,
            "failed_at_utc": utc_now(),
            "training_performed": (
                training_performed
            ),
            "best_checkpoint_frozen": (
                best_checkpoint_frozen
            ),
            "test_access_started": (
                test_access_started
            ),
            "test_metrics_used_for_selection": False,
            "failure_report": (
                str(
                    FAILURE_REPORT_PATH
                )
            ),
            "frozen_contract_sha256": (
                FROZEN_CONTRACT_SHA256
            ),
            "run_config_sha256": (
                RUN_CONFIG_SHA256
            ),
        },
    )


# =============================================================================
# 32. TRAIN OR REUSE
# =============================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


history_rows: List[
    Dict[str, Any]
] = []


best_epoch = None

stopped_epoch = None

best_val_metrics = None


early_gradient_state = {
    "checked": False,
    "passed": False,
    "first_successful_head_update_seen": False,
    "amp_skipped_updates_before_first_success": 0,
    "post_update_audit_attempts": 0,
    "reason": (
        "FDSR identity initialization has a zero residual head. "
        "Dynamic AMP may legally skip early optimizer steps while "
        "reducing its loss scale. Upstream gradient emergence is "
        "therefore tested only after a confirmed successful nonzero "
        "residual-head update, within a bounded early window."
    ),
}


training_start = (
    time.perf_counter()
)


if reuse_completed_run:

    print(
        "Reusing completed compatible "
        "Phase-9B.2 V2 run."
    )


    best_checkpoint = torch.load(
        BEST_CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )


    model = FDSRDEM(
        **best_checkpoint.get(
            "model_kwargs",
            {},
        )
    )


    model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )


    for name in (
        KNOWN_SOURCE_DISCONNECTED_PARAMETERS
    ):

        dict(
            model.named_parameters()
        )[
            name
        ].requires_grad_(False)


    model = model.to(
        device
    )


    best_epoch = int(
        best_checkpoint[
            "epoch"
        ]
    )


    best_val_metrics = dict(
        best_checkpoint[
            "validation_metrics"
        ]
    )


    if (
        TRAINING_HISTORY_PATH.exists()
    ):

        existing_history = pd.read_csv(
            TRAINING_HISTORY_PATH
        )

        if not existing_history.empty:

            stopped_epoch = int(
                existing_history.iloc[
                    -1
                ][
                    "epoch"
                ]
            )


else:

    # Fresh model reload from pristine identity checkpoint.

    model = FDSRDEM(
        **model_kwargs
    )


    model.load_state_dict(
        initial_state,
        strict=True,
    )


    for name in (
        KNOWN_SOURCE_DISCONNECTED_PARAMETERS
    ):

        dict(
            model.named_parameters()
        )[
            name
        ].requires_grad_(False)


    model = model.to(
        device
    )


    optimizer_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]


    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=MAX_EPOCHS,
            eta_min=ETA_MIN,
        )
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )


    best_val_mae = float(
        "inf"
    )

    epochs_without_improvement = 0


    try:

        for epoch in range(
            1,
            MAX_EPOCHS + 1,
        ):

            epoch_start = (
                time.perf_counter()
            )


            train_metrics = (
                train_one_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    use_amp=use_amp,
                    epoch=epoch,
                    early_gradient_state=(
                        early_gradient_state
                    ),
                )
            )


            val_metrics = (
                evaluate_pooled(
                    model=model,
                    loader=val_loader,
                    device=device,
                    expected_pixels=(
                        EXPECTED_VAL_VALID_PIXELS
                    ),
                )
            )


            if not np.isfinite(
                [
                    val_metrics["mae"],
                    val_metrics["rmse"],
                    val_metrics["bias"],
                ]
            ).all():

                raise FloatingPointError(
                    "Non-finite validation metrics."
                )


            current_lr = float(
                optimizer
                .param_groups[0][
                    "lr"
                ]
            )


            improved = (
                val_metrics[
                    "mae"
                ]
                < best_val_mae
                - 1e-12
            )


            if improved:

                best_val_mae = float(
                    val_metrics[
                        "mae"
                    ]
                )

                best_epoch = epoch

                best_val_metrics = dict(
                    val_metrics
                )

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1


            scheduler.step()


            checkpoint_payload = (
                build_checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    validation_metrics=(
                        val_metrics
                    ),
                )
            )


            if improved:

                torch.save(
                    checkpoint_payload,
                    BEST_CHECKPOINT_PATH,
                )


            torch.save(
                checkpoint_payload,
                LAST_CHECKPOINT_PATH,
            )


            history_row = {
                "epoch": epoch,
                "learning_rate": (
                    current_lr
                ),
                **train_metrics,
                "val_valid_pixels": (
                    val_metrics[
                        "valid_pixels"
                    ]
                ),
                "val_mae": (
                    val_metrics[
                        "mae"
                    ]
                ),
                "val_rmse": (
                    val_metrics[
                        "rmse"
                    ]
                ),
                "val_bias": (
                    val_metrics[
                        "bias"
                    ]
                ),
                "val_coordinate_error_m": (
                    val_metrics[
                        "internal_coordinate_max_error_m"
                    ]
                ),
                "improved": improved,
                "best_val_mae": (
                    best_val_mae
                ),
                "best_epoch": (
                    best_epoch
                ),
                "epochs_without_improvement": (
                    epochs_without_improvement
                ),
                "epoch_seconds": (
                    time.perf_counter()
                    - epoch_start
                ),
            }


            history_rows.append(
                history_row
            )


            pd.DataFrame(
                history_rows
            ).to_csv(
                TRAINING_HISTORY_PATH,
                index=False,
            )


            print(
                f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
                f"loss={train_metrics['train_loss_m']:.6f} m | "
                f"val MAE={val_metrics['mae']:.6f} | "
                f"RMSE={val_metrics['rmse']:.6f} | "
                f"bias={val_metrics['bias']:.6f} | "
                f"best={best_val_mae:.6f}@{best_epoch}"
            )


            if (
                epoch
                >= MIN_EPOCHS_BEFORE_STOP
                and epochs_without_improvement
                >= EARLY_STOPPING_PATIENCE
            ):

                stopped_epoch = epoch

                print(
                    f"Early stopping at epoch "
                    f"{epoch}."
                )

                break


    except Exception as exc:

        write_failure_state(
            status="FAILED_DURING_TRAINING",
            exception=exc,
            training_performed=True,
            best_checkpoint_frozen=(
                BEST_CHECKPOINT_PATH.exists()
            ),
            test_access_started=False,
        )

        raise


    if stopped_epoch is None:

        if history_rows:

            stopped_epoch = int(
                history_rows[
                    -1
                ][
                    "epoch"
                ]
            )


    if not BEST_CHECKPOINT_PATH.exists():

        raise RuntimeError(
            "Training ended without a "
            "best validation checkpoint."
        )


    if not EARLY_GRADIENT_GATE_PATH.exists():

        raise RuntimeError(
            "Early-gradient artifact missing."
        )


    gradient_gate = read_json(
        EARLY_GRADIENT_GATE_PATH
    )


    if (
        gradient_gate.get(
            "passed"
        )
        is not True
    ):

        raise RuntimeError(
            "Early-gradient gate did not pass."
        )


    best_checkpoint = torch.load(
        BEST_CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )


    if (
        best_checkpoint.get(
            "source_sha256"
        )
        != CURRENT_SOURCE_SHA256
    ):

        raise RuntimeError(
            "Best checkpoint source SHA mismatch."
        )


    if (
        best_checkpoint.get(
            "frozen_contract_sha256"
        )
        != FROZEN_CONTRACT_SHA256
    ):

        raise RuntimeError(
            "Best checkpoint contract SHA mismatch."
        )


    if (
        best_checkpoint.get(
            "run_config_sha256"
        )
        != RUN_CONFIG_SHA256
    ):

        raise RuntimeError(
            "Best checkpoint run-config SHA mismatch."
        )


    model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )


    best_epoch = int(
        best_checkpoint[
            "epoch"
        ]
    )


    best_val_metrics = dict(
        best_checkpoint[
            "validation_metrics"
        ]
    )


training_wall_seconds = (
    time.perf_counter()
    - training_start
)


# =============================================================================
# 33. FREEZE BEST CHECKPOINT BEFORE TEST DATASET IS CREATED
# =============================================================================

best_checkpoint_sha256 = sha256_file(
    BEST_CHECKPOINT_PATH
)


best_model_state_sha256 = (
    state_dict_sha256(
        model
    )
)


if (
    best_checkpoint.get(
        "test_metrics_used_for_selection"
    )
    is not False
):

    raise RuntimeError(
        "Best checkpoint does not explicitly "
        "declare validation-only selection."
    )


print()
print(
    "Best checkpoint frozen using "
    "validation only."
)

print(
    "  Best epoch       :",
    best_epoch,
)

print(
    "  Validation MAE   :",
    f"{best_val_metrics['mae']:.6f} m",
)

print(
    "  Checkpoint SHA   :",
    best_checkpoint_sha256,
)

print(
    "  Test tensors     : NOT ACCESSED"
)


# =============================================================================
# 34. SCREENING SLOPE METRICS
# =============================================================================

def slope_error_sums_numpy(
    predicted_dem: np.ndarray,
    reference_dem: np.ndarray,
    valid: np.ndarray,
):

    predicted = predicted_dem.astype(
        np.float64
    )

    reference = reference_dem.astype(
        np.float64
    )

    valid = valid.astype(
        bool
    )


    pred_dx = 0.5 * (
        predicted[
            1:-1,
            2:
        ]
        - predicted[
            1:-1,
            :-2
        ]
    )

    pred_dy = 0.5 * (
        predicted[
            2:,
            1:-1
        ]
        - predicted[
            :-2,
            1:-1
        ]
    )

    ref_dx = 0.5 * (
        reference[
            1:-1,
            2:
        ]
        - reference[
            1:-1,
            :-2
        ]
    )

    ref_dy = 0.5 * (
        reference[
            2:,
            1:-1
        ]
        - reference[
            :-2,
            1:-1
        ]
    )


    support = (
        valid[
            1:-1,
            1:-1
        ]
        & valid[
            1:-1,
            2:
        ]
        & valid[
            1:-1,
            :-2
        ]
        & valid[
            2:,
            1:-1
        ]
        & valid[
            :-2,
            1:-1
        ]
    )


    if not np.any(
        support
    ):

        return {
            "count": 0,
            "abs_sum": 0.0,
            "squared_sum": 0.0,
            "signed_sum": 0.0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
        }


    pred_slope = np.degrees(
        np.arctan(
            np.sqrt(
                pred_dx ** 2
                + pred_dy ** 2
            )
        )
    )

    ref_slope = np.degrees(
        np.arctan(
            np.sqrt(
                ref_dx ** 2
                + ref_dy ** 2
            )
        )
    )


    error = (
        pred_slope[
            support
        ]
        - ref_slope[
            support
        ]
    )


    count = int(
        error.size
    )

    abs_sum = float(
        np.abs(
            error
        ).sum(
            dtype=np.float64
        )
    )

    squared_sum = float(
        np.square(
            error
        ).sum(
            dtype=np.float64
        )
    )

    signed_sum = float(
        error.sum(
            dtype=np.float64
        )
    )


    return {
        "count": count,
        "abs_sum": abs_sum,
        "squared_sum": squared_sum,
        "signed_sum": signed_sum,
        "mae": (
            abs_sum
            / count
        ),
        "rmse": math.sqrt(
            squared_sum
            / count
        ),
        "bias": (
            signed_sum
            / count
        ),
    }


def patch_elevation_statistics(
    predicted_dem: np.ndarray,
    reference_dem: np.ndarray,
    valid: np.ndarray,
):

    error = (
        predicted_dem.astype(
            np.float64
        )
        - reference_dem.astype(
            np.float64
        )
    )


    values = (
        error[
            valid.astype(
                bool
            )
        ]
    )


    if values.size == 0:

        raise RuntimeError(
            "Patch contains zero valid pixels."
        )


    absolute = np.abs(
        values
    )


    slope = (
        slope_error_sums_numpy(
            predicted_dem,
            reference_dem,
            valid,
        )
    )


    return {
        "valid_pixels": (
            int(
                values.size
            )
        ),
        "abs_sum": float(
            absolute.sum(
                dtype=np.float64
            )
        ),
        "squared_sum": float(
            np.square(
                values
            ).sum(
                dtype=np.float64
            )
        ),
        "signed_sum": float(
            values.sum(
                dtype=np.float64
            )
        ),
        "mae": float(
            np.mean(
                absolute
            )
        ),
        "rmse": float(
            np.sqrt(
                np.mean(
                    np.square(
                        values
                    )
                )
            )
        ),
        "bias": float(
            np.mean(
                values
            )
        ),
        "median_abs_error": float(
            np.median(
                absolute
            )
        ),
        "p90_abs_error": float(
            np.percentile(
                absolute,
                90,
            )
        ),
        "p95_abs_error": float(
            np.percentile(
                absolute,
                95,
            )
        ),
        "screening_slope_pixels": (
            slope[
                "count"
            ]
        ),
        "screening_slope_abs_sum": (
            slope[
                "abs_sum"
            ]
        ),
        "screening_slope_squared_sum": (
            slope[
                "squared_sum"
            ]
        ),
        "screening_slope_signed_sum": (
            slope[
                "signed_sum"
            ]
        ),
        "screening_slope_mae_deg": (
            slope[
                "mae"
            ]
        ),
        "screening_slope_rmse_deg": (
            slope[
                "rmse"
            ]
        ),
        "screening_slope_bias_deg": (
            slope[
                "bias"
            ]
        ),
    }


# =============================================================================
# 35. SAVE PREDICTIONS AND FINAL SPLIT METRICS
# =============================================================================

@torch.inference_mode()
def save_split_predictions_and_metrics(
    model: nn.Module,
    dataset: Dataset,
    split_name: str,
    device: torch.device,
    checkpoint_epoch: int,
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
]:

    model.eval()


    output_dir = (
        PREDICTION_ROOT
        / split_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    for stale_file in (
        output_dir.glob(
            "*.npz"
        )
    ):

        stale_file.unlink()


    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


    rows = []


    pooled = {
        "abs_sum": 0.0,
        "squared_sum": 0.0,
        "signed_sum": 0.0,
        "valid_pixels": 0,
        "slope_abs_sum": 0.0,
        "slope_squared_sum": 0.0,
        "slope_signed_sum": 0.0,
        "slope_pixels": 0,
    }


    for batch in loader:

        rgb = (
            batch[
                "rgb"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        base_dem_norm = (
            batch[
                "base_dem_norm"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )


        outputs = model(
            rgb,
            base_dem_norm,
        )


        # -------------------------------------------------------------
        # CORRECTED BLOCKER 1
        # -------------------------------------------------------------

        predicted_residual_m = outputs["residual"].float() * DEM_OUTPUT_SCALE_M


        srtm_tensor = (
            batch[
                "srtm_bc"
            ]
            .to(
                device
            )
            .float()
        )


        predicted_dem = (
            srtm_tensor
            + predicted_residual_m
        )


        export_valid = (
            batch[
                "valid"
            ]
            .to(
                device
            )
            .bool()
        )


        assert_fdsr_coordinate_consistency(
            outputs=outputs,
            predicted_dem_m=predicted_dem,
            valid=export_valid,
        )


        pred_dem_np = (
            predicted_dem[
                0,
                0
            ]
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )


        pred_residual_np = (
            predicted_residual_m[
                0,
                0
            ]
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )


        reference_np = (
            batch[
                "reference_dem"
            ][
                0,
                0
            ]
            .numpy()
            .astype(
                np.float32
            )
        )


        srtm_np = (
            batch[
                "srtm_bc"
            ][
                0,
                0
            ]
            .numpy()
            .astype(
                np.float32
            )
        )


        valid_np = (
            batch[
                "valid"
            ][
                0,
                0
            ]
            .numpy()
            .astype(
                bool
            )
        )


        statistics = (
            patch_elevation_statistics(
                pred_dem_np,
                reference_np,
                valid_np,
            )
        )


        patch_name = str(
            batch[
                "patch_name"
            ][0]
        )

        patch_id = str(
            batch[
                "patch_id"
            ][0]
        )

        roi_id = str(
            batch[
                "roi_id"
            ][0]
        )

        source_patch_file = str(
            batch[
                "patch_file"
            ][0]
        )


        # -------------------------------------------------------------
        # CORRECTED BLOCKER 2
        # -------------------------------------------------------------

        safe_patch_name = (
            Path(
                patch_name
            ).name
        )


        if not (
            safe_patch_name
            .lower()
            .endswith(".npz")
        ):

            safe_patch_name = (
                safe_patch_name
                + ".npz"
            )


        output_path = (
            output_dir
            / safe_patch_name
        )


        np.savez_compressed(
            output_path,

            # Phase-8 compatible names
            prediction_dem=(
                pred_dem_np
            ),
            prediction_residual=(
                pred_residual_np
            ),
            valid=(
                valid_np.astype(
                    np.uint8
                )
            ),

            # Phase-7 compatibility aliases
            pred_dem=(
                pred_dem_np
            ),
            pred_residual=(
                pred_residual_np
            ),
            valid_mask=(
                valid_np.astype(
                    np.uint8
                )
            ),

            reference_dem=(
                reference_np
            ),
            srtm_bc=(
                srtm_np
            ),
            error=(
                pred_dem_np
                - reference_np
            ).astype(
                np.float32
            ),

            model_id=np.asarray(
                MODEL_ID
            ),
            display_name=np.asarray(
                DISPLAY_NAME
            ),
            split=np.asarray(
                split_name
            ),
            roi_id=np.asarray(
                roi_id
            ),
            patch_id=np.asarray(
                patch_id
            ),
            patch_name=np.asarray(
                patch_name
            ),
            source_patch_file=np.asarray(
                source_patch_file
            ),
            checkpoint_epoch=np.asarray(
                checkpoint_epoch,
                dtype=np.int32,
            ),
            checkpoint_sha256=np.asarray(
                best_checkpoint_sha256
            ),
            source_revision_id=np.asarray(
                SOURCE_REVISION_ID
            ),
            source_sha256=np.asarray(
                CURRENT_SOURCE_SHA256
            ),
            run_config_sha256=np.asarray(
                RUN_CONFIG_SHA256
            ),
            frozen_contract_sha256=np.asarray(
                FROZEN_CONTRACT_SHA256
            ),
            dem_output_scale_m=np.asarray(
                DEM_OUTPUT_SCALE_M,
                dtype=np.float64,
            ),
            legacy_target_stats_used=np.asarray(
                False
            ),
        )


        rows.append(
            {
                "model_id": MODEL_ID,
                "display_name": (
                    DISPLAY_NAME
                ),
                "split": split_name,
                "roi_id": roi_id,
                "patch_id": patch_id,
                "patch_name": patch_name,
                "source_patch_file": (
                    source_patch_file
                ),
                "prediction_file": (
                    str(
                        output_path
                    )
                ),
                "checkpoint_epoch": (
                    checkpoint_epoch
                ),
                **statistics,
            }
        )


        pooled[
            "abs_sum"
        ] += statistics[
            "abs_sum"
        ]

        pooled[
            "squared_sum"
        ] += statistics[
            "squared_sum"
        ]

        pooled[
            "signed_sum"
        ] += statistics[
            "signed_sum"
        ]

        pooled[
            "valid_pixels"
        ] += statistics[
            "valid_pixels"
        ]

        pooled[
            "slope_abs_sum"
        ] += statistics[
            "screening_slope_abs_sum"
        ]

        pooled[
            "slope_squared_sum"
        ] += statistics[
            "screening_slope_squared_sum"
        ]

        pooled[
            "slope_signed_sum"
        ] += statistics[
            "screening_slope_signed_sum"
        ]

        pooled[
            "slope_pixels"
        ] += statistics[
            "screening_slope_pixels"
        ]


    if (
        pooled[
            "valid_pixels"
        ]
        == 0
    ):

        raise RuntimeError(
            f"{split_name} contains "
            "zero valid pixels."
        )


    pooled_result = {
        "model_id": MODEL_ID,
        "display_name": DISPLAY_NAME,
        "split": split_name,
        "patches": len(rows),
        "valid_pixels": (
            pooled[
                "valid_pixels"
            ]
        ),
        "mae": (
            pooled[
                "abs_sum"
            ]
            / pooled[
                "valid_pixels"
            ]
        ),
        "rmse": math.sqrt(
            pooled[
                "squared_sum"
            ]
            / pooled[
                "valid_pixels"
            ]
        ),
        "bias": (
            pooled[
                "signed_sum"
            ]
            / pooled[
                "valid_pixels"
            ]
        ),
        "screening_slope_pixels": (
            pooled[
                "slope_pixels"
            ]
        ),
        "screening_slope_mae_deg": (
            pooled[
                "slope_abs_sum"
            ]
            / pooled[
                "slope_pixels"
            ]
            if pooled[
                "slope_pixels"
            ] > 0
            else float("nan")
        ),
        "screening_slope_rmse_deg": (
            math.sqrt(
                pooled[
                    "slope_squared_sum"
                ]
                / pooled[
                    "slope_pixels"
                ]
            )
            if pooled[
                "slope_pixels"
            ] > 0
            else float("nan")
        ),
        "screening_slope_bias_deg": (
            pooled[
                "slope_signed_sum"
            ]
            / pooled[
                "slope_pixels"
            ]
            if pooled[
                "slope_pixels"
            ] > 0
            else float("nan")
        ),
        "checkpoint_epoch": (
            checkpoint_epoch
        ),
        "checkpoint_sha256": (
            best_checkpoint_sha256
        ),
        "dem_output_scale_m": (
            DEM_OUTPUT_SCALE_M
        ),
    }


    return (
        rows,
        pooled_result,
    )


# =============================================================================
# 36. FINAL VALIDATION AND TEST EVALUATION
# =============================================================================

test_access_started = False


try:

    val_rows, val_pooled = (
        save_split_predictions_and_metrics(
            model=model,
            dataset=val_dataset,
            split_name="val",
            device=device,
            checkpoint_epoch=(
                best_epoch
            ),
        )
    )


    if (
        len(val_rows)
        != EXPECTED_VAL_PATCHES
    ):

        raise RuntimeError(
            "Validation prediction count changed."
        )


    if (
        val_pooled[
            "valid_pixels"
        ]
        != EXPECTED_VAL_VALID_PIXELS
    ):

        raise RuntimeError(
            "Validation valid-pixel "
            "support changed."
        )


    # -------------------------------------------------------------
    # IMPORTANT:
    # first literal split_name="test" and first test_dataset assignment
    # occur only after best_checkpoint_sha256 has been frozen above.
    # -------------------------------------------------------------

    test_dataset = ProtocolAFDSRDataset(
        dataframe=split_df,
        split_name="test",
        x_mean=x_mean,
        x_std=x_std,
    )


    if (
        len(test_dataset)
        != EXPECTED_TEST_PATCHES
    ):

        raise RuntimeError(
            "Test patch count changed."
        )


    test_access_started = True


    test_rows, test_pooled = (
        save_split_predictions_and_metrics(
            model=model,
            dataset=test_dataset,
            split_name="test",
            device=device,
            checkpoint_epoch=(
                best_epoch
            ),
        )
    )


    if (
        len(test_rows)
        != EXPECTED_TEST_PATCHES
    ):

        raise RuntimeError(
            "Test prediction count changed."
        )


    if (
        test_pooled[
            "valid_pixels"
        ]
        != EXPECTED_TEST_VALID_PIXELS
    ):

        raise RuntimeError(
            "Test valid-pixel support changed."
        )


except Exception as exc:

    write_failure_state(
        status="FAILED_POST_CHECKPOINT_EVALUATION",
        exception=exc,
        training_performed=(
            not reuse_completed_run
        ),
        best_checkpoint_frozen=True,
        test_access_started=(
            test_access_started
        ),
    )

    raise


# =============================================================================
# 37. SAVE POOLED / PATCH METRICS
# =============================================================================

all_patch_df = pd.DataFrame(
    val_rows
    + test_rows
)


all_patch_df.to_csv(
    PER_PATCH_METRICS_PATH,
    index=False,
)


pooled_df = pd.DataFrame(
    [
        val_pooled,
        test_pooled,
    ]
)


pooled_df.to_csv(
    POOLED_METRICS_PATH,
    index=False,
)


# =============================================================================
# 38. PER-ROI PIXEL-POOLED METRICS
# =============================================================================

per_roi_rows = []


for (
    current_split,
    roi_id,
), group in all_patch_df.groupby(
    [
        "split",
        "roi_id",
    ],
    sort=True,
):

    valid_pixels = int(
        group[
            "valid_pixels"
        ].sum()
    )

    slope_pixels = int(
        group[
            "screening_slope_pixels"
        ].sum()
    )

    abs_sum = float(
        group[
            "abs_sum"
        ].sum()
    )

    squared_sum = float(
        group[
            "squared_sum"
        ].sum()
    )

    signed_sum = float(
        group[
            "signed_sum"
        ].sum()
    )

    slope_abs_sum = float(
        group[
            "screening_slope_abs_sum"
        ].sum()
    )

    slope_squared_sum = float(
        group[
            "screening_slope_squared_sum"
        ].sum()
    )

    slope_signed_sum = float(
        group[
            "screening_slope_signed_sum"
        ].sum()
    )


    per_roi_rows.append(
        {
            "model_id": MODEL_ID,
            "display_name": (
                DISPLAY_NAME
            ),
            "split": current_split,
            "roi_id": roi_id,
            "patches": int(
                len(group)
            ),
            "valid_pixels": (
                valid_pixels
            ),
            "mae": (
                abs_sum
                / valid_pixels
            ),
            "rmse": math.sqrt(
                squared_sum
                / valid_pixels
            ),
            "bias": (
                signed_sum
                / valid_pixels
            ),
            "screening_slope_pixels": (
                slope_pixels
            ),
            "screening_slope_mae_deg": (
                slope_abs_sum
                / slope_pixels
                if slope_pixels > 0
                else float("nan")
            ),
            "screening_slope_rmse_deg": (
                math.sqrt(
                    slope_squared_sum
                    / slope_pixels
                )
                if slope_pixels > 0
                else float("nan")
            ),
            "screening_slope_bias_deg": (
                slope_signed_sum
                / slope_pixels
                if slope_pixels > 0
                else float("nan")
            ),
        }
    )


per_roi_df = pd.DataFrame(
    per_roi_rows
)


per_roi_df.to_csv(
    PER_ROI_METRICS_PATH,
    index=False,
)


# =============================================================================
# 39. PREDICTION SHA-256 INVENTORY
# =============================================================================

prediction_inventory_rows = []


for inventory_split in [
    "val",
    "test",
]:

    output_dir = (
        PREDICTION_ROOT
        / inventory_split
    )

    for prediction_file in sorted(
        output_dir.glob(
            "*.npz"
        )
    ):

        prediction_inventory_rows.append(
            {
                "split": (
                    inventory_split
                ),
                "filename": (
                    prediction_file.name
                ),
                "path": (
                    str(
                        prediction_file
                    )
                ),
                "size_bytes": (
                    prediction_file.stat()
                    .st_size
                ),
                "sha256": (
                    sha256_file(
                        prediction_file
                    )
                ),
            }
        )


prediction_inventory_df = (
    pd.DataFrame(
        prediction_inventory_rows
    )
)


prediction_inventory_df.to_csv(
    PREDICTION_INVENTORY_PATH,
    index=False,
)


if (
    int(
        (
            prediction_inventory_df[
                "split"
            ]
            == "val"
        ).sum()
    )
    != EXPECTED_VAL_PATCHES
):

    raise RuntimeError(
        "Validation prediction inventory "
        "count changed."
    )


if (
    int(
        (
            prediction_inventory_df[
                "split"
            ]
            == "test"
        ).sum()
    )
    != EXPECTED_TEST_PATCHES
):

    raise RuntimeError(
        "Test prediction inventory "
        "count changed."
    )


# =============================================================================
# 40. FINAL INFERENCE EFFICIENCY — VALIDATION PATCH
# =============================================================================

# Deliberately use validation data here rather than re-opening a test patch.

efficiency_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)


efficiency_batch = next(
    iter(
        efficiency_loader
    )
)


efficiency_rgb = (
    efficiency_batch[
        "rgb"
    ]
    .to(
        device,
        non_blocking=True,
    )
)


efficiency_dem = (
    efficiency_batch[
        "base_dem_norm"
    ]
    .to(
        device,
        non_blocking=True,
    )
)


model.eval()


WARMUP_ITERATIONS = 20

TIMED_ITERATIONS = 100


if device.type == "cuda":

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


    with torch.inference_mode():

        for _ in range(
            WARMUP_ITERATIONS
        ):

            _ = model(
                efficiency_rgb,
                efficiency_dem,
            )


    torch.cuda.synchronize()


    baseline_allocated_bytes = int(
        torch.cuda.memory_allocated(
            device
        )
    )


    torch.cuda.reset_peak_memory_stats(
        device
    )


    elapsed_ms = []


    with torch.inference_mode():

        for _ in range(
            TIMED_ITERATIONS
        ):

            start_event = (
                torch.cuda.Event(
                    enable_timing=True
                )
            )

            end_event = (
                torch.cuda.Event(
                    enable_timing=True
                )
            )

            start_event.record()

            _ = model(
                efficiency_rgb,
                efficiency_dem,
            )

            end_event.record()

            torch.cuda.synchronize()

            elapsed_ms.append(
                float(
                    start_event.elapsed_time(
                        end_event
                    )
                )
            )


    peak_total_bytes = int(
        torch.cuda.max_memory_allocated(
            device
        )
    )


    peak_incremental_bytes = max(
        0,
        peak_total_bytes
        - baseline_allocated_bytes,
    )


else:

    baseline_allocated_bytes = None

    peak_total_bytes = None

    peak_incremental_bytes = None

    elapsed_ms = []


    with torch.inference_mode():

        for _ in range(
            WARMUP_ITERATIONS
        ):

            _ = model(
                efficiency_rgb,
                efficiency_dem,
            )


        for _ in range(
            TIMED_ITERATIONS
        ):

            start_time = (
                time.perf_counter()
            )

            _ = model(
                efficiency_rgb,
                efficiency_dem,
            )

            elapsed_ms.append(
                (
                    time.perf_counter()
                    - start_time
                )
                * 1000.0
            )


efficiency = {
    "scope": (
        "FINAL_ACTUAL_VALIDATION_PATCH_INFERENCE"
    ),
    "device": str(
        device
    ),
    "gpu": (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else None
    ),
    "batch_size": 1,
    "patch_size": PATCH_SIZE,
    "warmup_iterations": (
        WARMUP_ITERATIONS
    ),
    "timed_iterations": (
        TIMED_ITERATIONS
    ),
    "latency_mean_ms_per_patch": float(
        np.mean(
            elapsed_ms
        )
    ),
    "latency_std_ms_per_patch": float(
        np.std(
            elapsed_ms
        )
    ),
    "latency_median_ms_per_patch": float(
        np.median(
            elapsed_ms
        )
    ),
    "latency_p95_ms_per_patch": float(
        np.percentile(
            elapsed_ms,
            95,
        )
    ),
    "baseline_gpu_allocated_bytes": (
        baseline_allocated_bytes
    ),
    "peak_gpu_memory_total_bytes": (
        peak_total_bytes
    ),
    "peak_gpu_memory_total_mib": (
        peak_total_bytes
        / (1024 ** 2)
        if peak_total_bytes
        is not None
        else None
    ),
    "peak_gpu_memory_incremental_bytes": (
        peak_incremental_bytes
    ),
    "peak_gpu_memory_incremental_mib": (
        peak_incremental_bytes
        / (1024 ** 2)
        if peak_incremental_bytes
        is not None
        else None
    ),
    "parameter_count_total": (
        total_parameter_count
    ),
    "parameter_count_optimized": (
        optimized_parameter_count
    ),
    "precision": (
        "float32 inference"
    ),
}


write_json(
    EFFICIENCY_PATH,
    efficiency,
)


# =============================================================================
# 41. COMPLETION HARD GATES
# =============================================================================

validation_prediction_files = sorted(
    (
        PREDICTION_ROOT
        / "val"
    ).glob(
        "*.npz"
    )
)


test_prediction_files = sorted(
    (
        PREDICTION_ROOT
        / "test"
    ).glob(
        "*.npz"
    )
)


gradient_gate_payload = (
    read_json(
        EARLY_GRADIENT_GATE_PATH
    )
    if EARLY_GRADIENT_GATE_PATH.exists()
    else {}
)


hard_gates = {
    "phase9B1_manifest_sha_gate": (
        phase9b1_manifest_sha256
        == EXPECTED_PHASE9B1_MANIFEST_SHA256
    ),
    "phase9B1_model_contract_sha_gate": (
        model_contract_sha256
        == EXPECTED_PHASE9B1_MODEL_CONTRACT_SHA256
    ),
    "identity_checkpoint_sha_gate": (
        initial_checkpoint_sha256
        == EXPECTED_INITIAL_CHECKPOINT_SHA256
    ),
    "adapted_source_sha_gate": (
        adapted_source_sha256
        == EXPECTED_ADAPTED_SOURCE_SHA256
    ),
    "phase9B2A_v2_acceptance_gate": (
        acceptance.get(
            "status"
        )
        == "COMPLETED_PASSED"
        and acceptance.get(
            "phase9B2_training_authorized"
        )
        is True
    ),
    "approved_source_sha_gate": (
        acceptance.get(
            "approved_source_sha256"
        )
        == CURRENT_SOURCE_SHA256
    ),
    "split_hash_gate": (
        split_sha256
        == EXPECTED_SPLIT_SHA256
    ),
    "split_counts_gate": (
        split_counts
        == EXPECTED_SPLIT_COUNTS
    ),
    "parameter_count_gate": (
        total_parameter_count
        == EXPECTED_TOTAL_PARAMETERS
    ),
    "optimized_parameter_count_gate": (
        optimized_parameter_count
        == EXPECTED_OPTIMIZED_PARAMETERS
    ),
    "source_disconnected_parameters_frozen_gate": all(
        not dict(
            model.named_parameters()
        )[
            name
        ].requires_grad
        for name in (
            KNOWN_SOURCE_DISCONNECTED_PARAMETERS
        )
    ),
    "correct_residual_scale_gate": (
        DEM_OUTPUT_SCALE_M
        == float(
            x_std[0]
        )
    ),
    "preflight_dem_semantic_gate": (
        preflight_dem_semantic_max_error_m
        <= 1e-3
    ),
    "preflight_residual_semantic_gate": (
        preflight_residual_semantic_max_error_m
        <= 1e-3
    ),
    "gradient_emergence_gate": (
        gradient_gate_payload.get(
            "passed"
        )
        is True
    ),
    "validation_only_selection_gate": (
        best_checkpoint.get(
            "test_metrics_used_for_selection"
        )
        is False
    ),
    "validation_prediction_count_gate": (
        len(
            validation_prediction_files
        )
        == EXPECTED_VAL_PATCHES
    ),
    "test_prediction_count_gate": (
        len(
            test_prediction_files
        )
        == EXPECTED_TEST_PATCHES
    ),
    "validation_support_gate": (
        val_pooled[
            "valid_pixels"
        ]
        == EXPECTED_VAL_VALID_PIXELS
    ),
    "test_support_gate": (
        test_pooled[
            "valid_pixels"
        ]
        == EXPECTED_TEST_VALID_PIXELS
    ),
    "finite_validation_metrics_gate": bool(
        np.isfinite(
            [
                val_pooled["mae"],
                val_pooled["rmse"],
                val_pooled["bias"],
            ]
        ).all()
    ),
    "finite_test_metrics_gate": bool(
        np.isfinite(
            [
                test_pooled["mae"],
                test_pooled["rmse"],
                test_pooled["bias"],
            ]
        ).all()
    ),
    "test_tuning_false_gate": True,
    "pretrained_weights_false_gate": True,
    "hydrology_deferred_gate": True,
}


fatal_pass = all(
    bool(value)
    for value in (
        hard_gates.values()
    )
)


status = (
    "COMPLETED"
    if fatal_pass
    else "FAILED_HARD_GATE"
)


# =============================================================================
# 42. RUN SUMMARY
# =============================================================================

run_summary = {
    "phase": PHASE,
    "corrected_version": (
        CORRECTED_VERSION
    ),
    "source_revision_id": (
        SOURCE_REVISION_ID
    ),
    "source_sha256": (
        CURRENT_SOURCE_SHA256
    ),
    "status": status,
    "completed_at_utc": utc_now(),
    "training_performed_this_execution": (
        not reuse_completed_run
    ),
    "reused_completed_run": (
        reuse_completed_run
    ),
    "training_wall_seconds_this_execution": (
        training_wall_seconds
    ),
    "best_epoch": best_epoch,
    "stopped_epoch": stopped_epoch,
    "validation_metrics": (
        val_pooled
    ),
    "test_metrics": (
        test_pooled
    ),
    "efficiency": efficiency,
    "total_parameter_count": (
        total_parameter_count
    ),
    "optimized_parameter_count": (
        optimized_parameter_count
    ),
    "dem_output_scale_m": (
        DEM_OUTPUT_SCALE_M
    ),
    "preflight_dem_semantic_max_error_m": (
        preflight_dem_semantic_max_error_m
    ),
    "preflight_residual_semantic_max_error_m": (
        preflight_residual_semantic_max_error_m
    ),
    "best_checkpoint_sha256": (
        best_checkpoint_sha256
    ),
    "best_model_state_sha256": (
        best_model_state_sha256
    ),
    "run_config_sha256": (
        RUN_CONFIG_SHA256
    ),
    "frozen_contract_sha256": (
        FROZEN_CONTRACT_SHA256
    ),
}


write_json(
    RUN_SUMMARY_PATH,
    run_summary,
)


# =============================================================================
# 43. HUMAN-READABLE SUMMARY
# =============================================================================

summary_lines = [
    (
        "TRACK-1 PHASE-9B.2 CORRECTED V2 "
        "— FDSR-DEM COMPLETION SUMMARY"
    ),
    "=" * 100,
    f"Status: {status}",
    f"Completed UTC: {utc_now()}",
    "",
    f"Source: {CURRENT_SOURCE_PATH}",
    f"Source SHA-256: {CURRENT_SOURCE_SHA256}",
    f"Source revision: {SOURCE_REVISION_ID}",
    f"Frozen contract SHA-256: {FROZEN_CONTRACT_SHA256}",
    "",
    f"Best epoch: {best_epoch}",
    f"Stopped epoch: {stopped_epoch}",
    "",
    f"Total parameters: {total_parameter_count:,}",
    f"Optimized parameters: {optimized_parameter_count:,}",
    "",
    (
        "Physical residual mapping: "
        "residual_m = network_residual * x_std[0]"
    ),
    (
        f"DEM output scale: "
        f"{DEM_OUTPUT_SCALE_M:.9f} m/network-unit"
    ),
    "",
    (
        f"Validation patches: "
        f"{len(val_rows)}"
    ),
    (
        f"Validation pixels: "
        f"{val_pooled['valid_pixels']:,}"
    ),
    (
        f"Validation MAE: "
        f"{val_pooled['mae']:.6f} m"
    ),
    (
        f"Validation RMSE: "
        f"{val_pooled['rmse']:.6f} m"
    ),
    (
        f"Validation bias: "
        f"{val_pooled['bias']:.6f} m"
    ),
    "",
    (
        f"Test patches: "
        f"{len(test_rows)}"
    ),
    (
        f"Test pixels: "
        f"{test_pooled['valid_pixels']:,}"
    ),
    (
        f"Test MAE: "
        f"{test_pooled['mae']:.6f} m"
    ),
    (
        f"Test RMSE: "
        f"{test_pooled['rmse']:.6f} m"
    ),
    (
        f"Test bias: "
        f"{test_pooled['bias']:.6f} m"
    ),
    (
        f"Screening slope RMSE: "
        f"{test_pooled['screening_slope_rmse_deg']:.6f} degrees"
    ),
    "",
    (
        f"Inference latency: "
        f"{efficiency['latency_mean_ms_per_patch']:.3f} ms/patch"
    ),
    "",
    "Test-set tuning: False",
    "Pretrained weights: False",
    "Hydrology evaluation performed: False",
    (
        "Hydrology status: "
        "deferred to frozen Phase-7D evaluator"
    ),
]


SUMMARY_REPORT_PATH.write_text(
    "\n".join(
        summary_lines
    )
    + "\n",
    encoding="utf-8",
)


# =============================================================================
# 44. COMPLETION MANIFEST
# =============================================================================

output_files = [
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
    RUN_CONFIG_PATH,
    TRAINING_HISTORY_PATH,
    EARLY_GRADIENT_GATE_PATH,
    PER_PATCH_METRICS_PATH,
    PER_ROI_METRICS_PATH,
    POOLED_METRICS_PATH,
    EFFICIENCY_PATH,
    PREDICTION_INVENTORY_PATH,
    RUN_SUMMARY_PATH,
    SUMMARY_REPORT_PATH,
]


completion_manifest = {
    "phase": PHASE,
    "corrected_version": (
        CORRECTED_VERSION
    ),
    "source_revision_id": (
        SOURCE_REVISION_ID
    ),
    "source_path": (
        str(
            CURRENT_SOURCE_PATH
        )
    ),
    "source_sha256": (
        CURRENT_SOURCE_SHA256
    ),
    "status": status,
    "completed_at_utc": utc_now(),
    "training_performed_this_execution": (
        not reuse_completed_run
    ),
    "reused_completed_run": (
        reuse_completed_run
    ),
    "test_patch_tensors_accessed_before_checkpoint_freeze": False,
    "test_metrics_used_for_checkpoint_selection": False,
    "pretrained_weights_used": False,
    "hydrology_evaluation_performed": False,
    "frozen_protocol": {
        "split_path": (
            str(
                SPLIT_PATH
            )
        ),
        "split_sha256": (
            split_sha256
        ),
        "split_counts": (
            split_counts
        ),
        "normalization_path": (
            str(
                NORM_STATS_PATH
            )
        ),
        "normalization_sha256": (
            normalization_sha256
        ),
        "validation_valid_pixels": (
            val_pooled[
                "valid_pixels"
            ]
        ),
        "test_valid_pixels": (
            test_pooled[
                "valid_pixels"
            ]
        ),
        "validity_rule": (
            "stored valid AND finite "
            "in all ten stored x channels"
        ),
    },
    "model": {
        "model_id": MODEL_ID,
        "display_name": DISPLAY_NAME,
        "classification": (
            "OFFICIAL_CODE_DERIVED_"
            "TARGET_GRID_PROTOCOL_A1_ADAPTATION"
        ),
        "input_modalities": (
            "srtm_bc + NAIP RGB"
        ),
        "total_parameters": (
            total_parameter_count
        ),
        "optimized_parameters": (
            optimized_parameter_count
        ),
        "frozen_source_parameters": (
            sorted(
                KNOWN_SOURCE_DISCONNECTED_PARAMETERS
            )
        ),
        "adapted_source_sha256": (
            adapted_source_sha256
        ),
        "initial_checkpoint_sha256": (
            initial_checkpoint_sha256
        ),
        "best_checkpoint_sha256": (
            best_checkpoint_sha256
        ),
        "best_model_state_sha256": (
            best_model_state_sha256
        ),
    },
    "residual_parameterization": {
        "network_coordinate": (
            "normalized DEM coordinate"
        ),
        "physical_formula": (
            "residual_m = network_residual * x_std[0]"
        ),
        "dem_output_scale_m": (
            DEM_OUTPUT_SCALE_M
        ),
        "legacy_target_stats_used_for_model_output": False,
        "identity_zero_head_preserved": True,
    },
    "optimization": {
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": (
            LEARNING_RATE
        ),
        "weight_decay": (
            WEIGHT_DECAY
        ),
        "scheduler": (
            "CosineAnnealingLR"
        ),
        "eta_min": ETA_MIN,
        "loss": LOSS_NAME,
        "slope_loss_weight": (
            SLOPE_LOSS_WEIGHT
        ),
        "mixed_precision": use_amp,
        "gradient_clip_norm": (
            GRADIENT_CLIP_NORM
        ),
        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),
        "checkpoint_rule": (
            "lowest pooled validation elevation MAE"
        ),
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
    },
    "metrics": {
        "validation": val_pooled,
        "test": test_pooled,
        "efficiency": efficiency,
    },
    "prediction_inventory": {
        "validation_files": (
            len(
                validation_prediction_files
            )
        ),
        "test_files": (
            len(
                test_prediction_files
            )
        ),
        "inventory_csv": (
            str(
                PREDICTION_INVENTORY_PATH
            )
        ),
        "validation_directory": (
            str(
                PREDICTION_ROOT
                / "val"
            )
        ),
        "test_directory": (
            str(
                PREDICTION_ROOT
                / "test"
            )
        ),
    },
    "hard_gates": (
        hard_gates
    ),
    "fatal_gate_pass": (
        fatal_pass
    ),
    "frozen_contract_sha256": (
        FROZEN_CONTRACT_SHA256
    ),
    "run_config_sha256": (
        RUN_CONFIG_SHA256
    ),
    "outputs": {
        "best_checkpoint": (
            str(
                BEST_CHECKPOINT_PATH
            )
        ),
        "last_checkpoint": (
            str(
                LAST_CHECKPOINT_PATH
            )
        ),
        "run_config": (
            str(
                RUN_CONFIG_PATH
            )
        ),
        "training_history": (
            str(
                TRAINING_HISTORY_PATH
            )
        ),
        "early_gradient_gate": (
            str(
                EARLY_GRADIENT_GATE_PATH
            )
        ),
        "validation_predictions": (
            str(
                PREDICTION_ROOT
                / "val"
            )
        ),
        "test_predictions": (
            str(
                PREDICTION_ROOT
                / "test"
            )
        ),
        "prediction_inventory": (
            str(
                PREDICTION_INVENTORY_PATH
            )
        ),
        "per_patch_metrics": (
            str(
                PER_PATCH_METRICS_PATH
            )
        ),
        "per_roi_metrics": (
            str(
                PER_ROI_METRICS_PATH
            )
        ),
        "pooled_metrics": (
            str(
                POOLED_METRICS_PATH
            )
        ),
        "efficiency": (
            str(
                EFFICIENCY_PATH
            )
        ),
        "run_summary": (
            str(
                RUN_SUMMARY_PATH
            )
        ),
        "summary_report": (
            str(
                SUMMARY_REPORT_PATH
            )
        ),
    },
    "output_sha256": {
        str(path): sha256_file(
            path
        )
        for path in output_files
        if (
            path.exists()
            and path.is_file()
        )
    },
    "recommended_next_phase": (
        (
            "Phase-9B.3 — FDSR-DEM Frozen "
            "Terrain and Hydrological Evaluation"
        )
        if status
        == "COMPLETED"
        else (
            "Resolve Phase-9B.2 "
            "Corrected-V2 hard-gate failures"
        )
    ),
}


write_json(
    COMPLETION_MANIFEST_PATH,
    completion_manifest,
)


completion_manifest_sha256 = (
    sha256_file(
        COMPLETION_MANIFEST_PATH
    )
)


# =============================================================================
# 45. FINAL REPORT
# =============================================================================

print()
print("=" * 124)
print(
    "PHASE-9B.2 CORRECTED V2 — FDSR-DEM"
)
print("=" * 124)

print(
    "Status                    :",
    status,
)

print(
    "Source SHA-256            :",
    CURRENT_SOURCE_SHA256,
)

print(
    "Frozen contract SHA       :",
    FROZEN_CONTRACT_SHA256,
)

print(
    "Total parameters          :",
    f"{total_parameter_count:,}",
)

print(
    "Optimized parameters      :",
    f"{optimized_parameter_count:,}",
)

print(
    "Residual physical scale   :",
    f"x_std[0] = {DEM_OUTPUT_SCALE_M:.9f} m",
)

print(
    "Best epoch                :",
    best_epoch,
)

print(
    "Stopped epoch             :",
    stopped_epoch,
)

print(
    "Validation patches        :",
    f"{len(val_rows)} / {EXPECTED_VAL_PATCHES}",
)

print(
    "Validation valid pixels   :",
    (
        f"{val_pooled['valid_pixels']:,} / "
        f"{EXPECTED_VAL_VALID_PIXELS:,}"
    ),
)

print(
    "Validation MAE            :",
    f"{val_pooled['mae']:.6f} m",
)

print(
    "Validation RMSE           :",
    f"{val_pooled['rmse']:.6f} m",
)

print(
    "Validation bias           :",
    f"{val_pooled['bias']:.6f} m",
)

print(
    "Test patches              :",
    f"{len(test_rows)} / {EXPECTED_TEST_PATCHES}",
)

print(
    "Test valid pixels         :",
    (
        f"{test_pooled['valid_pixels']:,} / "
        f"{EXPECTED_TEST_VALID_PIXELS:,}"
    ),
)

print(
    "Test MAE                  :",
    f"{test_pooled['mae']:.6f} m",
)

print(
    "Test RMSE                 :",
    f"{test_pooled['rmse']:.6f} m",
)

print(
    "Test bias                 :",
    f"{test_pooled['bias']:.6f} m",
)

print(
    "Test-set tuning           : NO"
)

print(
    "Pretrained weights        : NO"
)

print(
    "Hydrology                 : DEFERRED TO PHASE-7D"
)

print(
    "Completion manifest       :",
    COMPLETION_MANIFEST_PATH,
)

print(
    "Manifest SHA-256          :",
    completion_manifest_sha256,
)

print("=" * 124)


if status != "COMPLETED":

    failed_gates = [
        name
        for name, passed
        in hard_gates.items()
        if not bool(
            passed
        )
    ]

    raise RuntimeError(
        "Phase-9B.2 Corrected V2 "
        "failed hard gates:\n - "
        + "\n - ".join(
            failed_gates
        )
    )


print()
print(
    "All Phase-9B.2 Corrected-V2 "
    "hard gates passed."
)

print()
print(
    "NEXT:"
)

print(
    "Phase-9B.3 — FDSR-DEM Frozen "
    "Terrain and Hydrological Evaluation"
)
