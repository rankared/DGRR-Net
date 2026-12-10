# ============================================================
# GDEMSR Track-1
# Phase-9C.2B — DCTNet Protocol-A1 training
# CORRECTED V4
#
# FINAL PRE-TRAINING CONTRACT
# ------------------------------------------------------------
# Scientific task:
#   Target-grid residual DEM refinement under coarse-resolution
#   information constraints.
#
# Model inputs:
#   DEM : standalone srtm_bc
#   RGB : packed x[4:7] = NAIP R/G/B only
#
# Model output:
#   Z_hat = Z_SRTM_BC + r_hat
#
# Frozen Protocol-A1 split:
#   train      = 107
#   buffer     = 54   [NEVER OPENED]
#   validation = 27
#   test       = 25   [NEVER OPENED]
#
# Canonical scientific identity:
#   source_patch_file
#   (mapped from frozen split field patch_file)
#
# Auxiliary row-lineage key:
#   (roi_id, patch_id)
#
# Frozen elevation support:
#   stored valid mask AND finite across ALL 10 stored x channels
#
# Validation support:
#   raw valid                  = 1,765,421
#   finite-x exclusions        =       777
#   frozen evaluation support  = 1,764,644
#
# Optimization:
#   Adam(lr=1e-3, weight_decay=0)
#   batch size = 8
#   200 epochs
#   masked normalized signed-residual MSE
#   grad clip = 1.0
#   StepLR(step_size=100, gamma=0.5)
#   FP32 only
#
# Checkpoint selection:
#   MINIMUM POOLED VALIDATION ELEVATION MAE
#
# Governance:
#   no test tuning
#   no test tensor access
#   no buffer tensor access
#   no pretrained weights
#   no early stopping
#   no prediction clipping
#   failed/interrupted runs preserved
#   Phase-9B immutable
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import csv
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import traceback

import numpy as np
from scipy.ndimage import distance_transform_edt

import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 0. Paths and frozen constants
# ============================================================

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/GDEMSR/DEM_SR_Track1"
)

PHASE9_ROOT = (
    PROJECT_ROOT
    / "phase9_sota_dem_optical_benchmark"
)

PHASE9C_ROOT = (
    PHASE9_ROOT
    / "phase9C_dctnet_dem"
)

MANIFEST_ROOT = (
    PHASE9_ROOT
    / "manifests"
)

SOURCE_ROOT = (
    PHASE9C_ROOT
    / "source"
)

ADAPTED_SOURCE = (
    SOURCE_ROOT
    / "dctnet_dem_protocolA1.py"
)

IDENTITY_CKPT = (
    PHASE9C_ROOT
    / "models"
    / "phase9C1_identity_init"
    / "dctnet_protocolA1_identity_init.pt"
)

PHASE9C1_COMPLETION = (
    MANIFEST_ROOT
    / "phase9C1_completion_manifest.json"
)

LEGACY_TRAINING_CONTRACT = (
    MANIFEST_ROOT
    / "phase9C2_training_contract.json"
)

TRAINING_CONTRACT = (
    MANIFEST_ROOT
    / "phase9C2_training_contract_v2.json"
)

CONTRACT_CORRECTION_MANIFEST = (
    MANIFEST_ROOT
    / "phase9C2_training_contract_correction_manifest.json"
)

SPLIT_FILE = (
    PROJECT_ROOT
    / "phase8_standard_baseline_benchmark"
    / "frozen_inputs"
    / "protocol_a_split.csv"
)

# V4 outputs are isolated from all earlier pre-training attempts.
MODEL_DIR = (
    PHASE9C_ROOT
    / "models"
    / "phase9C2_training_v4"
)

RUN_ROOT = (
    PHASE9C_ROOT
    / "phase9C2_training_elevation_v4"
)

REPORT_DIR = (
    RUN_ROOT
    / "reports"
)

LOG_DIR = (
    RUN_ROOT
    / "logs"
)

for p in [
    MODEL_DIR,
    RUN_ROOT,
    REPORT_DIR,
    LOG_DIR,
    MANIFEST_ROOT,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )

BEST_MODEL = (
    MODEL_DIR
    / "best_model.pt"
)

LAST_CHECKPOINT = (
    MODEL_DIR
    / "last_checkpoint.pt"
)

HISTORY_CSV = (
    LOG_DIR
    / "phase9C2B_training_history_v4.csv"
)

DATA_AUDIT_JSON = (
    REPORT_DIR
    / "phase9C2B_train_validation_data_audit_v4.json"
)

INTERRUPTION_JSON = (
    REPORT_DIR
    / "phase9C2B_interruption_report_v4.json"
)

TRAINING_REPORT = (
    REPORT_DIR
    / "phase9C2B_training_completion_report_v4.json"
)

COMPLETION_MANIFEST = (
    MANIFEST_ROOT
    / "phase9C2B_training_completion_manifest_v4.json"
)

EXPECTED = {
    "phase9C1_completion":
        "a2ede0a82ee657b733acf5d2a02c34e306b8fa2e555af9eb5e120875a94ea816",

    "adapted_source":
        "f7b8e907e7c2b319c38d9291efef287efc40f5324ba02f26ba75902514c5a30f",

    "identity_checkpoint":
        "a16067eeae1b29eeecd67c5631e77f3cd6bde98d4a456120af847ce5e753fa6e",

    "source_closure":
        "4ccb2c9741511020d8890bba554e05f9e1414788dea27dda4717711aff8b4536",

    "legacy_training_contract":
        "2d42307d083d28527d34086320ad8a901b4435a4b53c0baeb95e83eb3c8903d7",

    "split":
        "7bcb1b3433c8edb5b3d18ebe555ccdead684810cc18f22c7ba84adc7f55a8d91",
}

EXPECTED_SPLIT_COUNTS = {
    "train": 107,
    "buffer": 54,
    "validation": 27,
    "test": 25,
}

EXPECTED_VALIDATION_RAW_VALID = 1_765_421
EXPECTED_VALIDATION_FINITE_X_EXCLUSIONS = 777
EXPECTED_VALIDATION_SUPPORT = 1_764_644

PATCH_SIZE = 256

BATCH_SIZE = 8
NUM_EPOCHS = 200

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

GRAD_CLIP = 1.0

STEP_SIZE = 100
GAMMA = 0.5

TRAIN_SEED = 20260824

DEVICE = torch.device("cuda")

PHASE5_X_CHANNELS = [
    "srtm_bc",
    "dzdx",
    "dzdy",
    "laplacian",
    "naip_R",
    "naip_G",
    "naip_B",
    "naip_NIR",
    "ndwi_like",
    "ndvi_like",
]

RGB_PACKED_INDICES = [4, 5, 6]


# ============================================================
# 1. Utilities
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(
            "PHASE-9C.2B V4 GATE FAILED: "
            + message
        )


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def atomic_json_save(obj, path):
    path = Path(path)
    tmp = path.with_name(
        path.name + ".tmp"
    )

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        tmp,
        path,
    )


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(
        path.name + ".tmp"
    )

    torch.save(
        obj,
        tmp,
    )

    os.replace(
        tmp,
        path,
    )


def normalize_split_label(value):
    value = str(
        value
    ).strip().lower()

    mapping = {
        "train": "train",
        "training": "train",

        "buffer": "buffer",
        "unused_buffer": "buffer",
        "buffer_unused": "buffer",
        "unused-buffer": "buffer",

        "val": "validation",
        "valid": "validation",
        "validation": "validation",

        "test": "test",
        "testing": "test",
    }

    return mapping.get(
        value
    )


# ============================================================
# 2. Runtime and immutable Phase-9C.1 gates
# ============================================================

require(
    torch.cuda.is_available(),
    "CUDA is unavailable."
)

print(
    "Torch :",
    torch.__version__,
)

print(
    "GPU   :",
    torch.cuda.get_device_name(0),
)

torch.set_float32_matmul_precision(
    "highest"
)

require(
    PHASE9C1_COMPLETION.is_file(),
    "Phase-9C.1 completion manifest missing."
)

require(
    ADAPTED_SOURCE.is_file(),
    "Frozen adapted source missing."
)

require(
    IDENTITY_CKPT.is_file(),
    "Frozen identity checkpoint missing."
)

require(
    LEGACY_TRAINING_CONTRACT.is_file(),
    "Original Phase-9C.2A training contract missing."
)

require(
    SPLIT_FILE.is_file(),
    "Frozen Protocol-A1 split missing."
)

require(
    sha256_file(
        PHASE9C1_COMPLETION
    )
    == EXPECTED[
        "phase9C1_completion"
    ],
    "Phase-9C.1 completion SHA changed."
)

require(
    sha256_file(
        ADAPTED_SOURCE
    )
    == EXPECTED[
        "adapted_source"
    ],
    "Adapted-source SHA changed."
)

require(
    sha256_file(
        IDENTITY_CKPT
    )
    == EXPECTED[
        "identity_checkpoint"
    ],
    "Identity-checkpoint SHA changed."
)

require(
    sha256_file(
        LEGACY_TRAINING_CONTRACT
    )
    == EXPECTED[
        "legacy_training_contract"
    ],
    "Original Phase-9C.2A contract SHA changed."
)

require(
    sha256_file(
        SPLIT_FILE
    )
    == EXPECTED[
        "split"
    ],
    "Frozen Protocol-A1 split SHA changed."
)

c1 = json.loads(
    PHASE9C1_COMPLETION.read_text(
        encoding="utf-8"
    )
)

require(
    c1["status"]
    == "COMPLETED_PASSED",
    "Phase-9C.1 is not formally passed."
)

require(
    c1["source_closure_sha256"]
    == EXPECTED[
        "source_closure"
    ],
    "Source-closure SHA changed."
)


# ============================================================
# 3. Kornia compatibility runtime
# ============================================================

try:
    import kornia

except ImportError:
    print(
        "Installing audited Kornia "
        "compatibility runtime 0.7.3 ..."
    )

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "kornia==0.7.3",
        ]
    )

    importlib.invalidate_caches()
    import kornia

require(
    getattr(
        kornia,
        "__version__",
        None,
    )
    == "0.7.3",
    (
        "Expected Kornia 0.7.3; "
        f"found {getattr(kornia, '__version__', 'unknown')}."
    )
)

print(
    "Kornia:",
    kornia.__version__,
)


# ============================================================
# 4. Correct Phase-9C.2A training contract BEFORE training
#
# Original contract is preserved unchanged.
# ============================================================

legacy_contract = json.loads(
    LEGACY_TRAINING_CONTRACT.read_text(
        encoding="utf-8"
    )
)

corrected_contract = json.loads(
    json.dumps(
        legacy_contract
    )
)

corrected_contract[
    "contract_revision"
] = {
    "revision": 2,
    "status":
        "CORRECTED_BEFORE_TRAINING",
    "supersedes_sha256":
        EXPECTED[
            "legacy_training_contract"
        ],
    "reasons": [
        (
            "Checkpoint selection corrected "
            "from validation RMSE to validation MAE"
        ),
        (
            "Frozen support explicitly locked to "
            "stored valid AND finite(all 10 packed x channels)"
        ),
        (
            "Scientific identity explicitly locked "
            "to source_patch_file"
        ),
    ],
}

corrected_contract[
    "frozen_split"
][
    "scientific_identity"
] = "source_patch_file"

corrected_contract[
    "checkpoint_selection"
][
    "criterion"
] = (
    "lowest pooled validation elevation MAE"
)

corrected_contract[
    "frozen_support"
] = {
    "definition":
        (
            "stored valid mask AND finite "
            "across all 10 packed x channels"
        ),

    "validation_raw_valid_pixels":
        EXPECTED_VALIDATION_RAW_VALID,

    "validation_finite_x_exclusions":
        EXPECTED_VALIDATION_FINITE_X_EXCLUSIONS,

    "validation_valid_pixels":
        EXPECTED_VALIDATION_SUPPORT,

    "support_may_shrink_during_training":
        False,
}

if TRAINING_CONTRACT.exists():
    existing = json.loads(
        TRAINING_CONTRACT.read_text(
            encoding="utf-8"
        )
    )

    require(
        existing
        == corrected_contract,
        (
            "Existing corrected training contract differs. "
            "Do not overwrite it."
        )
    )

else:
    TRAINING_CONTRACT.write_text(
        json.dumps(
            corrected_contract,
            indent=2,
        ),
        encoding="utf-8",
    )

TRAINING_CONTRACT_SHA = (
    sha256_file(
        TRAINING_CONTRACT
    )
)

contract_correction = {
    "phase":
        "Phase-9C.2A-contract-correction",

    "method":
        "DCTNet",

    "protocol":
        "Protocol-A1",

    "status":
        "COMPLETED_BEFORE_TRAINING",

    "legacy_contract":
        str(
            LEGACY_TRAINING_CONTRACT
        ),

    "legacy_contract_sha256":
        EXPECTED[
            "legacy_training_contract"
        ],

    "corrected_contract":
        str(
            TRAINING_CONTRACT
        ),

    "corrected_contract_sha256":
        TRAINING_CONTRACT_SHA,

    "scientific_training_started_before_correction":
        False,

    "buffer_tensors_opened":
        False,

    "test_tensors_opened":
        False,

    "checkpoint_selection":
        (
            "minimum pooled validation "
            "elevation MAE"
        ),

    "scientific_identity":
        "source_patch_file",

    "frozen_support":
        (
            "stored valid AND finite across "
            "all 10 packed x channels"
        ),
}

if CONTRACT_CORRECTION_MANIFEST.exists():
    existing = json.loads(
        CONTRACT_CORRECTION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    require(
        existing
        == contract_correction,
        (
            "Existing contract-correction "
            "manifest differs."
        )
    )

else:
    atomic_json_save(
        contract_correction,
        CONTRACT_CORRECTION_MANIFEST,
    )

contract = corrected_contract

require(
    contract[
        "optimization"
    ][
        "epochs"
    ]
    == NUM_EPOCHS,
    "Epoch contract changed."
)

require(
    contract[
        "optimization"
    ][
        "batch_size"
    ]
    == BATCH_SIZE,
    "Batch-size contract changed."
)

require(
    contract[
        "checkpoint_selection"
    ][
        "criterion"
    ]
    == (
        "lowest pooled validation "
        "elevation MAE"
    ),
    "Checkpoint selection is not validation MAE."
)

require(
    contract[
        "checkpoint_selection"
    ][
        "early_stopping"
    ]
    is False,
    "Early stopping unexpectedly enabled."
)

require(
    contract[
        "frozen_split"
    ][
        "scientific_identity"
    ]
    == "source_patch_file",
    "Scientific identity is not source_patch_file."
)

require(
    contract[
        "evaluation"
    ][
        "test_access_before_checkpoint_freeze"
    ]
    is False,
    "Contract permits early test access."
)

print()
print(
    "Corrected Phase-9C.2 training contract:"
)
print(
    " ",
    TRAINING_CONTRACT,
)
print(
    " SHA256:",
    TRAINING_CONTRACT_SHA,
)
print(
    " Selection: minimum pooled validation elevation MAE"
)
print(
    " Scientific identity: source_patch_file"
)
print(
    " Frozen support: stored valid & finite(all 10 x channels)"
)


# ============================================================
# 5. Prevent overwrite of a completed V4 experiment
# ============================================================

if COMPLETION_MANIFEST.exists():
    existing = json.loads(
        COMPLETION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        existing.get("status")
        == "COMPLETED_PASSED"
    ):
        raise RuntimeError(
            "Phase-9C.2B V4 is already formally completed. "
            "Do not overwrite it."
        )


# ============================================================
# 6. Parse exact frozen split metadata
# ============================================================

print()
print(
    "Frozen split:"
)
print(
    " ",
    SPLIT_FILE,
)
print(
    " SHA256:",
    sha256_file(
        SPLIT_FILE
    ),
)

with open(
    SPLIT_FILE,
    "r",
    newline="",
    encoding="utf-8-sig",
) as f:
    reader = csv.DictReader(
        f
    )

    require(
        reader.fieldnames
        is not None,
        "Frozen split has no header."
    )

    fieldnames = list(
        reader.fieldnames
    )

    rows = list(
        reader
    )

print()
print(
    "Frozen split columns:"
)

for c in fieldnames:
    print(
        " ",
        repr(c),
    )

required_columns = {
    "roi_id",
    "patch_id",
    "patch_name",
    "patch_file",
    "split",
}

require(
    required_columns.issubset(
        set(
            fieldnames
        )
    ),
    (
        "Frozen split schema changed. "
        f"Columns={fieldnames}"
    )
)

require(
    len(rows)
    == 213,
    (
        "Frozen split row count changed: "
        f"{len(rows)}"
    )
)

raw_split_labels = sorted({
    str(
        r["split"]
    ).strip()
    for r in rows
})

print()
print(
    "Raw frozen split labels:"
)

for value in raw_split_labels:
    print(
        " ",
        repr(value),
    )

records = []
row_lineage_keys = []
source_patch_files = []

for row_index, row in enumerate(
    rows,
    start=1,
):
    roi_id = str(
        row["roi_id"]
    ).strip()

    patch_id = str(
        row["patch_id"]
    ).strip()

    patch_name = str(
        row["patch_name"]
    ).strip()

    source_patch_file = str(
        row["patch_file"]
    ).strip()

    split = normalize_split_label(
        row["split"]
    )

    require(
        roi_id != "",
        f"Blank roi_id at row {row_index}."
    )

    require(
        patch_id != "",
        f"Blank patch_id at row {row_index}."
    )

    require(
        source_patch_file != "",
        (
            "Blank patch_file/source_patch_file "
            f"at row {row_index}."
        )
    )

    require(
        split is not None,
        (
            "Unrecognized split label "
            f"{row['split']!r} at row {row_index}."
        )
    )

    row_lineage_key = (
        f"{roi_id}::{patch_id}"
    )

    row_lineage_keys.append(
        row_lineage_key
    )

    source_patch_files.append(
        source_patch_file
    )

    records.append(
        {
            "roi_id":
                roi_id,

            "patch_id":
                patch_id,

            "patch_name":
                patch_name,

            # Canonical scientific identity:
            "source_patch_file":
                source_patch_file,

            # Original frozen source field:
            "patch_file":
                source_patch_file,

            # Auxiliary split-row key:
            "row_lineage_key":
                row_lineage_key,

            "split":
                split,
        }
    )

require(
    len(
        set(
            row_lineage_keys
        )
    )
    == 213,
    (
        "(roi_id, patch_id) is not "
        "213 unique split-row keys."
    )
)

require(
    len(
        set(
            source_patch_files
        )
    )
    == 213,
    (
        "source_patch_file is not "
        "213 unique scientific identities."
    )
)

records_by_split = defaultdict(
    list
)

for record in records:
    records_by_split[
        record[
            "split"
        ]
    ].append(
        record
    )

observed_counts = {
    split:
        len(
            records_by_split[
                split
            ]
        )
    for split in EXPECTED_SPLIT_COUNTS
}

require(
    observed_counts
    == EXPECTED_SPLIT_COUNTS,
    (
        "Frozen split counts changed. "
        f"Observed={observed_counts}"
    )
)

print()
print(
    "Frozen split counts:",
    observed_counts,
)

print()
print(
    "Scientific/frozen lineage:"
)
print(
    "  scientific identity     : source_patch_file"
)
print(
    "  frozen source field     : patch_file"
)
print(
    "  auxiliary row key       : (roi_id, patch_id)"
)
print(
    "  unique scientific IDs   :",
    len(
        set(
            source_patch_files
        )
    ),
)

print()
print(
    "PHASE-9C.2B SPLIT METADATA GATE: PASSED"
)


# ============================================================
# 7. Resolve ONLY train + validation source paths
#
# No buffer/test tensor is opened.
# ============================================================

authorized_records = (
    records_by_split[
        "train"
    ]
    + records_by_split[
        "validation"
    ]
)

require(
    len(
        authorized_records
    )
    == 134,
    "Expected 134 train+validation records."
)

# Path inventory only. NPZ tensors are not opened here.
npz_inventory = []

for p in PROJECT_ROOT.rglob(
    "*.npz"
):
    try:
        p.relative_to(
            PHASE9_ROOT
        )

        # Ignore Phase-9 generated files.
        continue

    except ValueError:
        pass

    npz_inventory.append(
        p
    )

basename_index = defaultdict(
    list
)

for p in npz_inventory:
    basename_index[
        p.name
    ].append(
        p
    )


def resolve_patch_path(record):
    raw = str(
        record[
            "source_patch_file"
        ]
    ).strip()

    roi_id = str(
        record[
            "roi_id"
        ]
    ).strip()

    p = Path(
        raw
    )

    if (
        p.is_absolute()
        and p.is_file()
    ):
        return p

    candidate = (
        PROJECT_ROOT
        / raw
    )

    if candidate.is_file():
        return candidate

    basename = Path(
        raw
    ).name

    matches = list(
        basename_index.get(
            basename,
            [],
        )
    )

    require(
        len(matches)
        >= 1,
        (
            "Could not resolve source_patch_file "
            f"{raw!r}."
        )
    )

    normalized_raw = raw.replace(
        "\\",
        "/",
    )

    if "/" in normalized_raw:
        suffix_matches = [
            p
            for p in matches
            if str(
                p
            )
            .replace(
                "\\",
                "/",
            )
            .endswith(
                normalized_raw
            )
        ]

        if (
            len(
                suffix_matches
            )
            == 1
        ):
            return suffix_matches[0]

        if (
            len(
                suffix_matches
            )
            > 1
        ):
            matches = suffix_matches

    if len(matches) > 1:
        roi_token = (
            roi_id
            .lower()
            .replace(
                " ",
                "_",
            )
        )

        roi_matches = [
            p
            for p in matches
            if roi_token
            in str(
                p
            )
            .lower()
            .replace(
                " ",
                "_",
            )
        ]

        if (
            len(
                roi_matches
            )
            == 1
        ):
            return roi_matches[0]

        if (
            len(
                roi_matches
            )
            > 1
        ):
            matches = roi_matches

    require(
        len(matches)
        == 1,
        (
            "Could not uniquely resolve "
            f"source_patch_file={raw!r}. "
            f"Matches={[str(x) for x in matches[:10]]}"
        )
    )

    return matches[0]


authorized_paths = {}

for record in authorized_records:
    source_id = record[
        "source_patch_file"
    ]

    require(
        source_id
        not in authorized_paths,
        (
            "Duplicate authorized "
            f"source_patch_file={source_id}"
        )
    )

    authorized_paths[
        source_id
    ] = resolve_patch_path(
        record
    )

require(
    len(
        authorized_paths
    )
    == 134,
    "Expected 134 resolved authorized paths."
)

print()
print(
    "Authorized source paths resolved:"
)
print(
    "  train      :",
    len(
        records_by_split[
            "train"
        ]
    ),
)
print(
    "  validation :",
    len(
        records_by_split[
            "validation"
        ]
    ),
)
print(
    "  buffer opened : 0"
)
print(
    "  test opened   : 0"
)


# ============================================================
# 8. First authorized train-patch schema audit
# ============================================================

first_train_record = (
    records_by_split[
        "train"
    ][0]
)

first_train_path = (
    authorized_paths[
        first_train_record[
            "source_patch_file"
        ]
    ]
)

with np.load(
    first_train_path,
    allow_pickle=False,
) as z:
    sample_keys = list(
        z.files
    )

    sample_shapes = {
        k:
            tuple(
                np.asarray(
                    z[
                        k
                    ]
                ).shape
            )
        for k in sample_keys
    }

print()
print(
    "First authorized TRAIN NPZ:"
)
print(
    " ",
    first_train_path,
)

print(
    "Available NPZ fields:"
)

for k in sample_keys:
    print(
        f"  {k:24s} "
        f"{sample_shapes[k]}"
    )

FIELD_MAP = {
    "packed_x":
        "x",

    "residual":
        "residual",

    "reference":
        "dep3",

    "base":
        "srtm_bc",

    "mask":
        "valid",
}

for field in FIELD_MAP.values():
    require(
        field
        in sample_keys,
        (
            "Required frozen field missing: "
            f"{field}"
        )
    )

require(
    sample_shapes[
        FIELD_MAP[
            "packed_x"
        ]
    ]
    == (
        10,
        PATCH_SIZE,
        PATCH_SIZE,
    ),
    (
        "Packed x does not have "
        "shape (10,256,256)."
    )
)

with np.load(
    first_train_path,
    allow_pickle=False,
) as z:
    sample_x = np.asarray(
        z[
            FIELD_MAP[
                "packed_x"
            ]
        ],
        dtype=np.float32,
    )

    sample_base = np.asarray(
        z[
            FIELD_MAP[
                "base"
            ]
        ],
        dtype=np.float32,
    )

require(
    np.allclose(
        sample_x[0],
        sample_base,
        rtol=0.0,
        atol=1e-6,
        equal_nan=True,
    ),
    (
        "Packed x[0] does not agree "
        "with standalone srtm_bc."
    )
)

print()
print(
    "Resolved NPZ / packed-channel contract:"
)
print(
    "  base       : srtm_bc"
)
print(
    "  reference  : dep3"
)
print(
    "  residual   : residual"
)
print(
    "  mask       : valid"
)
print(
    "  packed x   : x"
)
print(
    "  x channels :",
    PHASE5_X_CHANNELS,
)
print(
    "  DCTNet RGB : x[4], x[5], x[6] = NAIP R/G/B"
)
print(
    "  NIR used   : NO"
)
print(
    "  indices used: NO"
)
print(
    "  derivatives supplied to DCTNet: NO"
)
print(
    "  x[0] == standalone srtm_bc audit: PASSED"
)


# ============================================================
# 9. Array conversion / execution-fill helpers
# ============================================================

def to_2d(
    array,
    name,
):
    x = np.asarray(
        array
    )

    if x.ndim == 2:
        return x

    if (
        x.ndim == 3
        and x.shape[0]
        == 1
    ):
        return x[0]

    if (
        x.ndim == 3
        and x.shape[-1]
        == 1
    ):
        return x[..., 0]

    raise RuntimeError(
        (
            f"{name}: expected HxW or "
            f"singleton-channel array, "
            f"got {x.shape}."
        )
    )


def nearest_support_fill(
    array_2d,
    frozen_mask,
    name,
    source_id,
):
    """
    Fill ONLY nonfinite model-input cells outside frozen support.

    Source values come only from finite cells on the same frozen
    support and same input channel.

    Frozen support values are never changed.
    Reference/3DEP values are never used.
    """

    x = np.asarray(
        array_2d,
        dtype=np.float32,
    ).copy()

    frozen_mask = np.asarray(
        frozen_mask,
        dtype=bool,
    )

    require(
        x.shape
        == frozen_mask.shape,
        (
            f"{source_id}/{name}: "
            "shape mismatch."
        )
    )

    require(
        np.isfinite(
            x[
                frozen_mask
            ]
        ).all(),
        (
            f"{source_id}: {name} nonfinite "
            "ON frozen support."
        )
    )

    bad = (
        ~np.isfinite(
            x
        )
    )

    bad_outside = (
        bad
        & ~frozen_mask
    )

    count = int(
        bad_outside.sum()
    )

    if count == 0:
        return x, 0

    source_mask = (
        frozen_mask
        & np.isfinite(
            x
        )
    )

    require(
        source_mask.any(),
        (
            f"{source_id}: {name} has no finite "
            "support source for execution fill."
        )
    )

    # distance_transform_edt returns nearest ZERO indices.
    search = (
        ~source_mask
    )

    nearest = (
        distance_transform_edt(
            search,
            return_distances=False,
            return_indices=True,
        )
    )

    rr = nearest[0]
    cc = nearest[1]

    x[
        bad_outside
    ] = x[
        rr[
            bad_outside
        ],
        cc[
            bad_outside
        ],
    ]

    require(
        np.isfinite(
            x
        ).all(),
        (
            f"{source_id}: {name} remains "
            "nonfinite after execution fill."
        )
    )

    return x, count


def rgb_to_01(
    rgb_chw,
    source_id,
):
    rgb = np.asarray(
        rgb_chw,
        dtype=np.float32,
    )

    require(
        rgb.shape
        == (
            3,
            PATCH_SIZE,
            PATCH_SIZE,
        ),
        (
            f"{source_id}: RGB shape "
            f"{rgb.shape} != 3x256x256."
        )
    )

    require(
        np.isfinite(
            rgb
        ).all(),
        (
            f"{source_id}: RGB remains "
            "nonfinite before scaling."
        )
    )

    lo = float(
        rgb.min()
    )

    hi = float(
        rgb.max()
    )

    if (
        lo >= -1e-5
        and hi
        <= 1.0
        + 1e-5
    ):
        return rgb

    if (
        lo >= -1e-5
        and hi
        <= 255.0
        + 1e-3
    ):
        return (
            rgb
            / 255.0
        )

    raise RuntimeError(
        (
            f"{source_id}: unsupported RGB "
            f"range [{lo}, {hi}]."
        )
    )


# ============================================================
# 10. Load authorized train / validation tensors
#
# Buffer and test NPZ tensors remain unopened.
# ============================================================

class LoadedSplit:
    def __init__(self):
        self.base = []
        self.rgb = []
        self.reference = []
        self.mask = []

        self.source_patch_files = []
        self.row_lineage_keys = []
        self.resolved_paths = []

        self.raw_valid_pixels = 0
        self.finite_x_exclusions = 0

        self.base_filled_outside_support = 0
        self.rgb_filled_outside_support = [
            0,
            0,
            0,
        ]

        self.patches_with_base_fill = 0
        self.patches_with_rgb_fill = 0


def load_authorized_split(
    split_records,
    split_name,
):
    out = LoadedSplit()

    for idx, record in enumerate(
        split_records,
        start=1,
    ):
        source_id = record[
            "source_patch_file"
        ]

        path = authorized_paths[
            source_id
        ]

        with np.load(
            path,
            allow_pickle=False,
        ) as z:
            for field in FIELD_MAP.values():
                require(
                    field
                    in z.files,
                    (
                        f"{source_id}: "
                        f"missing field {field}."
                    )
                )

            packed_x = np.asarray(
                z[
                    FIELD_MAP[
                        "packed_x"
                    ]
                ],
                dtype=np.float32,
            )

            base_raw = to_2d(
                z[
                    FIELD_MAP[
                        "base"
                    ]
                ],
                "srtm_bc",
            ).astype(
                np.float32,
                copy=False,
            )

            ref = to_2d(
                z[
                    FIELD_MAP[
                        "reference"
                    ]
                ],
                "dep3",
            ).astype(
                np.float32,
                copy=False,
            )

            residual = to_2d(
                z[
                    FIELD_MAP[
                        "residual"
                    ]
                ],
                "residual",
            ).astype(
                np.float32,
                copy=False,
            )

            stored_valid = (
                to_2d(
                    z[
                        FIELD_MAP[
                            "mask"
                        ]
                    ],
                    "valid",
                )
                != 0
            )

        require(
            packed_x.shape
            == (
                10,
                PATCH_SIZE,
                PATCH_SIZE,
            ),
            (
                f"{source_id}: packed x shape "
                f"{packed_x.shape}."
            )
        )

        require(
            base_raw.shape
            == (
                PATCH_SIZE,
                PATCH_SIZE,
            ),
            (
                f"{source_id}: base shape "
                f"{base_raw.shape}."
            )
        )

        require(
            ref.shape
            == base_raw.shape,
            (
                f"{source_id}: "
                "reference/base shape mismatch."
            )
        )

        require(
            residual.shape
            == base_raw.shape,
            (
                f"{source_id}: "
                "residual/base shape mismatch."
            )
        )

        require(
            stored_valid.shape
            == base_raw.shape,
            (
                f"{source_id}: "
                "valid/base shape mismatch."
            )
        )

        require(
            np.allclose(
                packed_x[0],
                base_raw,
                rtol=0.0,
                atol=1e-6,
                equal_nan=True,
            ),
            (
                f"{source_id}: packed x[0] "
                "!= standalone srtm_bc."
            )
        )

        # ----------------------------------------------------
        # EXACT FROZEN ELEVATION SUPPORT
        # ----------------------------------------------------

        finite_all_x = (
            np.isfinite(
                packed_x
            ).all(
                axis=0
            )
        )

        frozen_mask = (
            stored_valid
            & finite_all_x
        )

        raw_valid_count = int(
            stored_valid.sum()
        )

        frozen_count = int(
            frozen_mask.sum()
        )

        finite_x_excluded = (
            raw_valid_count
            - frozen_count
        )

        require(
            frozen_count > 0,
            (
                f"{source_id}: "
                "zero frozen support."
            )
        )

        out.raw_valid_pixels += (
            raw_valid_count
        )

        out.finite_x_exclusions += (
            finite_x_excluded
        )

        # ----------------------------------------------------
        # Hard gates ON the already-defined frozen support.
        # Do not shrink it further.
        # ----------------------------------------------------

        require(
            np.isfinite(
                base_raw[
                    frozen_mask
                ]
            ).all(),
            (
                f"{source_id}: srtm_bc nonfinite "
                "ON frozen support."
            )
        )

        require(
            np.isfinite(
                ref[
                    frozen_mask
                ]
            ).all(),
            (
                f"{source_id}: dep3 nonfinite "
                "ON frozen support."
            )
        )

        require(
            np.isfinite(
                residual[
                    frozen_mask
                ]
            ).all(),
            (
                f"{source_id}: residual nonfinite "
                "ON frozen support."
            )
        )

        # ----------------------------------------------------
        # Execution fill outside frozen support only.
        # ----------------------------------------------------

        base, base_fill_count = (
            nearest_support_fill(
                base_raw,
                frozen_mask,
                "SRTM_BC",
                source_id,
            )
        )

        raw_rgb = np.asarray(
            packed_x[
                RGB_PACKED_INDICES,
                :,
                :,
            ],
            dtype=np.float32,
        ).copy()

        rgb_fill_counts = []

        for c, channel_name in enumerate(
            [
                "NAIP_R",
                "NAIP_G",
                "NAIP_B",
            ]
        ):
            raw_rgb[c], fill_count = (
                nearest_support_fill(
                    raw_rgb[c],
                    frozen_mask,
                    channel_name,
                    source_id,
                )
            )

            rgb_fill_counts.append(
                int(
                    fill_count
                )
            )

        rgb = rgb_to_01(
            raw_rgb,
            source_id,
        )

        if base_fill_count > 0:
            out.patches_with_base_fill += 1

        if sum(
            rgb_fill_counts
        ) > 0:
            out.patches_with_rgb_fill += 1

        out.base_filled_outside_support += (
            int(
                base_fill_count
            )
        )

        for c in range(3):
            out.rgb_filled_outside_support[
                c
            ] += int(
                rgb_fill_counts[
                    c
                ]
            )

        # Reference outside support is never evaluated.
        # Use only input-derived base there to keep arithmetic finite.
        ref_clean = np.where(
            frozen_mask,
            ref,
            base,
        ).astype(
            np.float32,
            copy=False,
        )

        drange = float(
            base.max()
            - base.min()
        )

        require(
            np.isfinite(
                drange
            ),
            (
                f"{source_id}: nonfinite "
                "input-only elevation range."
            )
        )

        require(
            drange > 1e-6,
            (
                f"{source_id}: elevation "
                "range too small."
            )
        )

        out.base.append(
            base[
                None,
                ...,
            ]
        )

        out.rgb.append(
            rgb
        )

        out.reference.append(
            ref_clean[
                None,
                ...,
            ]
        )

        out.mask.append(
            frozen_mask[
                None,
                ...,
            ]
        )

        out.source_patch_files.append(
            source_id
        )

        out.row_lineage_keys.append(
            record[
                "row_lineage_key"
            ]
        )

        out.resolved_paths.append(
            str(
                path
            )
        )

        if (
            idx == 1
            or idx
            == len(
                split_records
            )
            or idx % 25
            == 0
        ):
            print(
                f"Loaded {split_name:10s}: "
                f"{idx:3d}/{len(split_records)}"
            )

    out.base = torch.from_numpy(
        np.stack(
            out.base
        )
    ).float()

    out.rgb = torch.from_numpy(
        np.stack(
            out.rgb
        )
    ).float()

    out.reference = torch.from_numpy(
        np.stack(
            out.reference
        )
    ).float()

    out.mask = torch.from_numpy(
        np.stack(
            out.mask
        )
    ).bool()

    return out


print()
print(
    "Loading authorized TRAIN tensors..."
)

train_data = load_authorized_split(
    records_by_split[
        "train"
    ],
    "train",
)

print()
print(
    "Loading authorized VALIDATION tensors..."
)

val_data = load_authorized_split(
    records_by_split[
        "validation"
    ],
    "validation",
)

train_valid_pixels = int(
    train_data.mask.sum().item()
)

val_valid_pixels = int(
    val_data.mask.sum().item()
)

require(
    val_data.raw_valid_pixels
    == EXPECTED_VALIDATION_RAW_VALID,
    (
        "Validation raw-valid count mismatch: "
        f"{val_data.raw_valid_pixels:,}"
    )
)

require(
    val_data.finite_x_exclusions
    == EXPECTED_VALIDATION_FINITE_X_EXCLUSIONS,
    (
        "Validation finite-x exclusion mismatch: "
        f"{val_data.finite_x_exclusions:,}"
    )
)

require(
    val_valid_pixels
    == EXPECTED_VALIDATION_SUPPORT,
    (
        "Frozen validation support mismatch: "
        f"{val_valid_pixels:,}"
    )
)

print()
print(
    "Frozen support:"
)
print(
    "  train frozen valid pixels       :",
    f"{train_valid_pixels:,}",
)
print(
    "  validation raw-valid pixels     :",
    f"{val_data.raw_valid_pixels:,}",
)
print(
    "  validation finite-x exclusions  :",
    f"{val_data.finite_x_exclusions:,}",
)
print(
    "  validation frozen valid pixels  :",
    f"{val_valid_pixels:,}",
)

print()
print(
    "Model-input execution fill "
    "(outside frozen support only):"
)
print(
    "  train SRTM_BC filled cells      :",
    f"{train_data.base_filled_outside_support:,}",
)
print(
    "  train RGB filled [R,G,B]        :",
    train_data.rgb_filled_outside_support,
)
print(
    "  validation SRTM_BC filled cells :",
    f"{val_data.base_filled_outside_support:,}",
)
print(
    "  validation RGB filled [R,G,B]   :",
    val_data.rgb_filled_outside_support,
)
print(
    "  frozen support changed          : NO"
)


# ============================================================
# 11. Freeze train/validation data audit BEFORE optimization
# ============================================================

data_audit = {
    "phase":
        "Phase-9C.2B-V4",

    "method":
        "DCTNet",

    "protocol":
        "Protocol-A1",

    "stage":
        "train_validation_data_preflight",

    "split_file":
        str(
            SPLIT_FILE
        ),

    "split_sha256":
        EXPECTED[
            "split"
        ],

    "raw_split_labels":
        raw_split_labels,

    "split_counts":
        observed_counts,

    "scientific_identity":
        "source_patch_file",

    "source_patch_file_mapping":
        "frozen split patch_file field",

    "auxiliary_row_lineage_key":
        "(roi_id, patch_id)",

    "packed_x_channel_order":
        PHASE5_X_CHANNELS,

    "dctnet_inputs": {
        "dem":
            "standalone srtm_bc",

        "rgb":
            {
                "field":
                    "x",

                "indices_zero_based":
                    RGB_PACKED_INDICES,

                "channels":
                    [
                        "naip_R",
                        "naip_G",
                        "naip_B",
                    ],
            },

        "nir":
            False,

        "external_derivative_channels":
            False,

        "indices":
            False,
    },

    "support": {
        "definition":
            (
                "stored valid mask AND finite "
                "across all 10 packed x channels"
            ),

        "train_frozen_valid_pixels":
            train_valid_pixels,

        "validation_raw_valid_pixels":
            val_data.raw_valid_pixels,

        "validation_finite_x_exclusions":
            val_data.finite_x_exclusions,

        "validation_frozen_valid_pixels":
            val_valid_pixels,

        "expected_validation_frozen_valid_pixels":
            EXPECTED_VALIDATION_SUPPORT,

        "support_match":
            (
                val_valid_pixels
                == EXPECTED_VALIDATION_SUPPORT
            ),

        "support_modified":
            False,
    },

    "model_input_execution_fill": {
        "policy":
            (
                "nonfinite input cells OUTSIDE frozen support "
                "filled from nearest finite frozen-support "
                "cell in same input channel"
            ),

        "reference_used_for_input_fill":
            False,

        "train": {
            "srtm_bc":
                train_data.base_filled_outside_support,

            "rgb_R":
                train_data.rgb_filled_outside_support[0],

            "rgb_G":
                train_data.rgb_filled_outside_support[1],

            "rgb_B":
                train_data.rgb_filled_outside_support[2],

            "patches_with_dem_fill":
                train_data.patches_with_base_fill,

            "patches_with_rgb_fill":
                train_data.patches_with_rgb_fill,
        },

        "validation": {
            "srtm_bc":
                val_data.base_filled_outside_support,

            "rgb_R":
                val_data.rgb_filled_outside_support[0],

            "rgb_G":
                val_data.rgb_filled_outside_support[1],

            "rgb_B":
                val_data.rgb_filled_outside_support[2],

            "patches_with_dem_fill":
                val_data.patches_with_base_fill,

            "patches_with_rgb_fill":
                val_data.patches_with_rgb_fill,
        },
    },

    "tensor_access": {
        "train_patches_opened":
            107,

        "validation_patches_opened":
            27,

        "buffer_patches_opened":
            0,

        "test_patches_opened":
            0,
    },

    "training_started":
        False,

    "status":
        "PASSED",
}

if DATA_AUDIT_JSON.exists():
    existing = json.loads(
        DATA_AUDIT_JSON.read_text(
            encoding="utf-8"
        )
    )

    require(
        existing
        == data_audit,
        (
            "Existing V4 data audit differs. "
            "Do not overwrite it."
        )
    )

else:
    atomic_json_save(
        data_audit,
        DATA_AUDIT_JSON,
    )

DATA_AUDIT_SHA = (
    sha256_file(
        DATA_AUDIT_JSON
    )
)


# ============================================================
# 12. In-memory datasets / loaders
# ============================================================

class MemoryDEMDataset(
    Dataset
):
    def __init__(
        self,
        loaded,
    ):
        self.base = loaded.base
        self.rgb = loaded.rgb
        self.reference = loaded.reference
        self.mask = loaded.mask

    def __len__(
        self
    ):
        return (
            self.base.shape[0]
        )

    def __getitem__(
        self,
        idx,
    ):
        base = self.base[
            idx
        ]

        rgb = self.rgb[
            idx
        ]

        reference = self.reference[
            idx
        ]

        mask = self.mask[
            idx
        ]

        drange = (
            base.amax()
            - base.amin()
        )

        target_norm = (
            reference
            - base
        ) / drange

        return {
            "base":
                base,

            "rgb":
                rgb,

            "reference":
                reference,

            "mask":
                mask,

            "target_norm":
                target_norm,
        }


train_dataset = MemoryDEMDataset(
    train_data
)

val_dataset = MemoryDEMDataset(
    val_data
)

shuffle_generator = (
    torch.Generator()
)

shuffle_generator.manual_seed(
    TRAIN_SEED
)

train_loader = DataLoader(
    train_dataset,

    batch_size=
        BATCH_SIZE,

    shuffle=
        True,

    num_workers=
        0,

    pin_memory=
        True,

    drop_last=
        False,

    generator=
        shuffle_generator,
)

val_loader = DataLoader(
    val_dataset,

    batch_size=
        BATCH_SIZE,

    shuffle=
        False,

    num_workers=
        0,

    pin_memory=
        True,

    drop_last=
        False,
)


# ============================================================
# 13. Import frozen adapted DCTNet
# ============================================================

for module_name in [
    "dctnet_dem_protocolA1",
    "model",
    "dct",
]:
    if (
        module_name
        in sys.modules
    ):
        del sys.modules[
            module_name
        ]

if (
    str(
        SOURCE_ROOT
    )
    not in sys.path
):
    sys.path.insert(
        0,
        str(
            SOURCE_ROOT
        ),
    )

adapted = importlib.import_module(
    "dctnet_dem_protocolA1"
)

DCTNetProtocolA1 = (
    adapted.DCTNetProtocolA1
)


# ============================================================
# 14. Deterministic initialization from frozen identity checkpoint
# ============================================================

random.seed(
    TRAIN_SEED
)

np.random.seed(
    TRAIN_SEED
)

torch.manual_seed(
    TRAIN_SEED
)

torch.cuda.manual_seed_all(
    TRAIN_SEED
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

model = DCTNetProtocolA1().to(
    DEVICE
)

identity_payload = torch.load(
    IDENTITY_CKPT,
    map_location="cpu",
    weights_only=False,
)

require(
    identity_payload[
        "adapted_source_sha256"
    ]
    == EXPECTED[
        "adapted_source"
    ],
    (
        "Identity checkpoint adapted-source "
        "SHA mismatch."
    )
)

require(
    identity_payload[
        "source_closure_sha256"
    ]
    == EXPECTED[
        "source_closure"
    ],
    (
        "Identity checkpoint source-closure "
        "SHA mismatch."
    )
)

model.load_state_dict(
    identity_payload[
        "state_dict"
    ],
    strict=True,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = (
    torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=STEP_SIZE,
        gamma=GAMMA,
    )
)


# ============================================================
# 15. Validation evaluator
#
# Selection criterion = pooled elevation MAE in metres.
# ============================================================

@torch.no_grad()
def evaluate_validation(
    model,
):
    model.eval()

    abs_sum = 0.0
    sq_sum = 0.0
    signed_sum = 0.0
    norm_sq_sum = 0.0
    count = 0

    for batch in val_loader:
        base = batch[
            "base"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        rgb = batch[
            "rgb"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        reference = batch[
            "reference"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        mask = batch[
            "mask"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        target_norm = batch[
            "target_norm"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        result = model(
            base,
            rgb,
            return_details=True,
        )

        z_hat = result[
            "z_hat"
        ]

        pred_norm = result[
            "r_hat_norm"
        ]

        require(
            torch.isfinite(
                z_hat[
                    mask
                ]
            ).all().item(),
            (
                "Nonfinite validation prediction "
                "on frozen support."
            )
        )

        err = (
            z_hat
            - reference
        )[
            mask
        ]

        nerr = (
            pred_norm
            - target_norm
        )[
            mask
        ]

        abs_sum += float(
            torch.abs(
                err.double()
            ).sum().item()
        )

        sq_sum += float(
            (
                err.double()
                ** 2
            ).sum().item()
        )

        signed_sum += float(
            err.double()
            .sum()
            .item()
        )

        norm_sq_sum += float(
            (
                nerr.double()
                ** 2
            ).sum().item()
        )

        count += int(
            mask.sum().item()
        )

    require(
        count
        == EXPECTED_VALIDATION_SUPPORT,
        (
            "Validation evaluator support changed: "
            f"{count:,}"
        )
    )

    return {
        "MAE":
            abs_sum
            / count,

        "RMSE":
            (
                sq_sum
                / count
            )
            ** 0.5,

        "Bias":
            signed_sum
            / count,

        "normalized_MSE":
            norm_sq_sum
            / count,

        "valid_pixels":
            count,
    }


# ============================================================
# 16. Gradient diagnostics
# ============================================================

def grad_l1(
    parameter
):
    if (
        parameter.grad
        is None
    ):
        return 0.0

    return float(
        parameter.grad
        .detach()
        .abs()
        .sum()
        .item()
    )


def upstream_grad_l1(
    model
):
    head_ids = {
        id(
            p
        )
        for p in model.residual_head.parameters()
    }

    total = 0.0

    for p in model.parameters():
        if id(
            p
        ) in head_ids:
            continue

        total += grad_l1(
            p
        )

    return total


# ============================================================
# 17. Fresh-start identity gate or exact V4 resume
# ============================================================

start_epoch = 1

best_epoch = None
best_val_mae = float(
    "inf"
)
best_val_metrics = None

first_head_gradient = None
first_upstream_gradient = None

if LAST_CHECKPOINT.exists():
    print()
    print(
        "Existing V4 checkpoint detected."
    )
    print(
        "Attempting exact V4 resume..."
    )

    resume = torch.load(
        LAST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    require(
        resume[
            "training_contract_sha256"
        ]
        == TRAINING_CONTRACT_SHA,
        "Resume contract SHA mismatch."
    )

    require(
        resume[
            "adapted_source_sha256"
        ]
        == EXPECTED[
            "adapted_source"
        ],
        "Resume adapted-source SHA mismatch."
    )

    require(
        resume[
            "split_sha256"
        ]
        == EXPECTED[
            "split"
        ],
        "Resume split SHA mismatch."
    )

    model.load_state_dict(
        resume[
            "model_state_dict"
        ],
        strict=True,
    )

    optimizer.load_state_dict(
        resume[
            "optimizer_state_dict"
        ]
    )

    scheduler.load_state_dict(
        resume[
            "scheduler_state_dict"
        ]
    )

    start_epoch = (
        int(
            resume[
                "epoch"
            ]
        )
        + 1
    )

    best_epoch = resume[
        "best_epoch"
    ]

    best_val_mae = float(
        resume[
            "best_val_mae"
        ]
    )

    best_val_metrics = resume[
        "best_val_metrics"
    ]

    first_head_gradient = resume.get(
        "first_head_gradient"
    )

    first_upstream_gradient = resume.get(
        "first_upstream_gradient"
    )

    shuffle_generator.set_state(
        resume[
            "shuffle_generator_state"
        ]
    )

    torch.set_rng_state(
        resume[
            "torch_rng_state"
        ].cpu()
    )

    torch.cuda.set_rng_state_all(
        resume[
            "cuda_rng_state_all"
        ]
    )

    np.random.set_state(
        resume[
            "numpy_rng_state"
        ]
    )

    random.setstate(
        resume[
            "python_rng_state"
        ]
    )

    print(
        f"Resuming at epoch {start_epoch}."
    )

else:
    with torch.no_grad():
        base = train_data.base[
            0:1
        ].to(
            DEVICE
        )

        rgb = train_data.rgb[
            0:1
        ].to(
            DEVICE
        )

        out = model(
            base,
            rgb,
            return_details=True,
        )

        identity_error = float(
            (
                out[
                    "z_hat"
                ]
                - base
            )
            .abs()
            .max()
            .item()
        )

    require(
        identity_error
        == 0.0,
        (
            "Fresh V4 initialization "
            "is not exact identity."
        )
    )

    print()
    print(
        "Fresh identity initialization verified: "
        f"max error = {identity_error}"
    )


# ============================================================
# 18. History
# ============================================================

HISTORY_COLUMNS = [
    "epoch",
    "learning_rate",
    "train_normalized_mse",
    "validation_normalized_mse",
    "validation_mae_m",
    "validation_rmse_m",
    "validation_bias_m",
    "validation_valid_pixels",
    "best_epoch_so_far",
    "best_validation_mae_so_far",
]

if not HISTORY_CSV.exists():
    with open(
        HISTORY_CSV,
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=
                HISTORY_COLUMNS,
        )

        writer.writeheader()

else:
    with open(
        HISTORY_CSV,
        "r",
        newline="",
    ) as f:
        existing_rows = list(
            csv.DictReader(
                f
            )
        )

    if start_epoch == 1:
        require(
            len(
                existing_rows
            )
            == 0,
            (
                "History exists without "
                "a resume checkpoint."
            )
        )

    else:
        require(
            len(
                existing_rows
            )
            == start_epoch - 1,
            (
                "History/checkpoint epoch mismatch."
            )
        )


# ============================================================
# 19. Scientific training
# ============================================================

training_started_utc = (
    datetime.now(
        timezone.utc
    ).isoformat()
)

try:
    for epoch in range(
        start_epoch,
        NUM_EPOCHS + 1,
    ):
        model.train()

        train_norm_sse = 0.0
        train_valid_count = 0

        lr_used = float(
            optimizer.param_groups[
                0
            ][
                "lr"
            ]
        )

        for batch_index, batch in enumerate(
            train_loader,
            start=1,
        ):
            base = batch[
                "base"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            rgb = batch[
                "rgb"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            mask = batch[
                "mask"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            target_norm = batch[
                "target_norm"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            result = model(
                base,
                rgb,
                return_details=True,
            )

            pred_norm = result[
                "r_hat_norm"
            ]

            valid_error = (
                pred_norm
                - target_norm
            )[
                mask
            ]

            require(
                torch.isfinite(
                    valid_error
                ).all().item(),
                (
                    "Nonfinite training residual error "
                    f"at epoch={epoch}, batch={batch_index}."
                )
            )

            loss = (
                valid_error
                .pow(
                    2
                )
                .mean()
            )

            require(
                torch.isfinite(
                    loss
                ).item(),
                (
                    "Nonfinite loss "
                    f"at epoch={epoch}, batch={batch_index}."
                )
            )

            loss.backward()

            if (
                first_head_gradient
                is None
            ):
                head_grad = (
                    grad_l1(
                        model.residual_head.weight
                    )
                    + grad_l1(
                        model.residual_head.bias
                    )
                )

                if head_grad > 0.0:
                    first_head_gradient = {
                        "epoch":
                            epoch,

                        "batch":
                            batch_index,

                        "grad_l1":
                            head_grad,
                    }

            if (
                first_upstream_gradient
                is None
            ):
                upstream = (
                    upstream_grad_l1(
                        model
                    )
                )

                if upstream > 0.0:
                    first_upstream_gradient = {
                        "epoch":
                            epoch,

                        "batch":
                            batch_index,

                        "grad_l1":
                            upstream,
                    }

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP,
            )

            optimizer.step()

            train_norm_sse += float(
                (
                    valid_error
                    .detach()
                    .double()
                    ** 2
                )
                .sum()
                .item()
            )

            train_valid_count += int(
                mask.sum().item()
            )

        train_norm_mse = (
            train_norm_sse
            / train_valid_count
        )

        # ----------------------------------------------------
        # Validation only. Test remains unopened.
        # ----------------------------------------------------

        val_metrics = (
            evaluate_validation(
                model
            )
        )

        improved = (
            val_metrics[
                "MAE"
            ]
            < best_val_mae
        )

        if improved:
            best_epoch = epoch

            best_val_mae = float(
                val_metrics[
                    "MAE"
                ]
            )

            best_val_metrics = {
                k:
                    (
                        int(
                            v
                        )
                        if k
                        == "valid_pixels"
                        else float(
                            v
                        )
                    )
                for k, v
                in val_metrics.items()
            }

            best_payload = {
                "phase":
                    "Phase-9C.2B-V4",

                "method":
                    "DCTNet",

                "protocol":
                    "Protocol-A1",

                "epoch":
                    epoch,

                "selection_criterion":
                    (
                        "minimum pooled validation "
                        "elevation MAE"
                    ),

                "validation_metrics":
                    best_val_metrics,

                "training_contract_sha256":
                    TRAINING_CONTRACT_SHA,

                "adapted_source_sha256":
                    EXPECTED[
                        "adapted_source"
                    ],

                "source_closure_sha256":
                    EXPECTED[
                        "source_closure"
                    ],

                "identity_checkpoint_sha256":
                    EXPECTED[
                        "identity_checkpoint"
                    ],

                "split_sha256":
                    EXPECTED[
                        "split"
                    ],

                "scientific_identity":
                    "source_patch_file",

                "pretrained_weights":
                    False,

                "model_state_dict":
                    {
                        k:
                            v.detach()
                            .cpu()

                        for k, v
                        in model.state_dict().items()
                    },
            }

            atomic_torch_save(
                best_payload,
                BEST_MODEL,
            )

        scheduler.step()

        history_row = {
            "epoch":
                epoch,

            "learning_rate":
                f"{lr_used:.12g}",

            "train_normalized_mse":
                f"{train_norm_mse:.12g}",

            "validation_normalized_mse":
                f"{val_metrics['normalized_MSE']:.12g}",

            "validation_mae_m":
                f"{val_metrics['MAE']:.12g}",

            "validation_rmse_m":
                f"{val_metrics['RMSE']:.12g}",

            "validation_bias_m":
                f"{val_metrics['Bias']:.12g}",

            "validation_valid_pixels":
                val_metrics[
                    "valid_pixels"
                ],

            "best_epoch_so_far":
                best_epoch,

            "best_validation_mae_so_far":
                f"{best_val_mae:.12g}",
        }

        with open(
            HISTORY_CSV,
            "a",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=
                    HISTORY_COLUMNS,
            )

            writer.writerow(
                history_row
            )

        resume_payload = {
            "phase":
                "Phase-9C.2B-V4",

            "status":
                "RUNNING",

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "training_contract_sha256":
                TRAINING_CONTRACT_SHA,

            "adapted_source_sha256":
                EXPECTED[
                    "adapted_source"
                ],

            "split_sha256":
                EXPECTED[
                    "split"
                ],

            "best_epoch":
                best_epoch,

            "best_val_mae":
                best_val_mae,

            "best_val_metrics":
                best_val_metrics,

            "first_head_gradient":
                first_head_gradient,

            "first_upstream_gradient":
                first_upstream_gradient,

            "shuffle_generator_state":
                shuffle_generator.get_state(),

            "torch_rng_state":
                torch.get_rng_state(),

            "cuda_rng_state_all":
                torch.cuda.get_rng_state_all(),

            "numpy_rng_state":
                np.random.get_state(),

            "python_rng_state":
                random.getstate(),
        }

        atomic_torch_save(
            resume_payload,
            LAST_CHECKPOINT,
        )

        tag = (
            " *BEST*"
            if improved
            else ""
        )

        print(
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"lr={lr_used:.3e} | "
            f"train_nMSE={train_norm_mse:.7f} | "
            f"val MAE={val_metrics['MAE']:.6f} m | "
            f"RMSE={val_metrics['RMSE']:.6f} m | "
            f"Bias={val_metrics['Bias']:+.6f} m | "
            f"best_MAE={best_val_mae:.6f} @ {best_epoch}"
            f"{tag}"
        )

except BaseException as exc:
    interruption = {
        "phase":
            "Phase-9C.2B-V4",

        "status":
            (
                "INTERRUPTED_OR_FAILED_"
                "BEFORE_FORMAL_COMPLETION"
            ),

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "exception_type":
            type(
                exc
            ).__name__,

        "exception_message":
            str(
                exc
            ),

        "traceback":
            traceback.format_exc(),

        "last_checkpoint_exists":
            LAST_CHECKPOINT.exists(),

        "last_checkpoint_sha256":
            (
                sha256_file(
                    LAST_CHECKPOINT
                )
                if LAST_CHECKPOINT.exists()
                else None
            ),

        "best_model_exists":
            BEST_MODEL.exists(),

        "best_model_sha256":
            (
                sha256_file(
                    BEST_MODEL
                )
                if BEST_MODEL.exists()
                else None
            ),

        "batch_size_reduced":
            False,

        "contract_changed":
            False,

        "buffer_tensors_opened":
            False,

        "test_tensors_opened":
            False,
    }

    atomic_json_save(
        interruption,
        INTERRUPTION_JSON,
    )

    print()
    print(
        "=" * 90
    )
    print(
        "PHASE-9C.2B V4 DID NOT FORMALLY COMPLETE"
    )
    print(
        "Run state preserved."
    )
    print(
        "No contract/batch-size fallback applied."
    )
    print(
        "Buffer/test tensors were not opened."
    )
    print(
        "=" * 90
    )

    raise


# ============================================================
# 20. Formal post-training gates
# ============================================================

require(
    best_epoch
    is not None,
    "No validation-selected checkpoint."
)

require(
    BEST_MODEL.is_file(),
    "Best checkpoint missing."
)

require(
    first_head_gradient
    is not None,
    (
        "No real-data residual-head "
        "gradient observed."
    )
)

require(
    first_upstream_gradient
    is not None,
    (
        "No real-data upstream "
        "gradient observed."
    )
)

last_payload = torch.load(
    LAST_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

require(
    int(
        last_payload[
            "epoch"
        ]
    )
    == NUM_EPOCHS,
    "Training did not complete 200 epochs."
)


# ============================================================
# 21. Independently reproduce frozen best validation metrics
# ============================================================

best_payload = torch.load(
    BEST_MODEL,
    map_location="cpu",
    weights_only=False,
)

require(
    int(
        best_payload[
            "epoch"
        ]
    )
    == int(
        best_epoch
    ),
    "Best epoch mismatch."
)

require(
    best_payload[
        "selection_criterion"
    ]
    == (
        "minimum pooled validation "
        "elevation MAE"
    ),
    "Frozen checkpoint selection criterion mismatch."
)

model.load_state_dict(
    best_payload[
        "model_state_dict"
    ],
    strict=True,
)

model.to(
    DEVICE
)

reproduced_val = (
    evaluate_validation(
        model
    )
)

stored_val = (
    best_payload[
        "validation_metrics"
    ]
)

for metric in [
    "MAE",
    "RMSE",
    "Bias",
    "normalized_MSE",
]:
    require(
        abs(
            float(
                reproduced_val[
                    metric
                ]
            )
            - float(
                stored_val[
                    metric
                ]
            )
        )
        <= 1e-9,
        (
            "Frozen best validation "
            f"{metric} failed reproduction."
        )
    )

require(
    reproduced_val[
        "valid_pixels"
    ]
    == EXPECTED_VALIDATION_SUPPORT,
    (
        "Frozen best validation "
        "support changed."
    )
)


# ============================================================
# 22. Freeze final artifacts
# ============================================================

BEST_MODEL_SHA = (
    sha256_file(
        BEST_MODEL
    )
)

LAST_CHECKPOINT_SHA = (
    sha256_file(
        LAST_CHECKPOINT
    )
)

HISTORY_SHA = (
    sha256_file(
        HISTORY_CSV
    )
)

TRAINING_CONTRACT_CORRECTION_SHA = (
    sha256_file(
        CONTRACT_CORRECTION_MANIFEST
    )
)

training_finished_utc = (
    datetime.now(
        timezone.utc
    ).isoformat()
)

training_report = {
    "phase":
        "Phase-9C.2B-V4",

    "method":
        "DCTNet",

    "protocol":
        "Protocol-A1",

    "status":
        (
            "COMPLETED_TRAINING_"
            "BEST_CHECKPOINT_FROZEN"
        ),

    "training_started_utc":
        training_started_utc,

    "training_finished_utc":
        training_finished_utc,

    "runtime": {
        "torch":
            torch.__version__,

        "kornia":
            kornia.__version__,

        "gpu":
            torch.cuda.get_device_name(
                0
            ),

        "precision":
            "FP32",
    },

    "source_and_contract": {
        "adapted_source":
            str(
                ADAPTED_SOURCE
            ),

        "adapted_source_sha256":
            EXPECTED[
                "adapted_source"
            ],

        "source_closure_sha256":
            EXPECTED[
                "source_closure"
            ],

        "identity_checkpoint":
            str(
                IDENTITY_CKPT
            ),

        "identity_checkpoint_sha256":
            EXPECTED[
                "identity_checkpoint"
            ],

        "legacy_training_contract":
            str(
                LEGACY_TRAINING_CONTRACT
            ),

        "legacy_training_contract_sha256":
            EXPECTED[
                "legacy_training_contract"
            ],

        "corrected_training_contract":
            str(
                TRAINING_CONTRACT
            ),

        "corrected_training_contract_sha256":
            TRAINING_CONTRACT_SHA,

        "contract_correction_manifest":
            str(
                CONTRACT_CORRECTION_MANIFEST
            ),

        "contract_correction_manifest_sha256":
            TRAINING_CONTRACT_CORRECTION_SHA,

        "split_sha256":
            EXPECTED[
                "split"
            ],
    },

    "optimization": {
        "epochs_completed":
            NUM_EPOCHS,

        "optimizer":
            "Adam",

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "batch_size":
            BATCH_SIZE,

        "loss":
            (
                "masked normalized "
                "signed-residual MSE"
            ),

        "gradient_clip_norm":
            GRAD_CLIP,

        "scheduler":
            (
                f"StepLR({STEP_SIZE}, "
                f"gamma={GAMMA})"
            ),

        "early_stopping":
            False,

        "amp":
            False,
    },

    "selection": {
        "criterion":
            (
                "minimum pooled validation "
                "elevation MAE"
            ),

        "best_epoch":
            int(
                best_epoch
            ),

        "best_validation_metrics":
            {
                k:
                    (
                        int(
                            v
                        )
                        if k
                        == "valid_pixels"
                        else float(
                            v
                        )
                    )
                for k, v
                in reproduced_val.items()
            },
    },

    "support": {
        "definition":
            (
                "stored valid AND finite across "
                "all 10 packed x channels"
            ),

        "train_frozen_valid_pixels":
            train_valid_pixels,

        "validation_raw_valid_pixels":
            val_data.raw_valid_pixels,

        "validation_finite_x_exclusions":
            val_data.finite_x_exclusions,

        "validation_frozen_valid_pixels":
            val_valid_pixels,

        "expected_validation_frozen_valid_pixels":
            EXPECTED_VALIDATION_SUPPORT,

        "buffer_patches_opened":
            0,

        "test_patches_opened":
            0,
    },

    "identity_and_inputs": {
        "scientific_identity":
            "source_patch_file",

        "source_patch_file_mapping":
            "frozen split patch_file field",

        "auxiliary_row_lineage_key":
            "(roi_id, patch_id)",

        "dctnet_dem":
            "standalone srtm_bc",

        "dctnet_rgb":
            "packed x[4:7] NAIP R/G/B",

        "nir_used":
            False,

        "external_derivative_channels_used":
            False,

        "indices_used":
            False,
    },

    "gradient_emergence": {
        "first_residual_head_gradient":
            first_head_gradient,

        "first_upstream_gradient":
            first_upstream_gradient,
    },

    "artifacts": {
        "data_audit":
            str(
                DATA_AUDIT_JSON
            ),

        "data_audit_sha256":
            DATA_AUDIT_SHA,

        "history":
            str(
                HISTORY_CSV
            ),

        "history_sha256":
            HISTORY_SHA,

        "best_checkpoint":
            str(
                BEST_MODEL
            ),

        "best_checkpoint_sha256":
            BEST_MODEL_SHA,

        "last_checkpoint":
            str(
                LAST_CHECKPOINT
            ),

        "last_checkpoint_sha256":
            LAST_CHECKPOINT_SHA,
    },

    "governance": {
        "pretrained_weights":
            False,

        "test_tuning":
            False,

        "buffer_tensors_opened":
            False,

        "test_tensors_opened":
            False,

        "checkpoint_selected_using_validation_only":
            True,

        "checkpoint_selection_metric":
            "pooled validation elevation MAE",

        "prediction_clipping":
            False,

        "phase9B_modified":
            False,
    },
}

atomic_json_save(
    training_report,
    TRAINING_REPORT,
)

TRAINING_REPORT_SHA = (
    sha256_file(
        TRAINING_REPORT
    )
)

completion = {
    "phase":
        "Phase-9C.2B-V4",

    "method":
        "DCTNet",

    "protocol":
        "Protocol-A1",

    "status":
        "COMPLETED_PASSED",

    "scientific_identity":
        "source_patch_file",

    "split_sha256":
        EXPECTED[
            "split"
        ],

    "corrected_training_contract":
        str(
            TRAINING_CONTRACT
        ),

    "corrected_training_contract_sha256":
        TRAINING_CONTRACT_SHA,

    "contract_correction_manifest":
        str(
            CONTRACT_CORRECTION_MANIFEST
        ),

    "contract_correction_manifest_sha256":
        TRAINING_CONTRACT_CORRECTION_SHA,

    "best_checkpoint":
        str(
            BEST_MODEL
        ),

    "best_checkpoint_sha256":
        BEST_MODEL_SHA,

    "best_epoch":
        int(
            best_epoch
        ),

    "selection_criterion":
        (
            "minimum pooled validation "
            "elevation MAE"
        ),

    "best_validation_metrics":
        {
            k:
                (
                    int(
                        v
                    )
                    if k
                    == "valid_pixels"
                    else float(
                        v
                    )
                )
            for k, v
            in reproduced_val.items()
        },

    "training_history":
        str(
            HISTORY_CSV
        ),

    "training_history_sha256":
        HISTORY_SHA,

    "training_report":
        str(
            TRAINING_REPORT
        ),

    "training_report_sha256":
        TRAINING_REPORT_SHA,

    "data_audit":
        str(
            DATA_AUDIT_JSON
        ),

    "data_audit_sha256":
        DATA_AUDIT_SHA,

    "adapted_source_sha256":
        EXPECTED[
            "adapted_source"
        ],

    "source_closure_sha256":
        EXPECTED[
            "source_closure"
        ],

    "identity_checkpoint_sha256":
        EXPECTED[
            "identity_checkpoint"
        ],

    "frozen_validation_support":
        EXPECTED_VALIDATION_SUPPORT,

    "buffer_tensor_access":
        "NOT_PERFORMED",

    "test_tensor_access":
        "NOT_YET_PERFORMED",

    "phase9C2C_frozen_test_evaluation_authorized":
        True,
}

atomic_json_save(
    completion,
    COMPLETION_MANIFEST,
)

COMPLETION_SHA = (
    sha256_file(
        COMPLETION_MANIFEST
    )
)


# ============================================================
# 23. Completion summary
# ============================================================

print()
print(
    "=" * 94
)
print(
    "PHASE-9C.2B V4 — DCTNET TRAINING COMPLETION"
)
print(
    "=" * 94
)

print(
    "Epochs completed                  :",
    NUM_EPOCHS,
)

print(
    "Best validation epoch            :",
    best_epoch,
)

print(
    "Selection criterion              :",
    "minimum pooled validation elevation MAE",
)

print(
    "Best validation MAE              :",
    f"{reproduced_val['MAE']:.6f} m",
)

print(
    "Best validation RMSE             :",
    f"{reproduced_val['RMSE']:.6f} m",
)

print(
    "Best validation Bias             :",
    f"{reproduced_val['Bias']:+.6f} m",
)

print()
print(
    "Frozen validation support:"
)
print(
    "  raw stored-valid pixels        :",
    f"{val_data.raw_valid_pixels:,}",
)
print(
    "  finite-x exclusions            :",
    f"{val_data.finite_x_exclusions:,}",
)
print(
    "  frozen validation pixels       :",
    f"{val_valid_pixels:,}",
)

print()
print(
    "Gradient emergence:"
)
print(
    "  residual head                  :",
    first_head_gradient,
)
print(
    "  upstream DCTNet                :",
    first_upstream_gradient,
)

print()
print(
    "Corrected training contract:"
)
print(
    " ",
    TRAINING_CONTRACT,
)
print(
    " SHA256:"
)
print(
    " ",
    TRAINING_CONTRACT_SHA,
)

print()
print(
    "Best checkpoint:"
)
print(
    " ",
    BEST_MODEL,
)
print(
    " SHA256:"
)
print(
    " ",
    BEST_MODEL_SHA,
)

print()
print(
    "Training history:"
)
print(
    " ",
    HISTORY_CSV,
)
print(
    " SHA256:"
)
print(
    " ",
    HISTORY_SHA,
)

print()
print(
    "Training report:"
)
print(
    " ",
    TRAINING_REPORT,
)
print(
    " SHA256:"
)
print(
    " ",
    TRAINING_REPORT_SHA,
)

print()
print(
    "Completion manifest:"
)
print(
    " ",
    COMPLETION_MANIFEST,
)
print(
    " SHA256:"
)
print(
    " ",
    COMPLETION_SHA,
)

print()
print(
    "PHASE-9C.2B V4 STATUS: COMPLETED_PASSED"
)
print(
    "BEST CHECKPOINT: FROZEN BY VALIDATION MAE"
)
print(
    "BUFFER TENSORS OPENED: NO"
)
print(
    "TEST TENSORS OPENED: NO"
)
print(
    "PHASE-9C.2C FROZEN TEST EVALUATION: AUTHORIZED"
)
print(
    "=" * 94
)
