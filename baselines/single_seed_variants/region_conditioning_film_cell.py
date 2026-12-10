# Code cells copied unchanged from the Colab notebook that trained this model.
# Cells are concatenated in execution order; the saved cell outputs confirm the deposited run.

# ---- notebook code cell 66 (execution count 10) ----
# ============================================================
# PHASE-6 E2d — COMPLETE SELF-CONTAINED PIPELINE
#
# Domain-aware dual-scale elevation conditioning:
#   1. Globally normalized SRTM
#   2. Patch-locally normalized SRTM
#   3. Original terrain/optical channels
#   4. ROI embedding + zero-initialized FiLM at bottleneck
#
# Controlled change relative to E2c:
#   E2c: 11-channel dual-scale U-Net
#   E2d: same network + bottleneck ROI-FiLM conditioning
# ============================================================


# ------------------------------------------------------------
# 0. Mount Google Drive
# ------------------------------------------------------------
from pathlib import Path
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
else:
    print("Google Drive already mounted.")


# ------------------------------------------------------------
# 1. Imports
# ------------------------------------------------------------
from contextlib import nullcontext
from datetime import datetime

import gc
import json
import math
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------
# 2. Reproducibility and runtime
# ------------------------------------------------------------
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED = DEVICE.type == "cuda"

print("=" * 118)
print("PHASE-6 E2d — DOMAIN-AWARE DUAL-SCALE CONDITIONING")
print("=" * 118)
print("PyTorch:", torch.__version__)
print("Device :", DEVICE)

if DEVICE.type == "cuda":
    print("GPU    :", torch.cuda.get_device_name(0))
    print(
        "VRAM   :",
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB",
    )


# ------------------------------------------------------------
# 3. Project paths
# ------------------------------------------------------------
TRACK_ROOT = Path(
    "/content/drive/MyDrive/GDEMSR/DEM_SR_Track1"
)

PHASE5_ROOT = (
    TRACK_ROOT
    / "phase5_multiroi_b4b_crossroi"
)

PHASE6_ROOT = (
    TRACK_ROOT
    / "phase6_domain_aware_multiscale_unet"
)

E2A_RUN_DIR = (
    PHASE6_ROOT
    / "ablations"
    / "E2a_plain_unet_original_norm"
)

E2B_RUN_DIR = (
    PHASE6_ROOT
    / "ablations"
    / "E2b_plain_unet_local_srtm"
)

E2C_RUN_DIR = (
    PHASE6_ROOT
    / "ablations"
    / "E2c_dual_scale_elevation"
)

E2D_RUN_DIR = (
    PHASE6_ROOT
    / "ablations"
    / "E2d_domain_aware_dual_scale_film"
)

PHASE6_REPORT_DIR = (
    PHASE6_ROOT
    / "phase6_report"
)

TABLES_DIR = (
    PHASE6_ROOT
    / "tables"
)

FIGURES_DIR = (
    PHASE6_ROOT
    / "figures"
)

for directory in [
    E2D_RUN_DIR,
    PHASE6_REPORT_DIR,
    TABLES_DIR,
    FIGURES_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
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

E2A_METRICS_PATH = (
    E2A_RUN_DIR
    / "test_metrics.json"
)

E2B_METRICS_PATH = (
    E2B_RUN_DIR
    / "test_metrics.json"
)

E2C_METRICS_PATH = (
    E2C_RUN_DIR
    / "test_metrics.json"
)

E2C_PER_ROI_PATH = (
    E2C_RUN_DIR
    / "test_per_roi_metrics.csv"
)

required_paths = [
    TRACK_ROOT,
    PHASE5_ROOT,
    PHASE6_ROOT,
    SPLIT_PATH,
    NORM_STATS_PATH,
    E2A_METRICS_PATH,
    E2B_METRICS_PATH,
    E2C_METRICS_PATH,
    E2C_PER_ROI_PATH,
]

for required_path in required_paths:
    if not required_path.exists():
        raise FileNotFoundError(
            required_path
        )

print("\nAll required project assets found.")


# ------------------------------------------------------------
# 4. Output paths
# ------------------------------------------------------------
CONFIG_PATH = (
    E2D_RUN_DIR
    / "training_config.json"
)

BEST_MODEL_PATH = (
    E2D_RUN_DIR
    / "best_model.pt"
)

LAST_MODEL_PATH = (
    E2D_RUN_DIR
    / "last_model.pt"
)

HISTORY_PATH = (
    E2D_RUN_DIR
    / "training_history.csv"
)

TEST_METRICS_PATH = (
    E2D_RUN_DIR
    / "test_metrics.json"
)

TEST_PER_ROI_PATH = (
    E2D_RUN_DIR
    / "test_per_roi_metrics.csv"
)

VAL_PER_ROI_PATH = (
    E2D_RUN_DIR
    / "best_val_per_roi_metrics.csv"
)

EXPERIMENT_SUMMARY_PATH = (
    E2D_RUN_DIR
    / "experiment_summary.json"
)

COMPARISON_PATH = (
    TABLES_DIR
    / "phase6_protocolA_E2a_E2b_E2c_E2d_comparison.csv"
)

ROI_BIAS_COMPARISON_PATH = (
    TABLES_DIR
    / "phase6_E2c_vs_E2d_roi_bias_comparison.csv"
)

TRAINING_FIGURE_PATH = (
    FIGURES_DIR
    / "phase6_E2d_training_history.png"
)

VALIDATION_FIGURE_PATH = (
    FIGURES_DIR
    / "phase6_E2d_validation_metrics.png"
)

ROI_BIAS_FIGURE_PATH = (
    FIGURES_DIR
    / "phase6_E2c_vs_E2d_roi_bias.png"
)

COMPLETION_MANIFEST_PATH = (
    PHASE6_REPORT_DIR
    / "phase6_E2d_completion_manifest.json"
)


# ------------------------------------------------------------
# 5. Load split and normalization statistics
# ------------------------------------------------------------
split_df = pd.read_csv(
    SPLIT_PATH
)

with open(
    NORM_STATS_PATH,
    "r",
    encoding="utf-8",
) as file:
    global_norm_stats = json.load(
        file
    )

split_counts = (
    split_df["split"]
    .value_counts()
    .to_dict()
)

print("\nProtocol-A split:")
print(split_counts)

assert split_counts.get("train") == 107
assert split_counts.get("val") == 27
assert split_counts.get("test") == 25


# ------------------------------------------------------------
# 6. Fixed ROI mapping
# ------------------------------------------------------------
ROI_NAMES = sorted(
    split_df["roi_id"]
    .astype(str)
    .unique()
    .tolist()
)

ROI_TO_INDEX = {
    roi_name: index
    for index, roi_name
    in enumerate(ROI_NAMES)
}

INDEX_TO_ROI = {
    index: roi_name
    for roi_name, index
    in ROI_TO_INDEX.items()
}

NUM_ROIS = len(
    ROI_TO_INDEX
)

print("\nROI mapping:")
print(
    json.dumps(
        ROI_TO_INDEX,
        indent=2,
    )
)

assert NUM_ROIS == 4


# ------------------------------------------------------------
# 7. Experiment configuration
# ------------------------------------------------------------
CONFIG = {
    "phase": "Phase-6",
    "experiment_id": "E2d_domain_aware_dual_scale_film",
    "model": "E2dDomainAwareDualScaleResidualUNet",
    "epochs": 80,
    "batch_size": 2,
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "scheduler": "CosineAnnealingLR",
    "eta_min": 1e-5,
    "lambda_slope": 0.5,
    "base_channels": 32,
    "dropout": 0.05,
    "amp": AMP_ENABLED,
    "gradient_clip_norm": 5.0,
    "checkpoint_selection": "lowest validation MAE",
    "input_channels": 11,
    "num_rois": NUM_ROIS,
    "roi_embedding_dim": 16,
    "film_location": "bottleneck",
    "film_initialization": "zero_identity",
    "seed": SEED,
    "train_patches": 107,
    "validation_patches": 27,
    "test_patches": 25,
    "elevation_mode": "dual_scale_global_plus_patch_local",
    "roi_mapping": ROI_TO_INDEX,
    "controlled_change": {
        "E2c": (
            "11-channel dual-scale U-Net without "
            "explicit ROI conditioning"
        ),
        "E2d": (
            "same 11-channel U-Net with ROI embedding "
            "and bottleneck FiLM modulation"
        ),
    },
    "input_layout": [
        "global_normalized_srtm",
        "patch_local_normalized_srtm",
        "dzdx",
        "dzdy",
        "laplacian",
        "naip_R",
        "naip_G",
        "naip_B",
        "naip_NIR",
        "ndwi_like",
        "ndvi_like",
    ],
    "architecture_reconstruction": {
        "normalization": "GroupNorm",
        "groups": 8,
        "activation": "SiLU",
        "decoder_upsampling": "bilinear",
        "align_corners": False,
        "dropout": 0.05,
        "source_status": (
            "Reconstructed from E2a checkpoint; "
            "original source unavailable"
        ),
    },
    "protocol_scope": (
        "Known-domain pooled spatial evaluation. "
        "ROI identity is available at inference."
    ),
    "split_path": str(
        SPLIT_PATH
    ),
    "normalization_source": str(
        NORM_STATS_PATH
    ),
}

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        CONFIG,
        file,
        indent=2,
    )


# ------------------------------------------------------------
# 8. Dual-scale domain-aware dataset
# ------------------------------------------------------------
class ProtocolADomainAwareDualScaleDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        split_name,
        norm_stats,
        roi_to_index,
    ):
        self.df = (
            dataframe[
                dataframe["split"]
                == split_name
            ]
            .reset_index(drop=True)
            .copy()
        )

        self.split_name = split_name
        self.roi_to_index = (
            roi_to_index
        )

        self.x_mean = np.asarray(
            norm_stats["x_mean"],
            dtype=np.float32,
        )[:, None, None]

        self.x_std = np.asarray(
            norm_stats["x_std"],
            dtype=np.float32,
        )[:, None, None]

        self.y_mean = np.float32(
            norm_stats["y_mean"]
        )

        self.y_std = np.float32(
            norm_stats["y_std"]
        )

    def __len__(self):
        return len(
            self.df
        )

    def __getitem__(
        self,
        index,
    ):
        row = self.df.iloc[
            index
        ]

        patch_path = Path(
            row["patch_file"]
        )

        if not patch_path.exists():
            raise FileNotFoundError(
                patch_path
            )

        with np.load(
            patch_path,
            allow_pickle=True,
        ) as data:

            x_raw = data["x"].astype(
                np.float32
            )

            residual = data[
                "residual"
            ].astype(
                np.float32
            )

            dep3 = data[
                "dep3"
            ].astype(
                np.float32
            )

            srtm_bc = data[
                "srtm_bc"
            ].astype(
                np.float32
            )

            stored_valid = data[
                "valid"
            ].astype(
                bool
            )

            roi_id = str(
                data["roi_id"]
            )

        if roi_id not in self.roi_to_index:
            raise KeyError(
                f"Unknown ROI: {roi_id}"
            )

        roi_index = (
            self.roi_to_index[
                roi_id
            ]
        )

        # Exact recovered validity rule
        finite_x_all = np.isfinite(
            x_raw
        ).all(axis=0)

        valid = (
            stored_valid
            & finite_x_all
        )

        # Global normalization
        x_global = (
            x_raw
            - self.x_mean
        ) / np.maximum(
            self.x_std,
            1e-6,
        )

        # Patch-local SRTM normalization
        local_values = (
            x_raw[0][valid]
        )

        if local_values.size == 0:
            local_mean = float(
                self.x_mean[
                    0, 0, 0
                ]
            )

            local_std = float(
                self.x_std[
                    0, 0, 0
                ]
            )
        else:
            local_mean = float(
                np.mean(
                    local_values
                )
            )

            local_std = float(
                np.std(
                    local_values
                )
            )

        if (
            not np.isfinite(
                local_std
            )
            or local_std < 1e-6
        ):
            local_std = 1.0

        local_srtm = (
            x_raw[0]
            - local_mean
        ) / local_std

        # 11-channel E2c representation
        x_dual = np.concatenate(
            [
                x_global[0:1],
                local_srtm[None],
                x_global[1:10],
            ],
            axis=0,
        )

        # Target remains globally normalized
        y_norm = (
            residual
            - self.y_mean
        ) / max(
            float(
                self.y_std
            ),
            1e-6,
        )

        x_dual = np.nan_to_num(
            x_dual,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(
            np.float32
        )

        y_norm = np.nan_to_num(
            y_norm,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(
            np.float32
        )

        dep3 = np.nan_to_num(
            dep3,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(
            np.float32
        )

        srtm_bc = np.nan_to_num(
            srtm_bc,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(
            np.float32
        )

        valid = valid.astype(
            np.float32
        )

        return {
            "x": torch.from_numpy(
                x_dual
            ),
            "y_norm": torch.from_numpy(
                y_norm[None]
            ),
            "dep3": torch.from_numpy(
                dep3[None]
            ),
            "srtm_bc": torch.from_numpy(
                srtm_bc[None]
            ),
            "valid": torch.from_numpy(
                valid[None]
            ),
            "roi_index": torch.tensor(
                roi_index,
                dtype=torch.long,
            ),
            "roi_id": roi_id,
            "patch_file": str(
                patch_path
            ),
            "local_srtm_mean": (
                torch.tensor(
                    local_mean,
                    dtype=torch.float32,
                )
            ),
            "local_srtm_std": (
                torch.tensor(
                    local_std,
                    dtype=torch.float32,
                )
            ),
        }


train_dataset = (
    ProtocolADomainAwareDualScaleDataset(
        split_df,
        "train",
        global_norm_stats,
        ROI_TO_INDEX,
    )
)

val_dataset = (
    ProtocolADomainAwareDualScaleDataset(
        split_df,
        "val",
        global_norm_stats,
        ROI_TO_INDEX,
    )
)

test_dataset = (
    ProtocolADomainAwareDualScaleDataset(
        split_df,
        "test",
        global_norm_stats,
        ROI_TO_INDEX,
    )
)

train_generator = (
    torch.Generator()
)

train_generator.manual_seed(
    SEED
)

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG[
        "batch_size"
    ],
    shuffle=True,
    generator=train_generator,
    num_workers=0,
    pin_memory=AMP_ENABLED,
    drop_last=False,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG[
        "batch_size"
    ],
    shuffle=False,
    num_workers=0,
    pin_memory=AMP_ENABLED,
    drop_last=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=CONFIG[
        "batch_size"
    ],
    shuffle=False,
    num_workers=0,
    pin_memory=AMP_ENABLED,
    drop_last=False,
)

print("\nDataset sizes:")
print(
    "Train:",
    len(train_dataset),
)
print(
    "Val  :",
    len(val_dataset),
)
print(
    "Test :",
    len(test_dataset),
)


# ------------------------------------------------------------
# 9. Dataset sanity checks
# ------------------------------------------------------------
first_batch = next(
    iter(train_loader)
)

print("\nFirst batch:")
print(
    "Input shape :",
    tuple(
        first_batch[
            "x"
        ].shape
    ),
)
print(
    "ROI indices:",
    first_batch[
        "roi_index"
    ].tolist(),
)
print(
    "Input finite:",
    bool(
        torch.isfinite(
            first_batch["x"]
        ).all()
    ),
)
print(
    "Target finite:",
    bool(
        torch.isfinite(
            first_batch[
                "y_norm"
            ]
        ).all()
    ),
)

assert (
    first_batch["x"].shape[1]
    == 11
)

assert torch.isfinite(
    first_batch["x"]
).all()

assert torch.isfinite(
    first_batch["y_norm"]
).all()

assert (
    first_batch[
        "roi_index"
    ].min()
    >= 0
)

assert (
    first_batch[
        "roi_index"
    ].max()
    < NUM_ROIS
)


def count_validity(
    loader,
):
    valid_pixels = 0
    valid_slope_pairs = 0

    for batch in loader:
        valid = batch[
            "valid"
        ]

        valid_pixels += int(
            valid.sum().item()
        )

        valid_x = (
            valid[:, :, :, 1:]
            * valid[:, :, :, :-1]
        )

        valid_y = (
            valid[:, :, 1:, :]
            * valid[:, :, :-1, :]
        )

        valid_slope_pairs += int(
            valid_x.sum().item()
            + valid_y.sum().item()
        )

    return (
        valid_pixels,
        valid_slope_pairs,
    )


test_valid_pixels, test_valid_slope_pairs = (
    count_validity(
        test_loader
    )
)

print("\nRecovered test counts:")
print(
    "Valid pixels     :",
    f"{test_valid_pixels:,}",
)
print(
    "Valid slope pairs:",
    f"{test_valid_slope_pairs:,}",
)

assert (
    test_valid_pixels
    == 1_627_964
)

assert (
    test_valid_slope_pairs
    == 3_243_153
)


# ------------------------------------------------------------
# 10. Model components
# ------------------------------------------------------------
def make_norm(
    channels,
):
    return nn.GroupNorm(
        num_groups=8,
        num_channels=channels,
        affine=True,
    )


class ResidualBlock(
    nn.Module
):

    def __init__(
        self,
        in_channels,
        out_channels,
        dropout,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.norm1 = make_norm(
            out_channels
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.norm2 = make_norm(
            out_channels
        )

        self.activation = nn.SiLU(
            inplace=False
        )

        self.dropout = nn.Dropout2d(
            dropout
        )

        self.skip = (
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            )
            if in_channels
            != out_channels
            else nn.Identity()
        )

    def forward(
        self,
        x,
    ):
        identity = self.skip(
            x
        )

        output = self.conv1(
            x
        )
        output = self.norm1(
            output
        )
        output = self.activation(
            output
        )
        output = self.dropout(
            output
        )

        output = self.conv2(
            output
        )
        output = self.norm2(
            output
        )

        output = (
            output
            + identity
        )

        output = self.activation(
            output
        )

        return output


class DownBlock(
    nn.Module
):

    def __init__(
        self,
        in_channels,
        out_channels,
        dropout,
    ):
        super().__init__()

        self.downsample = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )

        self.block = ResidualBlock(
            out_channels,
            out_channels,
            dropout,
        )

    def forward(
        self,
        x,
    ):
        return self.block(
            self.downsample(x)
        )


class UpBlock(
    nn.Module
):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        dropout,
    ):
        super().__init__()

        self.reduce = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

        self.block = ResidualBlock(
            out_channels
            + skip_channels,
            out_channels,
            dropout,
        )

    def forward(
        self,
        x,
        skip,
    ):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = self.reduce(
            x
        )

        x = torch.cat(
            [x, skip],
            dim=1,
        )

        return self.block(
            x
        )


# ------------------------------------------------------------
# 11. ROI-FiLM module
# ------------------------------------------------------------
class ROIFiLM(
    nn.Module
):

    def __init__(
        self,
        num_rois,
        embedding_dim,
        feature_channels,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=num_rois,
            embedding_dim=embedding_dim,
        )

        self.to_gamma_beta = (
            nn.Linear(
                embedding_dim,
                feature_channels * 2,
                bias=True,
            )
        )

        # Identity initialization:
        # gamma = 0 and beta = 0 at initialization.
        nn.init.zeros_(
            self.to_gamma_beta.weight
        )

        nn.init.zeros_(
            self.to_gamma_beta.bias
        )

    def forward(
        self,
        features,
        roi_index,
    ):
        embedding = self.embedding(
            roi_index
        )

        gamma_beta = (
            self.to_gamma_beta(
                embedding
            )
        )

        gamma, beta = torch.chunk(
            gamma_beta,
            chunks=2,
            dim=1,
        )

        gamma = gamma[
            :, :, None, None
        ]

        beta = beta[
            :, :, None, None
        ]

        return (
            features
            * (1.0 + gamma)
            + beta
        )


# ------------------------------------------------------------
# 12. E2d model
# ------------------------------------------------------------
class E2dDomainAwareDualScaleResidualUNet(
    nn.Module
):

    def __init__(
        self,
        input_channels=11,
        base_channels=32,
        dropout=0.05,
        num_rois=4,
        roi_embedding_dim=16,
    ):
        super().__init__()

        base = base_channels

        self.encoder1 = (
            ResidualBlock(
                input_channels,
                base,
                dropout,
            )
        )

        self.encoder2 = (
            DownBlock(
                base,
                base * 2,
                dropout,
            )
        )

        self.encoder3 = (
            DownBlock(
                base * 2,
                base * 4,
                dropout,
            )
        )

        self.encoder4 = (
            DownBlock(
                base * 4,
                base * 8,
                dropout,
            )
        )

        self.bottleneck = (
            ResidualBlock(
                base * 8,
                base * 8,
                dropout,
            )
        )

        self.decoder3 = (
            UpBlock(
                base * 8,
                base * 4,
                base * 4,
                dropout,
            )
        )

        self.decoder2 = (
            UpBlock(
                base * 4,
                base * 2,
                base * 2,
                dropout,
            )
        )

        self.decoder1 = (
            UpBlock(
                base * 2,
                base,
                base,
                dropout,
            )
        )

        self.output_head = nn.Sequential(
            nn.Conv2d(
                base,
                base,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.SiLU(
                inplace=False
            ),
            nn.Conv2d(
                base,
                1,
                kernel_size=1,
                bias=True,
            ),
        )

        # Construct ROI-FiLM last so all E2c-compatible layers
        # consume the same RNG sequence as in E2c.
        self.roi_film = ROIFiLM(
            num_rois=num_rois,
            embedding_dim=(
                roi_embedding_dim
            ),
            feature_channels=(
                base * 8
            ),
        )

    def forward(
        self,
        x,
        roi_index,
    ):
        e1 = self.encoder1(
            x
        )

        e2 = self.encoder2(
            e1
        )

        e3 = self.encoder3(
            e2
        )

        e4 = self.encoder4(
            e3
        )

        bottleneck = (
            self.bottleneck(
                e4
            )
        )

        bottleneck = (
            self.roi_film(
                bottleneck,
                roi_index,
            )
        )

        d3 = self.decoder3(
            bottleneck,
            e3,
        )

        d2 = self.decoder2(
            d3,
            e2,
        )

        d1 = self.decoder1(
            d2,
            e1,
        )

        return self.output_head(
            d1
        )


model = (
    E2dDomainAwareDualScaleResidualUNet(
        input_channels=11,
        base_channels=CONFIG[
            "base_channels"
        ],
        dropout=CONFIG[
            "dropout"
        ],
        num_rois=NUM_ROIS,
        roi_embedding_dim=CONFIG[
            "roi_embedding_dim"
        ],
    )
    .to(DEVICE)
)

MODEL_PARAMETERS = sum(
    parameter.numel()
    for parameter
    in model.parameters()
)

# E2c parameters:
# 3,807,489
#
# Added E2d parameters:
# ROI embedding:
#   4 × 16 = 64
#
# FiLM linear:
#   16 × (2 × 256) + (2 × 256)
#   = 8192 + 512
#   = 8704
#
# Total addition = 8768
EXPECTED_PARAMETERS = (
    3_807_489
    + 64
    + 8_704
)

print(
    "\nModel parameters:",
    f"{MODEL_PARAMETERS:,}",
)

print(
    "Expected parameters:",
    f"{EXPECTED_PARAMETERS:,}",
)

assert (
    MODEL_PARAMETERS
    == EXPECTED_PARAMETERS
)

CONFIG[
    "model_parameters"
] = MODEL_PARAMETERS

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        CONFIG,
        file,
        indent=2,
    )


# ------------------------------------------------------------
# 13. Verify zero-initialized FiLM
# ------------------------------------------------------------
with torch.no_grad():
    test_features = torch.randn(
        2,
        256,
        16,
        16,
        device=DEVICE,
    )

    test_roi = torch.tensor(
        [0, 1],
        dtype=torch.long,
        device=DEVICE,
    )

    film_output = model.roi_film(
        test_features,
        test_roi,
    )

    max_initial_difference = float(
        torch.max(
            torch.abs(
                film_output
                - test_features
            )
        ).item()
    )

print(
    "Initial FiLM identity error:",
    max_initial_difference,
)

assert (
    max_initial_difference
    < 1e-7
)


# ------------------------------------------------------------
# 14. Loss functions
# ------------------------------------------------------------
def masked_l1_loss(
    prediction,
    target,
    valid,
):
    denominator = torch.clamp(
        valid.sum(),
        min=1.0,
    )

    numerator = (
        torch.abs(
            prediction
            - target
        )
        * valid
    ).sum()

    return (
        numerator
        / denominator
    )


def masked_slope_loss(
    prediction,
    target,
    valid,
):
    valid_x = (
        valid[:, :, :, 1:]
        * valid[:, :, :, :-1]
    )

    valid_y = (
        valid[:, :, 1:, :]
        * valid[:, :, :-1, :]
    )

    pred_dx = (
        prediction[:, :, :, 1:]
        - prediction[:, :, :, :-1]
    )

    target_dx = (
        target[:, :, :, 1:]
        - target[:, :, :, :-1]
    )

    pred_dy = (
        prediction[:, :, 1:, :]
        - prediction[:, :, :-1, :]
    )

    target_dy = (
        target[:, :, 1:, :]
        - target[:, :, :-1, :]
    )

    numerator = (
        (
            torch.abs(
                pred_dx
                - target_dx
            )
            * valid_x
        ).sum()
        +
        (
            torch.abs(
                pred_dy
                - target_dy
            )
            * valid_y
        ).sum()
    )

    denominator = torch.clamp(
        valid_x.sum()
        + valid_y.sum(),
        min=1.0,
    )

    return (
        numerator
        / denominator
    )


# ------------------------------------------------------------
# 15. Evaluation function
# ------------------------------------------------------------
@torch.no_grad()
def evaluate_model(
    model,
    loader,
    return_per_roi=False,
):
    model.eval()

    y_mean = float(
        global_norm_stats[
            "y_mean"
        ]
    )

    y_std = float(
        global_norm_stats[
            "y_std"
        ]
    )

    aggregate = {
        "absolute_error": 0.0,
        "squared_error": 0.0,
        "signed_error": 0.0,
        "valid_pixels": 0.0,
        "slope_absolute_error": 0.0,
        "valid_slope_pairs": 0.0,
    }

    per_roi = {}

    total_loss_sum = 0.0
    residual_loss_sum = 0.0
    slope_loss_sum = 0.0
    batch_count = 0

    for batch in loader:
        x = batch[
            "x"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        roi_index = batch[
            "roi_index"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        y_norm = batch[
            "y_norm"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        dep3 = batch[
            "dep3"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        srtm_bc = batch[
            "srtm_bc"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        valid = batch[
            "valid"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        roi_ids = batch[
            "roi_id"
        ]

        autocast_context = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            )
            if AMP_ENABLED
            else nullcontext()
        )

        with autocast_context:
            pred_y_norm = model(
                x,
                roi_index,
            )

            residual_loss = (
                masked_l1_loss(
                    pred_y_norm,
                    y_norm,
                    valid,
                )
            )

            slope_loss = (
                masked_slope_loss(
                    pred_y_norm,
                    y_norm,
                    valid,
                )
            )

            total_loss = (
                residual_loss
                + CONFIG[
                    "lambda_slope"
                ]
                * slope_loss
            )

        pred_residual = (
            pred_y_norm.float()
            * y_std
            + y_mean
        )

        pred_dem = (
            srtm_bc
            + pred_residual
        )

        error = (
            pred_dem
            - dep3
        )

        total_loss_sum += float(
            total_loss.item()
        )

        residual_loss_sum += float(
            residual_loss.item()
        )

        slope_loss_sum += float(
            slope_loss.item()
        )

        batch_count += 1

        for sample_index in range(
            x.shape[0]
        ):
            sample_error = error[
                sample_index:
                sample_index + 1
            ]

            sample_prediction = pred_dem[
                sample_index:
                sample_index + 1
            ]

            sample_target = dep3[
                sample_index:
                sample_index + 1
            ]

            sample_valid = valid[
                sample_index:
                sample_index + 1
            ]

            roi_id = roi_ids[
                sample_index
            ]

            valid_count = float(
                sample_valid.sum().item()
            )

            absolute_error = float(
                (
                    torch.abs(
                        sample_error
                    )
                    * sample_valid
                ).sum().item()
            )

            squared_error = float(
                (
                    sample_error.square()
                    * sample_valid
                ).sum().item()
            )

            signed_error = float(
                (
                    sample_error
                    * sample_valid
                ).sum().item()
            )

            valid_x = (
                sample_valid[
                    :, :, :, 1:
                ]
                * sample_valid[
                    :, :, :, :-1
                ]
            )

            valid_y = (
                sample_valid[
                    :, :, 1:, :
                ]
                * sample_valid[
                    :, :, :-1, :
                ]
            )

            pred_dx = (
                sample_prediction[
                    :, :, :, 1:
                ]
                - sample_prediction[
                    :, :, :, :-1
                ]
            )

            target_dx = (
                sample_target[
                    :, :, :, 1:
                ]
                - sample_target[
                    :, :, :, :-1
                ]
            )

            pred_dy = (
                sample_prediction[
                    :, :, 1:, :
                ]
                - sample_prediction[
                    :, :, :-1, :
                ]
            )

            target_dy = (
                sample_target[
                    :, :, 1:, :
                ]
                - sample_target[
                    :, :, :-1, :
                ]
            )

            slope_absolute_error = float(
                (
                    torch.abs(
                        pred_dx
                        - target_dx
                    )
                    * valid_x
                ).sum().item()
                +
                (
                    torch.abs(
                        pred_dy
                        - target_dy
                    )
                    * valid_y
                ).sum().item()
            )

            slope_count = float(
                valid_x.sum().item()
                + valid_y.sum().item()
            )

            aggregate[
                "absolute_error"
            ] += absolute_error

            aggregate[
                "squared_error"
            ] += squared_error

            aggregate[
                "signed_error"
            ] += signed_error

            aggregate[
                "valid_pixels"
            ] += valid_count

            aggregate[
                "slope_absolute_error"
            ] += slope_absolute_error

            aggregate[
                "valid_slope_pairs"
            ] += slope_count

            if roi_id not in per_roi:
                per_roi[
                    roi_id
                ] = {
                    "absolute_error": 0.0,
                    "squared_error": 0.0,
                    "signed_error": 0.0,
                    "valid_pixels": 0.0,
                    "slope_absolute_error": 0.0,
                    "valid_slope_pairs": 0.0,
                    "patches": 0,
                }

            record = per_roi[
                roi_id
            ]

            record[
                "absolute_error"
            ] += absolute_error

            record[
                "squared_error"
            ] += squared_error

            record[
                "signed_error"
            ] += signed_error

            record[
                "valid_pixels"
            ] += valid_count

            record[
                "slope_absolute_error"
            ] += slope_absolute_error

            record[
                "valid_slope_pairs"
            ] += slope_count

            record[
                "patches"
            ] += 1

    metrics = {
        "mae": (
            aggregate[
                "absolute_error"
            ]
            / aggregate[
                "valid_pixels"
            ]
        ),
        "rmse": math.sqrt(
            aggregate[
                "squared_error"
            ]
            / aggregate[
                "valid_pixels"
            ]
        ),
        "bias": (
            aggregate[
                "signed_error"
            ]
            / aggregate[
                "valid_pixels"
            ]
        ),
        "slope_mae": (
            aggregate[
                "slope_absolute_error"
            ]
            / aggregate[
                "valid_slope_pairs"
            ]
        ),
        "valid_pixels": int(
            aggregate[
                "valid_pixels"
            ]
        ),
        "valid_slope_pairs": int(
            aggregate[
                "valid_slope_pairs"
            ]
        ),
        "total_loss": (
            total_loss_sum
            / max(
                batch_count,
                1,
            )
        ),
        "residual_loss": (
            residual_loss_sum
            / max(
                batch_count,
                1,
            )
        ),
        "slope_loss": (
            slope_loss_sum
            / max(
                batch_count,
                1,
            )
        ),
    }

    if not return_per_roi:
        return metrics

    roi_rows = []

    for roi_id, record in per_roi.items():
        roi_rows.append({
            "roi_id": roi_id,
            "patches": record[
                "patches"
            ],
            "mae": (
                record[
                    "absolute_error"
                ]
                / record[
                    "valid_pixels"
                ]
            ),
            "rmse": math.sqrt(
                record[
                    "squared_error"
                ]
                / record[
                    "valid_pixels"
                ]
            ),
            "bias": (
                record[
                    "signed_error"
                ]
                / record[
                    "valid_pixels"
                ]
            ),
            "abs_bias": abs(
                record[
                    "signed_error"
                ]
                / record[
                    "valid_pixels"
                ]
            ),
            "slope_mae": (
                record[
                    "slope_absolute_error"
                ]
                / record[
                    "valid_slope_pairs"
                ]
            ),
            "valid_pixels": int(
                record[
                    "valid_pixels"
                ]
            ),
            "valid_slope_pairs": int(
                record[
                    "valid_slope_pairs"
                ]
            ),
        })

    per_roi_df = (
        pd.DataFrame(
            roi_rows
        )
        .sort_values(
            "roi_id"
        )
        .reset_index(
            drop=True
        )
    )

    return (
        metrics,
        per_roi_df,
    )


# ------------------------------------------------------------
# 16. Optimizer, scheduler and AMP scaler
# ------------------------------------------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CONFIG[
        "learning_rate"
    ],
    weight_decay=CONFIG[
        "weight_decay"
    ],
)

scheduler = (
    torch.optim.lr_scheduler
    .CosineAnnealingLR(
        optimizer,
        T_max=CONFIG[
            "epochs"
        ],
        eta_min=CONFIG[
            "eta_min"
        ],
    )
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=AMP_ENABLED,
)


# ------------------------------------------------------------
# 17. Train E2d
# ------------------------------------------------------------
best_val_mae = float(
    "inf"
)

best_epoch = None
history_rows = []

training_start = time.time()

print("\n" + "=" * 118)
print("STARTING E2d TRAINING")
print("=" * 118)

for epoch_index in range(
    CONFIG["epochs"]
):
    epoch_number = (
        epoch_index + 1
    )

    epoch_start = time.time()

    model.train()

    train_total_sum = 0.0
    train_residual_sum = 0.0
    train_slope_sum = 0.0
    train_batch_count = 0

    for batch in train_loader:
        x = batch[
            "x"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        roi_index = batch[
            "roi_index"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        y_norm = batch[
            "y_norm"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        valid = batch[
            "valid"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        autocast_context = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            )
            if AMP_ENABLED
            else nullcontext()
        )

        with autocast_context:
            prediction = model(
                x,
                roi_index,
            )

            residual_loss = (
                masked_l1_loss(
                    prediction,
                    y_norm,
                    valid,
                )
            )

            slope_loss = (
                masked_slope_loss(
                    prediction,
                    y_norm,
                    valid,
                )
            )

            total_loss = (
                residual_loss
                + CONFIG[
                    "lambda_slope"
                ]
                * slope_loss
            )

        if not torch.isfinite(
            total_loss
        ):
            raise RuntimeError(
                "Non-finite E2d loss "
                f"at epoch {epoch_number}"
            )

        scaler.scale(
            total_loss
        ).backward()

        scaler.unscale_(
            optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=CONFIG[
                "gradient_clip_norm"
            ],
        )

        scaler.step(
            optimizer
        )

        scaler.update()

        train_total_sum += float(
            total_loss.item()
        )

        train_residual_sum += float(
            residual_loss.item()
        )

        train_slope_sum += float(
            slope_loss.item()
        )

        train_batch_count += 1

    train_total_loss = (
        train_total_sum
        / train_batch_count
    )

    train_residual_loss = (
        train_residual_sum
        / train_batch_count
    )

    train_slope_loss = (
        train_slope_sum
        / train_batch_count
    )

    val_metrics = evaluate_model(
        model,
        val_loader,
        return_per_roi=False,
    )

    current_lr = (
        optimizer
        .param_groups[0]["lr"]
    )

    epoch_seconds = (
        time.time()
        - epoch_start
    )

    history_row = {
        "epoch": epoch_number,
        "lr": current_lr,
        "train_total_loss": (
            train_total_loss
        ),
        "train_residual_loss": (
            train_residual_loss
        ),
        "train_slope_loss": (
            train_slope_loss
        ),
        "val_total_loss": (
            val_metrics[
                "total_loss"
            ]
        ),
        "val_residual_loss": (
            val_metrics[
                "residual_loss"
            ]
        ),
        "val_slope_loss": (
            val_metrics[
                "slope_loss"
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
        "val_slope_mae": (
            val_metrics[
                "slope_mae"
            ]
        ),
        "epoch_seconds": (
            epoch_seconds
        ),
    }

    history_rows.append(
        history_row
    )

    pd.DataFrame(
        history_rows
    ).to_csv(
        HISTORY_PATH,
        index=False,
    )

    improved = (
        val_metrics[
            "mae"
        ]
        < best_val_mae
    )

    if improved:
        best_val_mae = float(
            val_metrics[
                "mae"
            ]
        )

        best_epoch = (
            epoch_number
        )

        torch.save(
            {
                "epoch": epoch_number,
                "model_name": CONFIG[
                    "model"
                ],
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "scheduler_state_dict": (
                    scheduler.state_dict()
                ),
                "scaler_state_dict": (
                    scaler.state_dict()
                ),
                "best_val_mae": (
                    best_val_mae
                ),
                "val_metrics": {
                    "mae": (
                        val_metrics[
                            "mae"
                        ]
                    ),
                    "rmse": (
                        val_metrics[
                            "rmse"
                        ]
                    ),
                    "bias": (
                        val_metrics[
                            "bias"
                        ]
                    ),
                    "slope_mae": (
                        val_metrics[
                            "slope_mae"
                        ]
                    ),
                    "valid_pixels": (
                        val_metrics[
                            "valid_pixels"
                        ]
                    ),
                    "valid_slope_pairs": (
                        val_metrics[
                            "valid_slope_pairs"
                        ]
                    ),
                },
                "training_config": (
                    CONFIG
                ),
                "roi_mapping": (
                    ROI_TO_INDEX
                ),
            },
            BEST_MODEL_PATH,
        )

    scheduler.step()

    marker = (
        " *BEST*"
        if improved
        else ""
    )

    print(
        f"Epoch {epoch_number:03d}/"
        f"{CONFIG['epochs']} | "
        f"lr={current_lr:.6f} | "
        f"train={train_total_loss:.6f} "
        f"(res={train_residual_loss:.6f}, "
        f"slope={train_slope_loss:.6f}) | "
        f"val MAE={val_metrics['mae']:.6f}, "
        f"RMSE={val_metrics['rmse']:.6f}, "
        f"bias={val_metrics['bias']:.6f}, "
        f"slopeMAE="
        f"{val_metrics['slope_mae']:.6f} | "
        f"{epoch_seconds:.2f}s"
        f"{marker}"
    )


training_minutes = (
    time.time()
    - training_start
) / 60.0

torch.save(
    {
        "epoch": CONFIG[
            "epochs"
        ],
        "model_name": CONFIG[
            "model"
        ],
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "scaler_state_dict": (
            scaler.state_dict()
        ),
        "best_epoch": (
            best_epoch
        ),
        "best_val_mae": (
            best_val_mae
        ),
        "training_config": (
            CONFIG
        ),
        "roi_mapping": (
            ROI_TO_INDEX
        ),
    },
    LAST_MODEL_PATH,
)

print("\n" + "=" * 118)
print("E2d TRAINING COMPLETE")
print("=" * 118)
print(
    "Best epoch         :",
    best_epoch,
)
print(
    "Best validation MAE:",
    f"{best_val_mae:.6f}",
)
print(
    "Training minutes   :",
    f"{training_minutes:.3f}",
)


# ------------------------------------------------------------
# 18. Load best checkpoint
# ------------------------------------------------------------
best_checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=False,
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


# ------------------------------------------------------------
# 19. Final validation and test evaluation
# ------------------------------------------------------------
val_metrics, val_per_roi_df = (
    evaluate_model(
        model,
        val_loader,
        return_per_roi=True,
    )
)

test_metrics, test_per_roi_df = (
    evaluate_model(
        model,
        test_loader,
        return_per_roi=True,
    )
)

test_metrics_output = {
    "experiment_id": (
        CONFIG[
            "experiment_id"
        ]
    ),
    "best_epoch": (
        best_epoch
    ),
    "test_mae": (
        test_metrics[
            "mae"
        ]
    ),
    "test_rmse": (
        test_metrics[
            "rmse"
        ]
    ),
    "test_bias": (
        test_metrics[
            "bias"
        ]
    ),
    "test_slope_mae": (
        test_metrics[
            "slope_mae"
        ]
    ),
    "macro_roi_mae": float(
        test_per_roi_df[
            "mae"
        ].mean()
    ),
    "mean_abs_roi_bias": float(
        test_per_roi_df[
            "abs_bias"
        ].mean()
    ),
    "max_abs_roi_bias": float(
        test_per_roi_df[
            "abs_bias"
        ].max()
    ),
    "valid_pixels": (
        test_metrics[
            "valid_pixels"
        ]
    ),
    "valid_slope_pairs": (
        test_metrics[
            "valid_slope_pairs"
        ]
    ),
}

with open(
    TEST_METRICS_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        test_metrics_output,
        file,
        indent=2,
    )

test_per_roi_df.to_csv(
    TEST_PER_ROI_PATH,
    index=False,
)

val_per_roi_df.to_csv(
    VAL_PER_ROI_PATH,
    index=False,
)


# ------------------------------------------------------------
# 20. Load E2a, E2b and E2c results
# ------------------------------------------------------------
with open(
    E2A_METRICS_PATH,
    "r",
    encoding="utf-8",
) as file:
    e2a_metrics = json.load(
        file
    )

with open(
    E2B_METRICS_PATH,
    "r",
    encoding="utf-8",
) as file:
    e2b_metrics = json.load(
        file
    )

with open(
    E2C_METRICS_PATH,
    "r",
    encoding="utf-8",
) as file:
    e2c_metrics = json.load(
        file
    )

e2c_per_roi_df = pd.read_csv(
    E2C_PER_ROI_PATH
)

e2c_per_roi_df[
    "abs_bias"
] = e2c_per_roi_df[
    "bias"
].abs()


# ------------------------------------------------------------
# 21. Overall comparison
# ------------------------------------------------------------
comparison_df = pd.DataFrame([
    {
        "Experiment": (
            "E2a_global_srtm"
        ),
        "Conditioning": (
            "Global elevation only"
        ),
        "Input_Channels": 10,
        "Params": 3_807_169,
        "Best_Epoch": 48,
        "Test_MAE": (
            e2a_metrics[
                "test_mae"
            ]
        ),
        "Test_RMSE": (
            e2a_metrics[
                "test_rmse"
            ]
        ),
        "Test_Bias": (
            e2a_metrics[
                "test_bias"
            ]
        ),
        "Test_Slope_MAE": (
            e2a_metrics[
                "test_slope_mae"
            ]
        ),
    },
    {
        "Experiment": (
            "E2b_local_srtm"
        ),
        "Conditioning": (
            "Local elevation only"
        ),
        "Input_Channels": 10,
        "Params": 3_807_169,
        "Best_Epoch": (
            e2b_metrics[
                "best_epoch"
            ]
        ),
        "Test_MAE": (
            e2b_metrics[
                "test_mae"
            ]
        ),
        "Test_RMSE": (
            e2b_metrics[
                "test_rmse"
            ]
        ),
        "Test_Bias": (
            e2b_metrics[
                "test_bias"
            ]
        ),
        "Test_Slope_MAE": (
            e2b_metrics[
                "test_slope_mae"
            ]
        ),
    },
    {
        "Experiment": (
            "E2c_dual_scale"
        ),
        "Conditioning": (
            "Global + local elevation"
        ),
        "Input_Channels": 11,
        "Params": 3_807_489,
        "Best_Epoch": (
            e2c_metrics[
                "best_epoch"
            ]
        ),
        "Test_MAE": (
            e2c_metrics[
                "test_mae"
            ]
        ),
        "Test_RMSE": (
            e2c_metrics[
                "test_rmse"
            ]
        ),
        "Test_Bias": (
            e2c_metrics[
                "test_bias"
            ]
        ),
        "Test_Slope_MAE": (
            e2c_metrics[
                "test_slope_mae"
            ]
        ),
    },
    {
        "Experiment": (
            "E2d_domain_film"
        ),
        "Conditioning": (
            "Global + local + ROI-FiLM"
        ),
        "Input_Channels": 11,
        "Params": (
            MODEL_PARAMETERS
        ),
        "Best_Epoch": (
            best_epoch
        ),
        "Test_MAE": (
            test_metrics[
                "mae"
            ]
        ),
        "Test_RMSE": (
            test_metrics[
                "rmse"
            ]
        ),
        "Test_Bias": (
            test_metrics[
                "bias"
            ]
        ),
        "Test_Slope_MAE": (
            test_metrics[
                "slope_mae"
            ]
        ),
    },
])

comparison_df.to_csv(
    COMPARISON_PATH,
    index=False,
)


# ------------------------------------------------------------
# 22. ROI-bias comparison
# ------------------------------------------------------------
roi_bias_comparison_df = (
    e2c_per_roi_df[
        [
            "roi_id",
            "mae",
            "rmse",
            "bias",
            "abs_bias",
            "slope_mae",
        ]
    ]
    .rename(
        columns={
            "mae": "E2c_MAE",
            "rmse": "E2c_RMSE",
            "bias": "E2c_Bias",
            "abs_bias": (
                "E2c_Abs_Bias"
            ),
            "slope_mae": (
                "E2c_Slope_MAE"
            ),
        }
    )
    .merge(
        test_per_roi_df[
            [
                "roi_id",
                "mae",
                "rmse",
                "bias",
                "abs_bias",
                "slope_mae",
            ]
        ].rename(
            columns={
                "mae": "E2d_MAE",
                "rmse": "E2d_RMSE",
                "bias": "E2d_Bias",
                "abs_bias": (
                    "E2d_Abs_Bias"
                ),
                "slope_mae": (
                    "E2d_Slope_MAE"
                ),
            }
        ),
        on="roi_id",
        how="inner",
    )
)

roi_bias_comparison_df[
    "Abs_Bias_Improvement"
] = (
    roi_bias_comparison_df[
        "E2c_Abs_Bias"
    ]
    - roi_bias_comparison_df[
        "E2d_Abs_Bias"
    ]
)

roi_bias_comparison_df.to_csv(
    ROI_BIAS_COMPARISON_PATH,
    index=False,
)


# ------------------------------------------------------------
# 23. Percentage comparisons
# ------------------------------------------------------------
def percent_improvement(
    baseline,
    candidate,
):
    return (
        (
            baseline
            - candidate
        )
        / baseline
        * 100.0
    )


e2d_vs_e2c = {
    "mae_improvement_pct": (
        percent_improvement(
            e2c_metrics[
                "test_mae"
            ],
            test_metrics[
                "mae"
            ],
        )
    ),
    "rmse_improvement_pct": (
        percent_improvement(
            e2c_metrics[
                "test_rmse"
            ],
            test_metrics[
                "rmse"
            ],
        )
    ),
    "slope_improvement_pct": (
        percent_improvement(
            e2c_metrics[
                "test_slope_mae"
            ],
            test_metrics[
                "slope_mae"
            ],
        )
    ),
    "mean_abs_roi_bias_improvement_pct": (
        percent_improvement(
            float(
                e2c_per_roi_df[
                    "abs_bias"
                ].mean()
            ),
            float(
                test_per_roi_df[
                    "abs_bias"
                ].mean()
            ),
        )
    ),
    "max_abs_roi_bias_improvement_pct": (
        percent_improvement(
            float(
                e2c_per_roi_df[
                    "abs_bias"
                ].max()
            ),
            float(
                test_per_roi_df[
                    "abs_bias"
                ].max()
            ),
        )
    ),
}


# ------------------------------------------------------------
# 24. Decision rule
# ------------------------------------------------------------
beats_e2c_mae = (
    test_metrics[
        "mae"
    ]
    < e2c_metrics[
        "test_mae"
    ]
)

beats_e2c_rmse = (
    test_metrics[
        "rmse"
    ]
    < e2c_metrics[
        "test_rmse"
    ]
)

beats_e2c_slope = (
    test_metrics[
        "slope_mae"
    ]
    < e2c_metrics[
        "test_slope_mae"
    ]
)

reduces_mean_roi_bias = (
    test_per_roi_df[
        "abs_bias"
    ].mean()
    < e2c_per_roi_df[
        "abs_bias"
    ].mean()
)

reduces_max_roi_bias = (
    test_per_roi_df[
        "abs_bias"
    ].max()
    < e2c_per_roi_df[
        "abs_bias"
    ].max()
)

if (
    beats_e2c_mae
    and reduces_mean_roi_bias
    and reduces_max_roi_bias
):
    decision = (
        "Retain E2d: ROI-FiLM improves test MAE "
        "and reduces both mean and maximum ROI-specific bias."
    )

elif (
    beats_e2c_mae
    and reduces_mean_roi_bias
):
    decision = (
        "Provisionally retain E2d: MAE and average "
        "ROI bias improve, but worst-case ROI bias remains."
    )

elif (
    reduces_mean_roi_bias
    and reduces_max_roi_bias
):
    decision = (
        "E2d improves domain-bias calibration but does not "
        "improve test MAE; retain E2c as the primary accuracy model."
    )

else:
    decision = (
        "Reject E2d as the primary model: ROI-FiLM does not "
        "produce a sufficient accuracy or domain-bias improvement."
    )


# ------------------------------------------------------------
# 25. Plots
# ------------------------------------------------------------
history_df = pd.read_csv(
    HISTORY_PATH
)

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history_df[
        "epoch"
    ],
    history_df[
        "train_total_loss"
    ],
    label="Train total loss",
)

plt.plot(
    history_df[
        "epoch"
    ],
    history_df[
        "val_total_loss"
    ],
    label="Validation total loss",
)

plt.xlabel(
    "Epoch"
)
plt.ylabel(
    "Normalized loss"
)
plt.title(
    "Phase-6 E2d Training History"
)
plt.legend()
plt.grid(
    alpha=0.25
)
plt.tight_layout()

plt.savefig(
    TRAINING_FIGURE_PATH,
    dpi=200,
    bbox_inches="tight",
)

plt.show()


plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history_df[
        "epoch"
    ],
    history_df[
        "val_mae"
    ],
    label="Validation MAE",
)

plt.plot(
    history_df[
        "epoch"
    ],
    history_df[
        "val_rmse"
    ],
    label="Validation RMSE",
)

plt.xlabel(
    "Epoch"
)
plt.ylabel(
    "Elevation error (m)"
)
plt.title(
    "Phase-6 E2d Validation Metrics"
)
plt.legend()
plt.grid(
    alpha=0.25
)
plt.tight_layout()

plt.savefig(
    VALIDATION_FIGURE_PATH,
    dpi=200,
    bbox_inches="tight",
)

plt.show()


plot_df = (
    roi_bias_comparison_df
    .set_index(
        "roi_id"
    )[
        [
            "E2c_Abs_Bias",
            "E2d_Abs_Bias",
        ]
    ]
)

plot_df.plot(
    kind="bar",
    figsize=(11, 6),
)

plt.xlabel(
    "ROI"
)
plt.ylabel(
    "Absolute vertical bias (m)"
)
plt.title(
    "Phase-6 E2c vs E2d ROI-Specific Bias"
)
plt.xticks(
    rotation=20,
    ha="right",
)
plt.grid(
    axis="y",
    alpha=0.25,
)
plt.tight_layout()

plt.savefig(
    ROI_BIAS_FIGURE_PATH,
    dpi=200,
    bbox_inches="tight",
)

plt.show()


# ------------------------------------------------------------
# 26. Summary and manifest
# ------------------------------------------------------------
experiment_summary = {
    "phase": "Phase-6",
    "experiment_id": (
        CONFIG[
            "experiment_id"
        ]
    ),
    "status": "completed",
    "model": CONFIG[
        "model"
    ],
    "model_parameters": (
        MODEL_PARAMETERS
    ),
    "roi_mapping": (
        ROI_TO_INDEX
    ),
    "best_epoch": (
        best_epoch
    ),
    "best_validation_metrics": {
        "mae": (
            val_metrics[
                "mae"
            ]
        ),
        "rmse": (
            val_metrics[
                "rmse"
            ]
        ),
        "bias": (
            val_metrics[
                "bias"
            ]
        ),
        "slope_mae": (
            val_metrics[
                "slope_mae"
            ]
        ),
    },
    "test_metrics": (
        test_metrics_output
    ),
    "comparison_with_E2c": (
        e2d_vs_e2c
    ),
    "decision": (
        decision
    ),
    "training_minutes": (
        training_minutes
    ),
    "limitations": [
        (
            "ROI identity is required at inference."
        ),
        (
            "This evaluates known-domain spatial generalization, "
            "not unseen-ROI transfer."
        ),
    ],
    "paths": {
        "run_dir": str(
            E2D_RUN_DIR
        ),
        "best_checkpoint": str(
            BEST_MODEL_PATH
        ),
        "last_checkpoint": str(
            LAST_MODEL_PATH
        ),
        "history": str(
            HISTORY_PATH
        ),
        "test_metrics": str(
            TEST_METRICS_PATH
        ),
        "test_per_roi": str(
            TEST_PER_ROI_PATH
        ),
        "validation_per_roi": str(
            VAL_PER_ROI_PATH
        ),
        "comparison_table": str(
            COMPARISON_PATH
        ),
        "roi_bias_comparison": str(
            ROI_BIAS_COMPARISON_PATH
        ),
        "training_figure": str(
            TRAINING_FIGURE_PATH
        ),
        "validation_figure": str(
            VALIDATION_FIGURE_PATH
        ),
        "roi_bias_figure": str(
            ROI_BIAS_FIGURE_PATH
        ),
    },
    "completed_at": (
        datetime.now().isoformat()
    ),
}

with open(
    EXPERIMENT_SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        experiment_summary,
        file,
        indent=2,
    )

completion_manifest = {
    "phase": "Phase-6",
    "stage": (
        "E2d_domain_aware_dual_scale_film"
    ),
    "status": "completed",
    "timestamp": (
        datetime.now().isoformat()
    ),
    "model": CONFIG[
        "model"
    ],
    "model_parameters": (
        MODEL_PARAMETERS
    ),
    "best_epoch": (
        best_epoch
    ),
    "best_validation_mae": (
        val_metrics[
            "mae"
        ]
    ),
    "test_metrics": {
        "mae": (
            test_metrics[
                "mae"
            ]
        ),
        "rmse": (
            test_metrics[
                "rmse"
            ]
        ),
        "bias": (
            test_metrics[
                "bias"
            ]
        ),
        "slope_mae": (
            test_metrics[
                "slope_mae"
            ]
        ),
        "mean_abs_roi_bias": (
            test_metrics_output[
                "mean_abs_roi_bias"
            ]
        ),
        "max_abs_roi_bias": (
            test_metrics_output[
                "max_abs_roi_bias"
            ]
        ),
    },
    "comparison_with_E2c": (
        e2d_vs_e2c
    ),
    "decision": (
        decision
    ),
    "training_minutes": (
        training_minutes
    ),
    "paths": (
        experiment_summary[
            "paths"
        ]
    ),
    "next_experiment": (
        "Select E2c or E2d, then evaluate a bias-aware "
        "checkpoint criterion or unseen-ROI protocol."
    ),
}

with open(
    COMPLETION_MANIFEST_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        completion_manifest,
        file,
        indent=2,
    )


# ------------------------------------------------------------
# 27. Final report
# ------------------------------------------------------------
print("\n" + "=" * 118)
print("PHASE-6 E2d COMPLETE")
print("=" * 118)

print("\nBest epoch:")
print(
    best_epoch
)

print("\nBest validation metrics:")
print(
    json.dumps(
        {
            "mae": (
                val_metrics[
                    "mae"
                ]
            ),
            "rmse": (
                val_metrics[
                    "rmse"
                ]
            ),
            "bias": (
                val_metrics[
                    "bias"
                ]
            ),
            "slope_mae": (
                val_metrics[
                    "slope_mae"
                ]
            ),
        },
        indent=2,
    )
)

print("\nTest metrics:")
print(
    json.dumps(
        test_metrics_output,
        indent=2,
    )
)

print(
    "\nE2a versus E2b versus "
    "E2c versus E2d:"
)

display(
    comparison_df
)

print("\nE2d improvement over E2c:")
print(
    f"MAE                 : "
    f"{e2d_vs_e2c['mae_improvement_pct']:+.3f}%"
)
print(
    f"RMSE                : "
    f"{e2d_vs_e2c['rmse_improvement_pct']:+.3f}%"
)
print(
    f"Slope MAE           : "
    f"{e2d_vs_e2c['slope_improvement_pct']:+.3f}%"
)
print(
    f"Mean abs ROI bias   : "
    f"{e2d_vs_e2c['mean_abs_roi_bias_improvement_pct']:+.3f}%"
)
print(
    f"Maximum abs ROI bias: "
    f"{e2d_vs_e2c['max_abs_roi_bias_improvement_pct']:+.3f}%"
)

print("\nDecision:")
print(
    decision
)

print("\nPer-ROI E2d test metrics:")
display(
    test_per_roi_df
)

print("\nE2c versus E2d ROI-bias comparison:")
display(
    roi_bias_comparison_df
)

print("\nSaved files:")
print("Best checkpoint :", BEST_MODEL_PATH)
print("Last checkpoint :", LAST_MODEL_PATH)
print("History         :", HISTORY_PATH)
print("Test metrics    :", TEST_METRICS_PATH)
print("Per-ROI metrics :", TEST_PER_ROI_PATH)
print("Comparison      :", COMPARISON_PATH)
print("ROI comparison  :", ROI_BIAS_COMPARISON_PATH)
print("Summary         :", EXPERIMENT_SUMMARY_PATH)
print("Manifest        :", COMPLETION_MANIFEST_PATH)

gc.collect()

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()


