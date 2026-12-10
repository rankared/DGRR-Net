from __future__ import annotations
from pathlib import Path
from contextlib import nullcontext
from typing import Any, Mapping, Dict
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math, random
class ProtocolADualScaleDataset(Dataset):

    def __init__(
        self,
        dataframe,
        split_name,
        norm_stats,
    ):
        self.df = (
            dataframe[
                dataframe["split"] == split_name
            ]
            .reset_index(drop=True)
            .copy()
        )

        self.split_name = split_name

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
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]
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

            dep3 = data["dep3"].astype(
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

        # Exact validity rule recovered from E2a
        finite_x_all = np.isfinite(
            x_raw
        ).all(axis=0)

        valid = (
            stored_valid
            & finite_x_all
        )

        # Global normalization of all original channels
        x_global = (
            x_raw - self.x_mean
        ) / np.maximum(
            self.x_std,
            1e-6,
        )

        # Patch-local SRTM normalization
        local_values = x_raw[0][
            valid
        ]

        if local_values.size == 0:

            local_mean = float(
                self.x_mean[0, 0, 0]
            )

            local_std = float(
                self.x_std[0, 0, 0]
            )

        else:

            local_mean = float(
                np.mean(local_values)
            )

            local_std = float(
                np.std(local_values)
            )

        if (
            not np.isfinite(local_std)
            or local_std < 1e-6
        ):
            local_std = 1.0

        local_srtm = (
            x_raw[0] - local_mean
        ) / local_std

        # 11-channel dual-scale tensor:
        # global SRTM + local SRTM + original channels 1–9
        x_dual = np.concatenate(
            [
                x_global[0:1],
                local_srtm[None],
                x_global[1:10],
            ],
            axis=0,
        )

        # Global residual target normalization
        y_norm = (
            residual - self.y_mean
        ) / max(
            float(self.y_std),
            1e-6,
        )

        # Sanitize invalid areas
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
            "roi_id": roi_id,
            "patch_file": str(
                patch_path
            ),
            "local_srtm_mean": torch.tensor(
                local_mean,
                dtype=torch.float32,
            ),
            "local_srtm_std": torch.tensor(
                local_std,
                dtype=torch.float32,
            ),
        }


def make_norm(channels):

    return nn.GroupNorm(
        num_groups=8,
        num_channels=channels,
        affine=True,
    )


class ResidualBlock(nn.Module):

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
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):

        identity = self.skip(x)

        output = self.conv1(x)
        output = self.norm1(output)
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
            output + identity
        )

        output = self.activation(
            output
        )

        return output


class DownBlock(nn.Module):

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

    def forward(self, x):

        return self.block(
            self.downsample(x)
        )


class UpBlock(nn.Module):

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

        x = self.reduce(x)

        x = torch.cat(
            [x, skip],
            dim=1,
        )

        return self.block(x)


class E2cDualScaleResidualUNet(nn.Module):

    def __init__(
        self,
        input_channels=11,
        base_channels=32,
        dropout=0.05,
    ):
        super().__init__()

        base = base_channels

        self.encoder1 = ResidualBlock(
            input_channels,
            base,
            dropout,
        )

        self.encoder2 = DownBlock(
            base,
            base * 2,
            dropout,
        )

        self.encoder3 = DownBlock(
            base * 2,
            base * 4,
            dropout,
        )

        self.encoder4 = DownBlock(
            base * 4,
            base * 8,
            dropout,
        )

        self.bottleneck = ResidualBlock(
            base * 8,
            base * 8,
            dropout,
        )

        self.decoder3 = UpBlock(
            base * 8,
            base * 4,
            base * 4,
            dropout,
        )

        self.decoder2 = UpBlock(
            base * 4,
            base * 2,
            base * 2,
            dropout,
        )

        self.decoder1 = UpBlock(
            base * 2,
            base,
            base,
            dropout,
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

    def forward(self, x):

        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        bottleneck = self.bottleneck(
            e4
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
            prediction - target
        ) * valid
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
                pred_dx - target_dx
            ) * valid_x
        ).sum()
        +
        (
            torch.abs(
                pred_dy - target_dy
            ) * valid_y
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

        x = batch["x"].to(
            DEVICE,
            non_blocking=True,
        )

        y_norm = batch[
            "y_norm"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        dep3 = batch["dep3"].to(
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

            pred_y_norm = model(x)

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
                        pred_dx - target_dx
                    ) * valid_x
                ).sum().item()
                +
                (
                    torch.abs(
                        pred_dy - target_dy
                    ) * valid_y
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

                per_roi[roi_id] = {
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

            record["patches"] += 1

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


# Phase-10 adapter. Extracted definitions above are unchanged.
VARIANTS = {'E2a':10, 'E2b':10, 'E2c':11, 'no_optical':11, 'no_derivatives':11}
ZERO = {'no_optical':(5,6,7,8,9,10), 'no_derivatives':(2,3,4)}

class CommonDataset(ProtocolADualScaleDataset):
    def __init__(self, dataframe, split_name, norm_stats, variant):
        if variant not in VARIANTS or split_name not in ('train','val'):
            raise ValueError('Only registered P1/P2 variants and train/val are permitted in this core')
        super().__init__(dataframe, split_name, norm_stats)
        self.variant = variant
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        x = sample['x']
        if self.variant == 'E2a':
            x = x[[0,*range(2,11)]]
        elif self.variant == 'E2b':
            x = x[1:]
        elif self.variant in ZERO:
            x = x.clone()
            x[list(ZERO[self.variant])] = 0
        sample['x'] = x.contiguous()
        sample['split_role'] = self.split_name
        return sample

def make_model(variant, cfg):
    return E2cDualScaleResidualUNet(input_channels=VARIANTS[variant], base_channels=cfg['base_channels'], dropout=cfg['dropout'])

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_loaders(df, norm, variant, seed, cfg):
    train = CommonDataset(df,'train',norm,variant)
    val = CommonDataset(df,'val',norm,variant)
    generator = torch.Generator().manual_seed(seed)
    # Separate val generator prevents validation iterator setup changing train RNG.
    vg = torch.Generator().manual_seed(seed)
    kwargs = dict(batch_size=cfg['batch_size'],num_workers=cfg['num_workers'],pin_memory=cfg['amp'],drop_last=cfg['drop_last'])
    return DataLoader(train,shuffle=True,generator=generator,**kwargs), DataLoader(val,shuffle=False,generator=vg,**kwargs)

def make_optimization(model,cfg):
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=cfg['eta_min'])
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'])
    return opt,scheduler,scaler

def loss_terms(prediction,target,valid,lambda_slope):
    residual=masked_l1_loss(prediction,target,valid)
    slope=masked_slope_loss(prediction,target,valid)
    return residual+lambda_slope*slope,residual,slope

def checkpoint_improved(mae,best_mae):
    if not math.isfinite(mae): raise ValueError('Non-finite validation MAE')
    return mae < best_mae

# Validation wrapper: original Phase-6 pooled aggregation and losses.
# Sequential execution only; no test loader accepted.
def evaluate_validation(model,loader,norm,cfg,device):
    global global_norm_stats, CONFIG, DEVICE, AMP_ENABLED
    if not isinstance(loader.dataset,CommonDataset) or loader.dataset.split_name != 'val':
        raise ValueError('Validation loader required')
    global_norm_stats=norm; CONFIG=cfg; DEVICE=device; AMP_ENABLED=cfg['amp']
    return evaluate_model(model,loader,return_per_roi=True)
