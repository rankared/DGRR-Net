# -*- coding: utf-8 -*-
"""
GDEMSR Track-1 — Phase-9C
DCTNet Protocol-A1 adaptation

Scientific task:
    Target-grid residual DEM refinement under coarse-resolution
    information constraints.

Permitted model inputs:
    1-channel SRTM_BC target-grid DEM
    3-channel NAIP RGB

Output:
    Z_hat = Z_SRTM_BC + r_hat

Adaptation decisions:
    - preserve native DCTNet coupled encoder
    - preserve native WPNet
    - preserve native Laplacian/DCT solver
    - preserve native decoder convolutions
    - replace only terminal decoder ReLU with Identity
    - zero-initialize final 1-channel convolution
    - interpret final linear channel as signed normalized residual
    - map normalized residual back to elevation units
    - normalize depth using INPUT-ONLY SRTM_BC patch min/max
    - normalize RGB using source-faithful ImageNet statistics

No pretrained weights.
No NIR, NDVI, slope, aspect, or external derivative channels.
"""

from pathlib import Path
import sys

import torch
import torch.nn as nn


# ------------------------------------------------------------
# Modern compatibility for the upstream torch.rfft / irfft API
# used by the frozen DCT implementation.
#
# The upstream DCT code only uses signal_ndim == 1.
# ------------------------------------------------------------

def _legacy_rfft_compat(
    input,
    signal_ndim,
    normalized=False,
    onesided=True,
):
    if signal_ndim != 1:
        raise NotImplementedError(
            "Frozen DCTNet compatibility shim supports "
            "signal_ndim=1 only."
        )

    norm = "ortho" if normalized else "backward"

    if onesided:
        z = torch.fft.rfft(
            input,
            dim=-1,
            norm=norm,
        )
    else:
        z = torch.fft.fft(
            input,
            dim=-1,
            norm=norm,
        )

    return torch.view_as_real(z)


def _legacy_irfft_compat(
    input,
    signal_ndim,
    normalized=False,
    onesided=True,
    signal_sizes=None,
):
    if signal_ndim != 1:
        raise NotImplementedError(
            "Frozen DCTNet compatibility shim supports "
            "signal_ndim=1 only."
        )

    norm = "ortho" if normalized else "backward"

    z = torch.view_as_complex(
        input.contiguous()
    )

    n = None
    if signal_sizes is not None:
        n = signal_sizes[-1]

    if onesided:
        return torch.fft.irfft(
            z,
            n=n,
            dim=-1,
            norm=norm,
        )

    return torch.fft.ifft(
        z,
        dim=-1,
        norm=norm,
    ).real


if not hasattr(torch, "rfft"):
    torch.rfft = _legacy_rfft_compat

if not hasattr(torch, "irfft"):
    torch.irfft = _legacy_irfft_compat


# ------------------------------------------------------------
# Exact frozen upstream implementation
# ------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent

_UPSTREAM_DIR = (
    _THIS_DIR
    / "upstream_commit_5243875223398fd7996bca2e54dc2792bb96862a"
)

if not _UPSTREAM_DIR.is_dir():
    raise RuntimeError(
        f"Frozen DCTNet upstream directory missing: {_UPSTREAM_DIR}"
    )

if str(_UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_DIR))

from model import DCTNet


class DCTNetProtocolA1(nn.Module):
    """
    Protocol-A1 target-grid signed-residual DCTNet.

    Inputs
    ------
    srtm_bc : [N,1,H,W]
        Bias-corrected SRTM represented on the target grid.

    rgb_01 : [N,3,H,W]
        NAIP RGB scaled to [0,1].

    Output
    ------
    z_hat : [N,1,H,W]
        Refined elevation:
            z_hat = srtm_bc + r_hat
    """

    def __init__(
        self,
        lambd=3.0,
        n_feats=64,
        depth_range_epsilon=1e-6,
    ):
        super().__init__()

        # Frozen source implementation internally assumes 64
        # features in several submodules even when constructor
        # arguments are exposed.
        if n_feats != 64:
            raise ValueError(
                "Frozen DCTNet source is audited only for n_feats=64."
            )

        self.depth_range_epsilon = float(
            depth_range_epsilon
        )

        self.core = DCTNet(
            lambd=lambd,
            n_feats=n_feats,
        )

        decoder = (
            self.core
            .Decoder_depth
            .Decoder_Deep
        )

        if len(decoder) < 2:
            raise RuntimeError(
                "Unexpected DCTNet decoder structure."
            )

        if not isinstance(
            decoder[-1],
            nn.ReLU,
        ):
            raise RuntimeError(
                "Expected native terminal ReLU was not found."
            )

        if not isinstance(
            decoder[-2],
            nn.Conv2d,
        ):
            raise RuntimeError(
                "Expected final decoder Conv2d was not found."
            )

        if decoder[-2].out_channels != 1:
            raise RuntimeError(
                "Expected 1-channel final decoder convolution."
            )

        # Signed residual adaptation.
        decoder[-1] = nn.Identity()

        # Exact identity initialization.
        nn.init.zeros_(
            decoder[-2].weight
        )

        if decoder[-2].bias is not None:
            nn.init.zeros_(
                decoder[-2].bias
            )

        self.register_buffer(
            "_rgb_mean",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "_rgb_std",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=True,
        )

    @property
    def residual_head(self):
        return (
            self.core
            .Decoder_depth
            .Decoder_Deep[-2]
        )

    def _validate_shapes(
        self,
        srtm_bc,
        rgb_01,
    ):
        if srtm_bc.ndim != 4:
            raise ValueError(
                "srtm_bc must be [N,1,H,W]."
            )

        if rgb_01.ndim != 4:
            raise ValueError(
                "rgb_01 must be [N,3,H,W]."
            )

        if srtm_bc.shape[1] != 1:
            raise ValueError(
                "srtm_bc must have exactly one channel."
            )

        if rgb_01.shape[1] != 3:
            raise ValueError(
                "rgb_01 must have exactly three channels."
            )

        if (
            srtm_bc.shape[0]
            != rgb_01.shape[0]
        ):
            raise ValueError(
                "DEM/RGB batch dimensions differ."
            )

        if (
            srtm_bc.shape[-2:]
            != rgb_01.shape[-2:]
        ):
            raise ValueError(
                "DEM/RGB spatial dimensions differ."
            )

        if not torch.is_floating_point(
            srtm_bc
        ):
            raise TypeError(
                "srtm_bc must be floating point."
            )

        if not torch.is_floating_point(
            rgb_01
        ):
            raise TypeError(
                "rgb_01 must be floating point."
            )

        if not torch.isfinite(
            srtm_bc
        ).all():
            raise ValueError(
                "srtm_bc contains nonfinite values."
            )

        if not torch.isfinite(
            rgb_01
        ).all():
            raise ValueError(
                "rgb_01 contains nonfinite values."
            )

    def _normalize_depth(
        self,
        srtm_bc,
    ):
        # INPUT-ONLY normalization.
        # No reference/3DEP statistic is used.

        dmin = torch.amin(
            srtm_bc,
            dim=(-2, -1),
            keepdim=True,
        )

        dmax = torch.amax(
            srtm_bc,
            dim=(-2, -1),
            keepdim=True,
        )

        drange = dmax - dmin

        if torch.any(
            drange
            <= self.depth_range_epsilon
        ):
            raise ValueError(
                "SRTM_BC patch elevation range is "
                "too small for min-max normalization."
            )

        depth_norm = (
            srtm_bc - dmin
        ) / drange

        return (
            depth_norm,
            dmin,
            drange,
        )

    def _normalize_rgb(
        self,
        rgb_01,
    ):
        # Source contract expects RGB [0,1]
        # before ImageNet normalization.

        tol = 1e-5

        if torch.any(
            rgb_01 < -tol
        ) or torch.any(
            rgb_01 > 1.0 + tol
        ):
            raise ValueError(
                "rgb_01 must be scaled to [0,1] "
                "before entering DCTNetProtocolA1."
            )

        mean = self._rgb_mean.to(
            dtype=rgb_01.dtype,
            device=rgb_01.device,
        )

        std = self._rgb_std.to(
            dtype=rgb_01.dtype,
            device=rgb_01.device,
        )

        return (
            rgb_01 - mean
        ) / std

    def forward(
        self,
        srtm_bc,
        rgb_01,
        return_details=False,
    ):
        self._validate_shapes(
            srtm_bc,
            rgb_01,
        )

        (
            depth_norm,
            depth_min,
            depth_range,
        ) = self._normalize_depth(
            srtm_bc
        )

        rgb_norm = self._normalize_rgb(
            rgb_01
        )

        # Native DCTNet body, with only terminal
        # ReLU replaced by Identity.
        r_hat_norm = self.core(
            depth_norm,
            rgb_norm,
        )

        # Convert normalized signed correction
        # back to DEM elevation units.
        r_hat = (
            r_hat_norm
            * depth_range
        )

        z_hat = (
            srtm_bc
            + r_hat
        )

        if return_details:
            return {
                "z_hat": z_hat,
                "r_hat": r_hat,
                "r_hat_norm": r_hat_norm,
                "depth_norm": depth_norm,
                "depth_min": depth_min,
                "depth_range": depth_range,
                "rgb_norm": rgb_norm,
            }

        return z_hat
