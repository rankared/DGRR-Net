
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class OctaveConv(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int,
        alpha_in: float = 0.5, alpha_out: float = 0.5,
        stride: int = 1, padding: int = 1, dilation: int = 1,
        groups: int = 1, bias: bool = False,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")
        if not (0.0 <= alpha_in <= 1.0 and 0.0 <= alpha_out <= 1.0):
            raise ValueError("alpha values must lie in [0, 1]")

        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.stride = stride
        self.is_dw = groups == in_channels
        self.alpha_in = alpha_in
        self.alpha_out = alpha_out

        self.conv_l2l = None if alpha_in == 0 or alpha_out == 0 else nn.Conv2d(
            int(alpha_in * in_channels), int(alpha_out * out_channels),
            kernel_size, 1, padding, dilation, math.ceil(alpha_in * groups), bias,
        )
        self.conv_l2h = None if alpha_in == 0 or alpha_out == 1 or self.is_dw else nn.Conv2d(
            int(alpha_in * in_channels), out_channels - int(alpha_out * out_channels),
            kernel_size, 1, padding, dilation, groups, bias,
        )
        self.conv_h2l = None if alpha_in == 1 or alpha_out == 0 or self.is_dw else nn.Conv2d(
            in_channels - int(alpha_in * in_channels), int(alpha_out * out_channels),
            kernel_size, 1, padding, dilation, groups, bias,
        )
        self.conv_h2h = None if alpha_in == 1 or alpha_out == 1 else nn.Conv2d(
            in_channels - int(alpha_in * in_channels), out_channels - int(alpha_out * out_channels),
            kernel_size, 1, padding, dilation, math.ceil(groups - alpha_in * groups), bias,
        )

    def forward(
        self, x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        x_h, x_l = x if isinstance(x, tuple) else (x, None)
        x_h = self.downsample(x_h) if self.stride == 2 else x_h
        if self.conv_h2h is None:
            raise RuntimeError("Invalid OctaveConv configuration: conv_h2h absent")
        x_h2h = self.conv_h2h(x_h)
        x_h2l = (
            self.conv_h2l(self.downsample(x_h))
            if self.alpha_out > 0 and not self.is_dw and self.conv_h2l is not None
            else None
        )
        if x_l is None:
            return x_h2h, x_h2l

        x_l2l = self.downsample(x_l) if self.stride == 2 else x_l
        x_l2l = self.conv_l2l(x_l2l) if self.alpha_out > 0 and self.conv_l2l is not None else None
        if self.is_dw:
            return x_h2h, x_l2l
        if self.conv_l2h is None:
            raise RuntimeError("Invalid OctaveConv configuration: conv_l2h absent")
        x_l2h = self.conv_l2h(x_l)
        x_l2h = self.upsample(x_l2h) if self.stride == 1 else x_l2h
        out_h = x_l2h + x_h2h
        out_l = x_h2l + x_l2l if x_h2l is not None and x_l2l is not None else None
        return out_h, out_l


class OctaveConvAct(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.conv = OctaveConv(*args, **kwargs)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x_h, x_l = self.conv(x)
        return self.act(x_h), self.act(x_l) if x_l is not None else None


class MultiScaleResidualBlock(nn.Module):
    def __init__(self, num_features: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_features, num_features, kernel_size, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(num_features, num_features, kernel_size, padding=2, dilation=2)
        self.conv4 = nn.Conv2d(num_features, num_features, kernel_size=1, padding=0)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv4(self.act(self.conv1(x)) + self.act(self.conv2(x))) + x


def rgb_to_gray(rgb: torch.Tensor, channel_order: str = "RGB") -> torch.Tensor:
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected [N,3,H,W], received {tuple(rgb.shape)}")
    order = channel_order.upper()
    if order == "RGB":
        red, green, blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    elif order == "BGR":
        blue, green, red = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    else:
        raise ValueError("channel_order must be RGB or BGR")
    return (0.299 * red + 0.587 * green + 0.114 * blue).unsqueeze(1)


def space_to_depth(tensor: torch.Tensor, factor: int) -> torch.Tensor:
    if tensor.ndim != 4:
        raise ValueError(f"Expected [N,C,H,W], got {tuple(tensor.shape)}")
    height, width = tensor.shape[-2:]
    if height % factor or width % factor:
        raise ValueError(f"Spatial dimensions {(height, width)} must be divisible by {factor}")
    return torch.cat(
        [tensor[:, :, row::factor, column::factor] for row in range(factor) for column in range(factor)],
        dim=1,
    )


class FDSRDEM(nn.Module):
    def __init__(
        self, num_features: int = 32, kernel_size: int = 3,
        rearrangement_factor: int = 4, rgb_channel_order: str = "RGB",
        zero_init_residual_head: bool = True,
    ) -> None:
        super().__init__()
        if num_features != 32:
            raise ValueError("Frozen configuration requires num_features=32")
        if rearrangement_factor != 4:
            raise ValueError("Frozen FDSR configuration requires factor=4")
        self.num_features = num_features
        self.rearrangement_factor = rearrangement_factor
        self.rgb_channel_order = rgb_channel_order.upper()
        rearranged_channels = rearrangement_factor ** 2

        self.conv_rgb1 = nn.Conv2d(rearranged_channels, num_features, kernel_size, padding=1)
        self.rgb_cbl2 = OctaveConvAct(
            num_features, num_features, kernel_size, alpha_in=0.0, alpha_out=0.25,
            stride=1, padding=1, dilation=1, groups=1, bias=False,
        )
        self.rgb_cbl3 = OctaveConvAct(
            num_features, num_features, kernel_size, alpha_in=0.25, alpha_out=0.25,
            stride=1, padding=1, dilation=1, groups=1, bias=False,
        )
        self.rgb_cbl4 = OctaveConvAct(
            num_features, num_features, kernel_size, alpha_in=0.25, alpha_out=0.25,
            stride=1, padding=1, dilation=1, groups=1, bias=False,
        )
        self.conv_dp1 = nn.Conv2d(rearranged_channels, num_features, kernel_size, padding=1)
        self.msb1 = MultiScaleResidualBlock(num_features, kernel_size)
        self.msb2 = MultiScaleResidualBlock(56, kernel_size)
        self.msb3 = MultiScaleResidualBlock(80, kernel_size)
        self.msb4 = MultiScaleResidualBlock(104, kernel_size)
        self.conv_recon1 = nn.Conv2d(104, 4 * num_features, kernel_size, padding=1)
        self.pixel_shuffle1 = nn.PixelShuffle(2)
        self.conv_recon2 = nn.Conv2d(num_features, 4 * num_features, kernel_size, padding=1)
        self.pixel_shuffle2 = nn.PixelShuffle(2)
        self.residual_head = nn.Conv2d(num_features, 1, kernel_size, padding=1)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        if zero_init_residual_head:
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)

    def forward(self, rgb: torch.Tensor, base_dem: torch.Tensor) -> Dict[str, torch.Tensor]:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"rgb must be [N,3,H,W], got {tuple(rgb.shape)}")
        if base_dem.ndim != 4 or base_dem.shape[1] != 1:
            raise ValueError(f"base_dem must be [N,1,H,W], got {tuple(base_dem.shape)}")
        if rgb.shape[0] != base_dem.shape[0] or rgb.shape[-2:] != base_dem.shape[-2:]:
            raise ValueError("RGB and DEM batch/spatial dimensions must match")

        gray = rgb_to_gray(rgb, self.rgb_channel_order)
        rearranged_rgb = space_to_depth(gray, self.rearrangement_factor)
        rearranged_dem = space_to_depth(base_dem, self.rearrangement_factor)

        depth_1 = self.msb1(self.act(self.conv_dp1(rearranged_dem)))
        rgb_1 = self.act(self.conv_rgb1(rearranged_rgb))
        rgb_2 = self.rgb_cbl2(rgb_1)
        depth_2 = self.msb2(torch.cat([depth_1, rgb_2[0]], dim=1))
        rgb_3 = self.rgb_cbl3(rgb_2)
        depth_3 = self.msb3(torch.cat([depth_2, rgb_3[0]], dim=1))
        rgb_4 = self.rgb_cbl4(rgb_3)
        depth_4 = self.msb4(torch.cat([depth_3, rgb_4[0]], dim=1))

        up_1 = self.pixel_shuffle1(self.conv_recon1(self.act(depth_4)))
        up_2 = self.pixel_shuffle2(self.conv_recon2(up_1))
        residual = self.residual_head(up_2)
        return {"prediction": base_dem + residual, "residual": residual}


def masked_l1_loss(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}")
    if valid_mask.shape != prediction.shape:
        if (
            valid_mask.ndim == prediction.ndim
            and valid_mask.shape[0] == prediction.shape[0]
            and valid_mask.shape[1] == 1
            and valid_mask.shape[-2:] == prediction.shape[-2:]
        ):
            valid_mask = valid_mask.expand_as(prediction)
        else:
            raise ValueError(f"Mask shape {tuple(valid_mask.shape)} is incompatible")
    support = valid_mask.to(torch.bool) & torch.isfinite(prediction) & torch.isfinite(target)
    if not bool(support.any()):
        raise ValueError("No valid finite support")
    return torch.abs(prediction[support] - target[support]).mean()
