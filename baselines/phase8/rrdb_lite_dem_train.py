# ==================================================================================================
# GDEMSR TRACK-1 — PHASE-8E
# RRDB-GAN-LITE-DEM TRAINING AND SCREENING EVALUATION
#
# Frozen purpose:
#   1. Verify Phase-8A/B/C/D completion and immutable Protocol-A assets.
#   2. Train the registered single-modal generative baseline using only globally normalized srtm_bc.
#   3. Use an RRDB-lite generator without image-space upsampling because srtm_bc is already on the
#      target 256 x 256 grid.
#   4. Predict a globally normalized residual correction.
#   5. Use a pre-registered 10-epoch reconstruction warm-up before adversarial training.
#   6. Select the generator checkpoint using pooled validation elevation MAE only.
#   7. Save validation/test predictions, screening elevation metrics, and efficiency statistics.
#
# IMPORTANT:
#   - No optical channels, terrain derivatives, ROI IDs, or local DEM normalization are inputs.
#   - No VGG or natural-image perceptual loss is used.
#   - Report this model as RRDB-GAN-lite-DEM, not full ESRGAN.
#   - The test set is never used for checkpoint selection or hyperparameter tuning.
#   - Final terrain and hydrology metrics remain reserved for Phase-8F.
# ==================================================================================================

from pathlib import Path

try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
    else:
        print('Google Drive already mounted.')
except ImportError:
    print('Not running inside Google Colab; assuming project paths are accessible.')

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------------------------------
# 1. Frozen configuration
# --------------------------------------------------------------------------------------------------
PHASE = 'Phase-8E'
STAGE = 'rrdb_gan_lite_dem'
MODEL_ID = 'rrdb_gan_lite_dem'
DISPLAY_NAME = 'RRDB-GAN-lite-DEM'
SEED = 42
PATCH_SIZE = 256
EXPECTED_TEST_PATCHES = 25
EXPECTED_TEST_VALID_PIXELS = 1_627_964
EXPECTED_SPLIT_COUNTS = {'train': 107, 'val': 27, 'test': 25, 'unused_buffer': 54}

MAX_EPOCHS = 80
BATCH_SIZE = 2
G_LEARNING_RATE = 2e-4
D_LEARNING_RATE = 2e-4
ADAM_BETAS = (0.5, 0.999)
ETA_MIN = 1e-6
GRADIENT_CLIP_NORM = 5.0
RECONSTRUCTION_WARMUP_EPOCHS = 10
MIN_EPOCHS_BEFORE_STOP = 20
EARLY_STOPPING_PATIENCE = 15
RESIDUAL_L1_WEIGHT = 1.0
SLOPE_L1_WEIGHT = 0.5
ADVERSARIAL_WEIGHT = 0.01
NUM_WORKERS = 2
USE_MIXED_PRECISION = True

RRDB_FEATURES = 48
RRDB_GROWTH_CHANNELS = 24
RRDB_BLOCKS = 6
RRDB_RESIDUAL_SCALE = 0.2
DISCRIMINATOR_BASE_CHANNELS = 40

GENERATOR_PARAMETER_BUDGET = 3_000_000
DISCRIMINATOR_PARAMETER_BUDGET = 1_500_000
EXPECTED_GENERATOR_PARAMETERS = 2_471_185
EXPECTED_DISCRIMINATOR_PARAMETERS = 1_082_761

INPUT_CHANNEL_INDEX = 0
INPUT_CHANNEL_NAME = 'srtm_bc'

REUSE_COMPLETED_RUN = True
FORCE_RETRAIN = False

# --------------------------------------------------------------------------------------------------
# 2. Paths
# --------------------------------------------------------------------------------------------------
TRACK_ROOT = Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1')
PHASE5_ROOT = TRACK_ROOT / 'phase5_multiroi_b4b_crossroi'
PHASE8_ROOT = TRACK_ROOT / 'phase8_standard_baseline_benchmark'

SPLIT_PATH = PHASE5_ROOT / 'splits' / 'phase5_protocolA_pooled_multiroi_spatial_split.csv'
NORM_STATS_PATH = (
    PHASE5_ROOT / 'models' / 'A_pooled_multiroi_spatial_B4b_lambda0p25' / 'norm_stats.json'
)
PHASE8A_CONTRACT_PATH = PHASE8_ROOT / 'configs' / 'phase8A_protocol_contract.json'
REGISTRY_JSON_PATH = PHASE8_ROOT / 'registry' / 'phase8A_baseline_registry.json'
REGISTRY_CSV_PATH = PHASE8_ROOT / 'registry' / 'phase8A_baseline_registry.csv'
PHASE8A_MANIFEST_PATH = PHASE8_ROOT / 'manifests' / 'phase8A_completion_manifest.json'
PHASE8B_MANIFEST_PATH = PHASE8_ROOT / 'manifests' / 'phase8B_completion_manifest.json'
PHASE8C_MANIFEST_PATH = PHASE8_ROOT / 'manifests' / 'phase8C_completion_manifest.json'
PHASE8D_MANIFEST_PATH = PHASE8_ROOT / 'manifests' / 'phase8D_completion_manifest.json'

SRCNN_METRICS_PATH = PHASE8_ROOT / 'metrics' / 'srcnn_dem' / 'phase8B_srcnn_pooled_elevation_metrics.csv'
EDSR_METRICS_PATH = PHASE8_ROOT / 'metrics' / 'edsr_lite_dem' / 'phase8C_edsr_lite_pooled_elevation_metrics.csv'
PIX2PIX_METRICS_PATH = PHASE8_ROOT / 'metrics' / 'pix2pix_dem_optical' / 'phase8D_pix2pix_pooled_elevation_metrics.csv'

MODEL_ROOT = PHASE8_ROOT / 'models' / MODEL_ID
PREDICTION_ROOT = PHASE8_ROOT / 'predictions' / MODEL_ID
METRIC_ROOT = PHASE8_ROOT / 'metrics' / MODEL_ID
LOG_ROOT = PHASE8_ROOT / 'logs' / MODEL_ID
MANIFEST_ROOT = PHASE8_ROOT / 'manifests'
REPORT_ROOT = PHASE8_ROOT / 'reports'
for p in [
    MODEL_ROOT, PREDICTION_ROOT / 'val', PREDICTION_ROOT / 'test',
    METRIC_ROOT, LOG_ROOT, MANIFEST_ROOT, REPORT_ROOT
]:
    p.mkdir(parents=True, exist_ok=True)

BEST_CHECKPOINT_PATH = MODEL_ROOT / 'best_generator.pt'
LAST_CHECKPOINT_PATH = MODEL_ROOT / 'last_gan_checkpoint.pt'
RUN_CONFIG_PATH = MODEL_ROOT / 'phase8E_rrdb_gan_lite_run_config.json'
TRAINING_HISTORY_PATH = LOG_ROOT / 'phase8E_rrdb_gan_lite_training_history.csv'
PER_PATCH_METRICS_PATH = METRIC_ROOT / 'phase8E_rrdb_gan_lite_per_patch_elevation_metrics.csv'
PER_ROI_METRICS_PATH = METRIC_ROOT / 'phase8E_rrdb_gan_lite_per_roi_elevation_metrics.csv'
POOLED_METRICS_PATH = METRIC_ROOT / 'phase8E_rrdb_gan_lite_pooled_elevation_metrics.csv'
EFFICIENCY_PATH = METRIC_ROOT / 'phase8E_rrdb_gan_lite_efficiency.json'
RUN_SUMMARY_PATH = METRIC_ROOT / 'phase8E_rrdb_gan_lite_run_summary.json'
COMPARISON_PATH = METRIC_ROOT / 'phase8E_standard_baseline_screening_comparison.csv'
COMPLETION_MANIFEST_PATH = MANIFEST_ROOT / 'phase8E_completion_manifest.json'

# --------------------------------------------------------------------------------------------------
# 3. Utilities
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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(payload), f, indent=2)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_json_sha256(payload):
    raw = json.dumps(
        to_jsonable(payload), sort_keys=True, separators=(',', ':')
    ).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def resolve_patch_path(raw_path):
    path = Path(str(raw_path))
    if path.exists():
        return path
    for candidate in [TRACK_ROOT / path, PHASE5_ROOT / path, TRACK_ROOT / path.name]:
        if candidate.exists():
            return candidate
    return path


def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def scalar_to_str(value):
    arr = np.asarray(value)
    if arr.shape == ():
        value = arr.item()
    elif arr.size == 1:
        value = arr.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode('utf-8')
    return str(value)


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def update_registry(registry, model_id, updates):
    for entry in registry.get('baselines', []):
        if entry.get('model_id') == model_id:
            entry.update(to_jsonable(updates))
            return
    raise KeyError(f'{model_id} is absent from the Phase-8 registry.')


def status_completed(manifest, key=None):
    value = manifest.get(key, '') if key else manifest.get('status', '')
    return str(value).lower() in {'completed', 'complete'}


# --------------------------------------------------------------------------------------------------
# 4. Verify immutable assets and prior phases
# --------------------------------------------------------------------------------------------------
required_assets = [
    SPLIT_PATH, NORM_STATS_PATH, PHASE8A_CONTRACT_PATH, REGISTRY_JSON_PATH,
    PHASE8A_MANIFEST_PATH, PHASE8B_MANIFEST_PATH, PHASE8C_MANIFEST_PATH,
    PHASE8D_MANIFEST_PATH, SRCNN_METRICS_PATH, EDSR_METRICS_PATH,
    PIX2PIX_METRICS_PATH,
]
missing = [str(p) for p in required_assets if not p.exists()]
if missing:
    raise FileNotFoundError(
        'Phase-8E required assets are missing:\n - ' + '\n - '.join(missing)
    )

phase8a_manifest = read_json(PHASE8A_MANIFEST_PATH)
phase8b_manifest = read_json(PHASE8B_MANIFEST_PATH)
phase8c_manifest = read_json(PHASE8C_MANIFEST_PATH)
phase8d_manifest = read_json(PHASE8D_MANIFEST_PATH)

if not status_completed(phase8a_manifest):
    raise RuntimeError('Phase-8A is not completed.')
if str(phase8b_manifest.get('srcnn_status', '')).lower() != 'completed':
    raise RuntimeError('Phase-8B SRCNN is not completed.')
if str(phase8c_manifest.get('edsr_lite_status', '')).lower() != 'completed':
    raise RuntimeError('Phase-8C EDSR-lite is not completed.')
if str(phase8d_manifest.get('pix2pix_status', '')).lower() != 'completed':
    raise RuntimeError('Phase-8D Pix2Pix is not completed.')

contract = read_json(PHASE8A_CONTRACT_PATH)
registry = read_json(REGISTRY_JSON_PATH)
split_df = pd.read_csv(SPLIT_PATH)
norm_stats = read_json(NORM_STATS_PATH)

split_counts = split_df['split'].value_counts().to_dict()
if split_counts != EXPECTED_SPLIT_COUNTS:
    raise RuntimeError(f'Frozen split counts changed: {split_counts}')

x_mean = np.asarray(norm_stats['x_mean'], dtype=np.float32)
x_std = np.asarray(norm_stats['x_std'], dtype=np.float32)
y_mean = float(norm_stats['y_mean'])
y_std = float(norm_stats['y_std'])

if x_mean.shape != (10,) or x_std.shape != (10,):
    raise RuntimeError('Expected 10-channel frozen input normalization.')
if (
    not np.isfinite(x_std).all()
    or np.any(x_std <= 0)
    or not np.isfinite(y_std)
    or y_std <= 0
):
    raise RuntimeError('Invalid frozen normalization values.')

split_sha256 = sha256_file(SPLIT_PATH)
norm_sha256 = sha256_file(NORM_STATS_PATH)
contract_dataset = contract.get('dataset', {})
if contract_dataset.get('split_sha256') not in {None, split_sha256}:
    raise RuntimeError('Split SHA-256 changed from Phase-8A.')
if contract_dataset.get('normalization_sha256') not in {None, norm_sha256}:
    raise RuntimeError('Normalization SHA-256 changed from Phase-8A.')

registered = next(
    (entry for entry in registry.get('baselines', []) if entry.get('model_id') == MODEL_ID),
    None,
)
if registered is None:
    raise RuntimeError('RRDB-GAN-lite-DEM is absent from the frozen registry.')
if int(registered.get('input_channels', -1)) != 1:
    raise RuntimeError('Frozen RRDB-GAN-lite input-channel contract is no longer one channel.')

# --------------------------------------------------------------------------------------------------
# 5. Dataset
# --------------------------------------------------------------------------------------------------
class ProtocolARRDBDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True).copy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        patch_path = resolve_patch_path(row['patch_file'])
        if not patch_path.exists():
            raise FileNotFoundError(f'Patch missing: {patch_path}')

        with np.load(patch_path, allow_pickle=True) as data:
            x_raw = data['x'].astype(np.float32)
            residual = data['residual'].astype(np.float32)
            dep3 = data['dep3'].astype(np.float32)
            srtm_bc = data['srtm_bc'].astype(np.float32)
            stored_valid = data['valid'].astype(bool)
            stored_roi = scalar_to_str(data['roi_id'])

        if x_raw.shape != (10, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f'Unexpected x shape in {patch_path}: {x_raw.shape}')
        for name, arr in {
            'residual': residual,
            'dep3': dep3,
            'srtm_bc': srtm_bc,
            'valid': stored_valid,
        }.items():
            if arr.shape != (PATCH_SIZE, PATCH_SIZE):
                raise RuntimeError(f'Unexpected {name} shape in {patch_path}: {arr.shape}')

        valid = stored_valid & np.isfinite(x_raw).all(axis=0)

        condition_raw = x_raw[INPUT_CHANNEL_INDEX].copy()
        condition_raw[~np.isfinite(condition_raw)] = x_mean[INPUT_CHANNEL_INDEX]
        condition = (
            (condition_raw - x_mean[INPUT_CHANNEL_INDEX])
            / x_std[INPUT_CHANNEL_INDEX]
        ).astype(np.float32)
        condition[~valid] = 0.0

        residual_clean = residual.copy()
        residual_clean[~np.isfinite(residual_clean)] = y_mean
        target_norm = ((residual_clean - y_mean) / y_std).astype(np.float32)
        target_norm[~valid] = 0.0

        srtm_clean = srtm_bc.copy()
        srtm_clean[~np.isfinite(srtm_clean)] = 0.0
        dep3_clean = dep3.copy()
        dep3_clean[~np.isfinite(dep3_clean)] = 0.0

        return {
            'condition': torch.from_numpy(condition[None, ...]),
            'target_norm': torch.from_numpy(target_norm[None, ...]),
            'target_residual_m': torch.from_numpy(residual_clean[None, ...].astype(np.float32)),
            'srtm_bc': torch.from_numpy(srtm_clean[None, ...].astype(np.float32)),
            'reference_dem': torch.from_numpy(dep3_clean[None, ...].astype(np.float32)),
            'valid': torch.from_numpy(valid[None, ...]),
            'patch_name': str(row['patch_name']),
            'patch_id': str(row['patch_id']),
            'roi_id': str(row['roi_id']),
            'stored_roi_id': stored_roi,
            'patch_file': str(patch_path),
        }


train_df = split_df[split_df['split'] == 'train'].copy()
val_df = split_df[split_df['split'] == 'val'].copy()
test_df = split_df[split_df['split'] == 'test'].copy()

if (len(train_df), len(val_df), len(test_df)) != (107, 27, 25):
    raise RuntimeError('Protocol-A train/val/test counts changed.')

train_dataset = ProtocolARRDBDataset(train_df)
val_dataset = ProtocolARRDBDataset(val_df)
test_dataset = ProtocolARRDBDataset(test_df)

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

# --------------------------------------------------------------------------------------------------
# 6. RRDB-lite generator and compact PatchGAN discriminator
# --------------------------------------------------------------------------------------------------
class ResidualDenseBlock5C(nn.Module):
    def __init__(self, features=RRDB_FEATURES, growth=RRDB_GROWTH_CHANNELS):
        super().__init__()
        self.conv1 = nn.Conv2d(features, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(features + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(features + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(features + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(features + 4 * growth, features, 3, 1, 1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, a=0.2, mode='fan_in')
            module.weight.data *= 0.1
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x1 = self.activation(self.conv1(x))
        x2 = self.activation(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.activation(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.activation(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x + RRDB_RESIDUAL_SCALE * x5


class RRDB(nn.Module):
    def __init__(self, features=RRDB_FEATURES, growth=RRDB_GROWTH_CHANNELS):
        super().__init__()
        self.rdb1 = ResidualDenseBlock5C(features, growth)
        self.rdb2 = ResidualDenseBlock5C(features, growth)
        self.rdb3 = ResidualDenseBlock5C(features, growth)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return x + RRDB_RESIDUAL_SCALE * out


class RRDBLiteGenerator(nn.Module):
    def __init__(
        self,
        features=RRDB_FEATURES,
        growth=RRDB_GROWTH_CHANNELS,
        blocks=RRDB_BLOCKS,
    ):
        super().__init__()
        self.conv_first = nn.Conv2d(1, features, 3, 1, 1)
        self.trunk = nn.Sequential(
            *[RRDB(features, growth) for _ in range(blocks)]
        )
        self.trunk_conv = nn.Conv2d(features, features, 3, 1, 1)
        self.hr_conv = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_last = nn.Conv2d(features, 1, 3, 1, 1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

        nn.init.kaiming_normal_(self.conv_first.weight, a=0.2, mode='fan_in')
        nn.init.zeros_(self.conv_first.bias)
        nn.init.kaiming_normal_(self.trunk_conv.weight, a=0.2, mode='fan_in')
        self.trunk_conv.weight.data *= 0.1
        nn.init.zeros_(self.trunk_conv.bias)
        nn.init.kaiming_normal_(self.hr_conv.weight, a=0.2, mode='fan_in')
        self.hr_conv.weight.data *= 0.1
        nn.init.zeros_(self.hr_conv.bias)
        nn.init.normal_(self.conv_last.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.conv_last.bias)

    def forward(self, x):
        features = self.conv_first(x)
        trunk = self.trunk_conv(self.trunk(features))
        features = features + trunk
        return self.conv_last(self.activation(self.hr_conv(features)))


class CompactPatchDiscriminator(nn.Module):
    def __init__(self, base_channels=DISCRIMINATOR_BASE_CHANNELS):
        super().__init__()

        def block(in_channels, out_channels, stride, normalize=True):
            layers = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                    bias=not normalize,
                )
            ]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_channels, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(2, base_channels, 2, normalize=False),
            *block(base_channels, 2 * base_channels, 2),
            *block(2 * base_channels, 4 * base_channels, 2),
            *block(4 * base_channels, 8 * base_channels, 1),
            nn.Conv2d(8 * base_channels, 1, 4, 1, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.InstanceNorm2d) and module.affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, condition, residual_norm):
        return self.net(torch.cat([condition, residual_norm], dim=1))


# --------------------------------------------------------------------------------------------------
# 7. Losses, training and evaluation
# --------------------------------------------------------------------------------------------------
def masked_l1(prediction, target, valid):
    valid = valid.bool()
    if int(valid.sum().item()) == 0:
        return prediction.sum() * 0.0
    return torch.abs(prediction - target)[valid].mean()


def masked_gradient_l1(pred_residual_m, target_residual_m, valid):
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

    return (
        torch.stack(terms).mean()
        if terms
        else pred_residual_m.sum() * 0.0
    )


def autocast_context(device, enabled):
    return (
        torch.amp.autocast('cuda', enabled=enabled)
        if device.type == 'cuda'
        else nullcontext()
    )


@torch.inference_mode()
def evaluate_pooled(generator, loader, device):
    generator.eval()
    abs_sum = 0.0
    sq_sum = 0.0
    signed_sum = 0.0
    count = 0

    for batch in loader:
        condition = batch['condition'].to(device, non_blocking=True)
        srtm = batch['srtm_bc'].to(device, non_blocking=True)
        ref = batch['reference_dem'].to(device, non_blocking=True)
        valid = batch['valid'].to(device, non_blocking=True).bool()

        pred_norm = generator(condition).float()
        pred_dem = srtm.float() + pred_norm * y_std + y_mean
        values = (pred_dem - ref.float())[valid]

        if values.numel() == 0:
            continue

        abs_sum += float(values.abs().sum().cpu())
        sq_sum += float(values.square().sum().cpu())
        signed_sum += float(values.sum().cpu())
        count += int(values.numel())

    if count == 0:
        raise RuntimeError('Validation loader has zero valid pixels.')

    return {
        'valid_pixels': count,
        'mae': abs_sum / count,
        'rmse': math.sqrt(sq_sum / count),
        'bias': signed_sum / count,
    }


def train_epoch(
    generator,
    discriminator,
    loader,
    g_opt,
    d_opt,
    g_scaler,
    d_scaler,
    device,
    use_amp,
    adversarial_loss,
    adversarial_active,
):
    generator.train()
    discriminator.train()

    sums = {
        'g_total': 0.0,
        'g_residual': 0.0,
        'g_slope': 0.0,
        'g_adversarial': 0.0,
        'd_total': 0.0,
        'd_real': 0.0,
        'd_fake': 0.0,
        'batches': 0,
    }

    for batch in loader:
        condition = batch['condition'].to(device, non_blocking=True)
        target_norm = batch['target_norm'].to(device, non_blocking=True)
        target_residual_m = batch['target_residual_m'].to(
            device, non_blocking=True
        )
        valid = batch['valid'].to(device, non_blocking=True).bool()

        if adversarial_active:
            d_opt.zero_grad(set_to_none=True)
            with autocast_context(device, use_amp):
                with torch.no_grad():
                    fake_norm_detached = generator(condition)
                real_logits = discriminator(condition, target_norm)
                fake_logits = discriminator(condition, fake_norm_detached)
                d_real = adversarial_loss(
                    real_logits, torch.ones_like(real_logits)
                )
                d_fake = adversarial_loss(
                    fake_logits, torch.zeros_like(fake_logits)
                )
                d_loss = 0.5 * (d_real + d_fake)

            if not torch.isfinite(d_loss):
                raise FloatingPointError('Non-finite discriminator loss.')

            d_scaler.scale(d_loss).backward()
            d_scaler.unscale_(d_opt)
            torch.nn.utils.clip_grad_norm_(
                discriminator.parameters(), GRADIENT_CLIP_NORM
            )
            d_scaler.step(d_opt)
            d_scaler.update()
        else:
            d_real = condition.new_zeros(())
            d_fake = condition.new_zeros(())
            d_loss = condition.new_zeros(())

        g_opt.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            pred_norm = generator(condition)
            g_res = masked_l1(pred_norm, target_norm, valid)
            pred_residual_m = pred_norm * y_std + y_mean
            g_slope = masked_gradient_l1(
                pred_residual_m, target_residual_m, valid
            )

            if adversarial_active:
                fake_logits_for_g = discriminator(condition, pred_norm)
                g_adv = adversarial_loss(
                    fake_logits_for_g, torch.ones_like(fake_logits_for_g)
                )
            else:
                g_adv = pred_norm.new_zeros(())

            g_loss = (
                RESIDUAL_L1_WEIGHT * g_res
                + SLOPE_L1_WEIGHT * g_slope
                + (
                    ADVERSARIAL_WEIGHT * g_adv
                    if adversarial_active
                    else 0.0
                )
            )

        if not torch.isfinite(g_loss):
            raise FloatingPointError('Non-finite generator loss.')

        g_scaler.scale(g_loss).backward()
        g_scaler.unscale_(g_opt)
        torch.nn.utils.clip_grad_norm_(
            generator.parameters(), GRADIENT_CLIP_NORM
        )
        g_scaler.step(g_opt)
        g_scaler.update()

        sums['g_total'] += float(g_loss.detach().cpu())
        sums['g_residual'] += float(g_res.detach().cpu())
        sums['g_slope'] += float(g_slope.detach().cpu())
        sums['g_adversarial'] += float(g_adv.detach().cpu())
        sums['d_total'] += float(d_loss.detach().cpu())
        sums['d_real'] += float(d_real.detach().cpu())
        sums['d_fake'] += float(d_fake.detach().cpu())
        sums['batches'] += 1

    n = max(1, sums['batches'])
    return {k: v / n for k, v in sums.items() if k != 'batches'}


# --------------------------------------------------------------------------------------------------
# 8. Freeze run configuration and train/reuse
# --------------------------------------------------------------------------------------------------
seed_everything(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = bool(USE_MIXED_PRECISION and device.type == 'cuda')

generator = RRDBLiteGenerator().to(device)
discriminator = CompactPatchDiscriminator().to(device)

g_params = count_trainable_parameters(generator)
d_params = count_trainable_parameters(discriminator)

if g_params != EXPECTED_GENERATOR_PARAMETERS:
    raise RuntimeError(
        f'Generator parameter count changed: expected '
        f'{EXPECTED_GENERATOR_PARAMETERS:,}, found {g_params:,}.'
    )
if d_params != EXPECTED_DISCRIMINATOR_PARAMETERS:
    raise RuntimeError(
        f'Discriminator parameter count changed: expected '
        f'{EXPECTED_DISCRIMINATOR_PARAMETERS:,}, found {d_params:,}.'
    )
if (
    g_params > GENERATOR_PARAMETER_BUDGET
    or d_params > DISCRIMINATOR_PARAMETER_BUDGET
):
    raise RuntimeError('RRDB-GAN-lite parameter budget exceeded.')

run_config = {
    'phase': PHASE,
    'stage': STAGE,
    'created_at_utc': utc_now(),
    'architecture': {
        'generator': (
            f'RRDB-lite: {RRDB_FEATURES} features, '
            f'{RRDB_GROWTH_CHANNELS} growth channels, '
            f'{RRDB_BLOCKS} RRDB blocks, no upsampler'
        ),
        'discriminator': (
            f'compact conditional PatchGAN, base channels '
            f'{DISCRIMINATOR_BASE_CHANNELS}'
        ),
        'generator_parameters': g_params,
        'discriminator_parameters': d_params,
        'generator_budget': GENERATOR_PARAMETER_BUDGET,
        'discriminator_budget': DISCRIMINATOR_PARAMETER_BUDGET,
    },
    'input_channels': [
        {
            'index': INPUT_CHANNEL_INDEX,
            'name': INPUT_CHANNEL_NAME,
            'mean': float(x_mean[INPUT_CHANNEL_INDEX]),
            'std': float(x_std[INPUT_CHANNEL_INDEX]),
        }
    ],
    'target': {
        'mode': 'globally normalized residual correction',
        'y_mean': y_mean,
        'y_std': y_std,
    },
    'training': {
        'seed': SEED,
        'max_epochs': MAX_EPOCHS,
        'batch_size': BATCH_SIZE,
        'optimizer': 'Adam',
        'generator_lr': G_LEARNING_RATE,
        'discriminator_lr': D_LEARNING_RATE,
        'betas': list(ADAM_BETAS),
        'scheduler': 'CosineAnnealingLR',
        'eta_min': ETA_MIN,
        'reconstruction_warmup_epochs': RECONSTRUCTION_WARMUP_EPOCHS,
        'mixed_precision': use_amp,
        'gradient_clip_norm': GRADIENT_CLIP_NORM,
        'early_stopping_min_epoch': MIN_EPOCHS_BEFORE_STOP,
        'early_stopping_patience': EARLY_STOPPING_PATIENCE,
        'checkpoint_metric': 'pooled_validation_elevation_mae',
        'test_set_selection': False,
    },
    'loss': {
        'residual_l1_weight': RESIDUAL_L1_WEIGHT,
        'slope_l1_weight': SLOPE_L1_WEIGHT,
        'adversarial_bce_weight_after_warmup': ADVERSARIAL_WEIGHT,
        'natural_image_perceptual_loss': False,
    },
    'validity_rule': (
        'stored valid mask AND finite values in every stored x channel'
    ),
    'split_sha256': split_sha256,
    'normalization_sha256': norm_sha256,
    'phase8d_manifest_sha256': sha256_file(PHASE8D_MANIFEST_PATH),
}

hash_payload = dict(run_config)
hash_payload.pop('created_at_utc', None)
run_config_hash = stable_json_sha256(hash_payload)
run_config['run_config_sha256'] = run_config_hash
write_json(RUN_CONFIG_PATH, run_config)

reuse_run = False
existing_completion = (
    read_json(COMPLETION_MANIFEST_PATH)
    if COMPLETION_MANIFEST_PATH.exists()
    else None
)

if (
    REUSE_COMPLETED_RUN
    and not FORCE_RETRAIN
    and BEST_CHECKPOINT_PATH.exists()
    and existing_completion
):
    if str(existing_completion.get('rrdb_gan_lite_status', '')).lower() == 'completed':
        ckpt = torch.load(
            BEST_CHECKPOINT_PATH, map_location=device, weights_only=False
        )
        if ckpt.get('run_config_sha256') == run_config_hash:
            generator.load_state_dict(
                ckpt['generator_state_dict'], strict=True
            )
            reuse_run = True
            print(
                'Reusing configuration-compatible completed '
                'RRDB-GAN-lite generator.'
            )

history = []
best_epoch = None
best_val = None
stopped_epoch = None
training_start = time.perf_counter()

if not reuse_run:
    prior_paths = [
        BEST_CHECKPOINT_PATH,
        LAST_CHECKPOINT_PATH,
        TRAINING_HISTORY_PATH,
    ]
    if any(p.exists() for p in prior_paths):
        backup = (
            MODEL_ROOT
            / 'superseded_partial_runs'
            / datetime.now().strftime('%Y%m%dT%H%M%S')
        )
        backup.mkdir(parents=True, exist_ok=True)
        for p in prior_paths:
            if p.exists():
                shutil.move(str(p), str(backup / p.name))

    seed_everything(SEED)
    generator = RRDBLiteGenerator().to(device)
    discriminator = CompactPatchDiscriminator().to(device)

    g_opt = torch.optim.Adam(
        generator.parameters(),
        lr=G_LEARNING_RATE,
        betas=ADAM_BETAS,
    )
    d_opt = torch.optim.Adam(
        discriminator.parameters(),
        lr=D_LEARNING_RATE,
        betas=ADAM_BETAS,
    )

    g_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        g_opt, T_max=MAX_EPOCHS, eta_min=ETA_MIN
    )
    d_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        d_opt, T_max=MAX_EPOCHS, eta_min=ETA_MIN
    )

    g_scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    d_scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    adv_loss = nn.BCEWithLogitsLoss()

    best_mae = float('inf')
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        adversarial_active = epoch > RECONSTRUCTION_WARMUP_EPOCHS
        stage_name = 'GAN' if adversarial_active else 'WARMUP'

        train_metrics = train_epoch(
            generator,
            discriminator,
            train_loader,
            g_opt,
            d_opt,
            g_scaler,
            d_scaler,
            device,
            use_amp,
            adv_loss,
            adversarial_active,
        )

        val_metrics = evaluate_pooled(generator, val_loader, device)
        if not all(np.isfinite(v) for v in val_metrics.values()):
            raise FloatingPointError(
                'Non-finite RRDB-GAN-lite validation metric.'
            )

        g_lr = float(g_opt.param_groups[0]['lr'])
        d_lr = float(d_opt.param_groups[0]['lr'])

        improved = val_metrics['mae'] < best_mae - 1e-12
        if improved:
            best_mae = val_metrics['mae']
            best_epoch = epoch
            best_val = dict(val_metrics)
            no_improve = 0

            torch.save(
                {
                    'phase': PHASE,
                    'stage': STAGE,
                    'saved_at_utc': utc_now(),
                    'epoch': epoch,
                    'training_stage': stage_name,
                    'generator_state_dict': generator.state_dict(),
                    'discriminator_state_dict': discriminator.state_dict(),
                    'generator_optimizer_state_dict': g_opt.state_dict(),
                    'discriminator_optimizer_state_dict': d_opt.state_dict(),
                    'generator_scheduler_state_dict': g_sched.state_dict(),
                    'discriminator_scheduler_state_dict': d_sched.state_dict(),
                    'validation_metrics': val_metrics,
                    'generator_parameters': g_params,
                    'discriminator_parameters': d_params,
                    'run_config': run_config,
                    'run_config_sha256': run_config_hash,
                    'split_sha256': split_sha256,
                    'normalization_sha256': norm_sha256,
                },
                BEST_CHECKPOINT_PATH,
            )
        else:
            no_improve += 1

        g_sched.step()
        if adversarial_active:
            d_sched.step()

        row = {
            'epoch': epoch,
            'training_stage': stage_name,
            'adversarial_active': adversarial_active,
            'generator_lr': g_lr,
            'discriminator_lr': d_lr,
            **train_metrics,
            'val_valid_pixels': val_metrics['valid_pixels'],
            'val_mae': val_metrics['mae'],
            'val_rmse': val_metrics['rmse'],
            'val_bias': val_metrics['bias'],
            'improved': improved,
            'epochs_without_improvement': no_improve,
            'epoch_seconds': time.perf_counter() - epoch_start,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(TRAINING_HISTORY_PATH, index=False)

        torch.save(
            {
                'phase': PHASE,
                'stage': STAGE,
                'saved_at_utc': utc_now(),
                'epoch': epoch,
                'training_stage': stage_name,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'generator_optimizer_state_dict': g_opt.state_dict(),
                'discriminator_optimizer_state_dict': d_opt.state_dict(),
                'generator_scheduler_state_dict': g_sched.state_dict(),
                'discriminator_scheduler_state_dict': d_sched.state_dict(),
                'validation_metrics': val_metrics,
                'run_config': run_config,
                'run_config_sha256': run_config_hash,
            },
            LAST_CHECKPOINT_PATH,
        )

        print(
            f'Epoch {epoch:03d}/{MAX_EPOCHS} [{stage_name}] | '
            f'G={train_metrics["g_total"]:.6f} '
            f'(res={train_metrics["g_residual"]:.6f}, '
            f'slope={train_metrics["g_slope"]:.6f}, '
            f'adv={train_metrics["g_adversarial"]:.6f}) | '
            f'D={train_metrics["d_total"]:.6f} '
            f'(real={train_metrics["d_real"]:.6f}, '
            f'fake={train_metrics["d_fake"]:.6f}) | '
            f'val MAE={val_metrics["mae"]:.6f}, '
            f'RMSE={val_metrics["rmse"]:.6f}, '
            f'bias={val_metrics["bias"]:.6f} | '
            f'best={best_mae:.6f}@{best_epoch}'
        )

        if (
            epoch >= MIN_EPOCHS_BEFORE_STOP
            and no_improve >= EARLY_STOPPING_PATIENCE
        ):
            stopped_epoch = epoch
            print(
                f'Early stopping at epoch {epoch}; no validation-MAE '
                f'improvement for {EARLY_STOPPING_PATIENCE} epochs.'
            )
            break

    if not BEST_CHECKPOINT_PATH.exists():
        raise RuntimeError(
            'RRDB-GAN-lite training ended without a best checkpoint.'
        )

    ckpt = torch.load(
        BEST_CHECKPOINT_PATH, map_location=device, weights_only=False
    )
    generator.load_state_dict(ckpt['generator_state_dict'], strict=True)
    best_epoch = int(ckpt['epoch'])
    best_val = ckpt['validation_metrics']
else:
    ckpt = torch.load(
        BEST_CHECKPOINT_PATH, map_location=device, weights_only=False
    )
    best_epoch = int(ckpt['epoch'])
    best_val = ckpt['validation_metrics']

    if TRAINING_HISTORY_PATH.exists():
        history = pd.read_csv(TRAINING_HISTORY_PATH).to_dict(
            orient='records'
        )
        if history:
            stopped_epoch = int(history[-1]['epoch'])

training_wall_seconds = time.perf_counter() - training_start

# --------------------------------------------------------------------------------------------------
# 9. Save predictions and screening metrics
# --------------------------------------------------------------------------------------------------
@torch.inference_mode()
def save_predictions(generator, dataset, split_name, device):
    generator.eval()
    output_dir = PREDICTION_ROOT / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for old in output_dir.glob('*.npz'):
        old.unlink()

    rows = []
    pooled_abs = 0.0
    pooled_sq = 0.0
    pooled_signed = 0.0
    pooled_count = 0

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    for batch in loader:
        condition = batch['condition'].to(device, non_blocking=True)
        pred_norm = generator(condition).float()
        pred_residual = pred_norm * y_std + y_mean
        pred_dem = batch['srtm_bc'].to(device).float() + pred_residual

        pred_dem_np = pred_dem[0, 0].cpu().numpy().astype(np.float32)
        pred_res_np = pred_residual[0, 0].cpu().numpy().astype(np.float32)
        ref_np = batch['reference_dem'][0, 0].numpy().astype(np.float32)
        srtm_np = batch['srtm_bc'][0, 0].numpy().astype(np.float32)
        valid_np = batch['valid'][0, 0].numpy().astype(bool)

        err = pred_dem_np.astype(np.float64) - ref_np.astype(np.float64)
        values = err[valid_np]
        n = int(values.size)

        if n == 0:
            raise RuntimeError(
                f'Zero valid pixels in {batch["patch_name"][0]}'
            )

        abs_sum = float(np.abs(values).sum())
        sq_sum = float(np.square(values).sum())
        signed_sum = float(values.sum())

        mae = abs_sum / n
        rmse = math.sqrt(sq_sum / n)
        bias = signed_sum / n
        patch_name = batch['patch_name'][0]

        np.savez_compressed(
            output_dir / f'{patch_name}.npz',
            pred_dem=pred_dem_np,
            pred_residual=pred_res_np,
            reference_dem=ref_np,
            srtm_bc=srtm_np,
            valid=valid_np.astype(np.uint8),
            model_id=np.array(MODEL_ID),
            split=np.array(split_name),
            patch_name=np.array(patch_name),
            patch_id=np.array(batch['patch_id'][0]),
            roi_id=np.array(batch['roi_id'][0]),
            checkpoint_epoch=np.array(best_epoch, dtype=np.int32),
        )

        rows.append(
            {
                'model_id': MODEL_ID,
                'split': split_name,
                'patch_name': patch_name,
                'patch_id': batch['patch_id'][0],
                'roi_id': batch['roi_id'][0],
                'valid_pixels': n,
                'mae': mae,
                'rmse': rmse,
                'bias': bias,
                'checkpoint_epoch': best_epoch,
            }
        )

        pooled_abs += abs_sum
        pooled_sq += sq_sum
        pooled_signed += signed_sum
        pooled_count += n

    pooled = {
        'model_id': MODEL_ID,
        'split': split_name,
        'patches': len(rows),
        'valid_pixels': pooled_count,
        'mae': pooled_abs / pooled_count,
        'rmse': math.sqrt(pooled_sq / pooled_count),
        'bias': pooled_signed / pooled_count,
        'checkpoint_epoch': best_epoch,
    }
    return rows, pooled


val_rows, val_pooled = save_predictions(
    generator, val_dataset, 'val', device
)
test_rows, test_pooled = save_predictions(
    generator, test_dataset, 'test', device
)

if len(test_rows) != EXPECTED_TEST_PATCHES:
    raise RuntimeError(
        f'Expected {EXPECTED_TEST_PATCHES} test predictions, '
        f'found {len(test_rows)}.'
    )
if int(test_pooled['valid_pixels']) != EXPECTED_TEST_VALID_PIXELS:
    raise RuntimeError(
        f'Frozen test support changed: {test_pooled["valid_pixels"]}.'
    )

all_rows = pd.DataFrame(val_rows + test_rows)
all_rows.to_csv(PER_PATCH_METRICS_PATH, index=False)

roi_rows = []
for (split_name, roi), group in all_rows.groupby(
    ['split', 'roi_id'], sort=True
):
    weights = group['valid_pixels'].to_numpy(dtype=np.float64)
    roi_rows.append(
        {
            'model_id': MODEL_ID,
            'split': split_name,
            'roi_id': roi,
            'patches': len(group),
            'valid_pixels': int(weights.sum()),
            'valid_weighted_patch_mae': float(
                np.average(group['mae'], weights=weights)
            ),
            'valid_weighted_patch_rmse': float(
                np.average(group['rmse'], weights=weights)
            ),
            'valid_weighted_patch_bias': float(
                np.average(group['bias'], weights=weights)
            ),
            'macro_patch_mae': float(group['mae'].mean()),
            'macro_patch_rmse': float(group['rmse'].mean()),
            'macro_patch_bias': float(group['bias'].mean()),
        }
    )

pd.DataFrame(roi_rows).to_csv(PER_ROI_METRICS_PATH, index=False)
pd.DataFrame([val_pooled, test_pooled]).to_csv(
    POOLED_METRICS_PATH, index=False
)

# --------------------------------------------------------------------------------------------------
# 10. Generator efficiency
# --------------------------------------------------------------------------------------------------
@torch.inference_mode()
def measure_efficiency(model, device, repeats=100, warmup=20):
    model.eval()
    sample = torch.zeros(
        (1, 1, PATCH_SIZE, PATCH_SIZE), device=device
    )

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        for _ in range(warmup):
            _ = model(sample)
        torch.cuda.synchronize(device)

        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = model(sample)
            end.record()
            torch.cuda.synchronize(device)
            times.append(float(start.elapsed_time(end)))

        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        for _ in range(warmup):
            _ = model(sample)

        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            _ = model(sample)
            times.append((time.perf_counter() - t) * 1000)

        peak = None

    return {
        'device': str(device),
        'gpu_name': (
            torch.cuda.get_device_name(0)
            if device.type == 'cuda'
            else None
        ),
        'input_shape': [1, 1, PATCH_SIZE, PATCH_SIZE],
        'warmup_runs': warmup,
        'timed_runs': repeats,
        'latency_mean_ms': float(np.mean(times)),
        'latency_std_ms': float(np.std(times)),
        'latency_median_ms': float(np.median(times)),
        'peak_gpu_memory_bytes': peak,
        'peak_gpu_memory_mib': (
            peak / 1024**2 if peak is not None else None
        ),
        'generator_parameters': g_params,
        'discriminator_parameters_training_only': d_params,
    }


efficiency = measure_efficiency(generator, device)
write_json(EFFICIENCY_PATH, efficiency)

# --------------------------------------------------------------------------------------------------
# 11. Comparison, registry and manifest
# --------------------------------------------------------------------------------------------------
def read_test_row(path):
    df = pd.read_csv(path)
    rows = df[df['split'] == 'test']
    if len(rows) != 1:
        raise RuntimeError(f'Expected one test row in {path}.')
    return rows.iloc[0]


srcnn = read_test_row(SRCNN_METRICS_PATH)
edsr = read_test_row(EDSR_METRICS_PATH)
pix2pix = read_test_row(PIX2PIX_METRICS_PATH)

comparison = pd.DataFrame(
    [
        {
            'model_id': 'srcnn_dem',
            'display_name': 'SRCNN-DEM',
            'parameters': int(
                phase8b_manifest['srcnn']['parameter_count']
            ),
            'test_mae': float(srcnn['mae']),
            'test_rmse': float(srcnn['rmse']),
            'test_bias': float(srcnn['bias']),
        },
        {
            'model_id': 'edsr_lite_dem',
            'display_name': 'EDSR-lite-DEM',
            'parameters': int(
                phase8c_manifest['edsr_lite']['parameter_count']
            ),
            'test_mae': float(edsr['mae']),
            'test_rmse': float(edsr['rmse']),
            'test_bias': float(edsr['bias']),
        },
        {
            'model_id': 'pix2pix_dem_optical',
            'display_name': 'Pix2Pix-DEM+Optical',
            'parameters': int(
                phase8d_manifest['pix2pix']['generator_parameter_count']
            ),
            'test_mae': float(pix2pix['mae']),
            'test_rmse': float(pix2pix['rmse']),
            'test_bias': float(pix2pix['bias']),
        },
        {
            'model_id': MODEL_ID,
            'display_name': DISPLAY_NAME,
            'parameters': g_params,
            'test_mae': float(test_pooled['mae']),
            'test_rmse': float(test_pooled['rmse']),
            'test_bias': float(test_pooled['bias']),
        },
    ]
)

for reference_id, reference_row in [
    ('srcnn', srcnn),
    ('edsr', edsr),
    ('pix2pix', pix2pix),
]:
    comparison[
        f'mae_improvement_vs_{reference_id}_percent'
    ] = (
        (float(reference_row['mae']) - comparison['test_mae'])
        / float(reference_row['mae'])
        * 100
    )
    comparison[
        f'rmse_improvement_vs_{reference_id}_percent'
    ] = (
        (float(reference_row['rmse']) - comparison['test_rmse'])
        / float(reference_row['rmse'])
        * 100
    )

comparison.to_csv(COMPARISON_PATH, index=False)

update_registry(
    registry,
    MODEL_ID,
    {
        'status': 'completed',
        'generator_parameter_count': g_params,
        'discriminator_parameter_count': d_params,
        'checkpoint': str(BEST_CHECKPOINT_PATH),
        'best_epoch': best_epoch,
        'validation_mae': val_pooled['mae'],
        'validation_rmse': val_pooled['rmse'],
        'validation_bias': val_pooled['bias'],
        'test_screening_mae': test_pooled['mae'],
        'test_screening_rmse': test_pooled['rmse'],
        'test_screening_bias': test_pooled['bias'],
        'prediction_root': str(PREDICTION_ROOT),
        'final_terrain_hydrology_status': (
            'pending_phase8F_unified_evaluator'
        ),
    },
)

registry['last_updated_at_utc'] = utc_now()
registry['last_completed_stage'] = STAGE
write_json(REGISTRY_JSON_PATH, registry)
pd.DataFrame(registry.get('baselines', [])).to_csv(
    REGISTRY_CSV_PATH, index=False
)

rrdb_row = comparison[comparison['model_id'] == MODEL_ID].iloc[0]

run_summary = {
    'phase': PHASE,
    'stage': STAGE,
    'completed_at_utc': utc_now(),
    'rrdb_gan_lite_status': 'completed',
    'reused_completed_run': reuse_run,
    'generator_parameters': g_params,
    'discriminator_parameters': d_params,
    'best_epoch': best_epoch,
    'stopped_epoch': stopped_epoch,
    'best_validation_metrics': best_val,
    'validation_pooled_metrics': val_pooled,
    'test_screening_pooled_metrics': test_pooled,
    'efficiency': efficiency,
    'training_wall_seconds_this_execution': training_wall_seconds,
    'comparisons': {
        'mae_improvement_vs_srcnn_percent': float(
            rrdb_row['mae_improvement_vs_srcnn_percent']
        ),
        'rmse_improvement_vs_srcnn_percent': float(
            rrdb_row['rmse_improvement_vs_srcnn_percent']
        ),
        'mae_improvement_vs_edsr_percent': float(
            rrdb_row['mae_improvement_vs_edsr_percent']
        ),
        'rmse_improvement_vs_edsr_percent': float(
            rrdb_row['rmse_improvement_vs_edsr_percent']
        ),
        'mae_improvement_vs_pix2pix_percent': float(
            rrdb_row['mae_improvement_vs_pix2pix_percent']
        ),
        'rmse_improvement_vs_pix2pix_percent': float(
            rrdb_row['rmse_improvement_vs_pix2pix_percent']
        ),
    },
    'qualification': (
        'Elevation values are Phase-8E screening metrics; terrain and '
        'hydrology remain pending Phase-8F.'
    ),
}
write_json(RUN_SUMMARY_PATH, run_summary)

completion_manifest = {
    'phase': PHASE,
    'stage': STAGE,
    'status': 'COMPLETED',
    'completed_at_utc': utc_now(),
    'rrdb_gan_lite_status': 'completed',
    'training_performed': not reuse_run,
    'reused_completed_run': reuse_run,
    'hard_gates': {
        'phase8A_completed': True,
        'phase8B_srcnn_completed': True,
        'phase8C_edsr_completed': True,
        'phase8D_pix2pix_completed': True,
        'split_counts_verified': split_counts == EXPECTED_SPLIT_COUNTS,
        'split_sha256_verified': True,
        'normalization_sha256_verified': True,
        'one_channel_contract_verified': True,
        'reconstruction_warmup_verified': (
            RECONSTRUCTION_WARMUP_EPOCHS == 10
        ),
        'generator_parameter_count_verified': (
            g_params == EXPECTED_GENERATOR_PARAMETERS
        ),
        'discriminator_parameter_count_verified': (
            d_params == EXPECTED_DISCRIMINATOR_PARAMETERS
        ),
        'generator_budget_verified': (
            g_params <= GENERATOR_PARAMETER_BUDGET
        ),
        'discriminator_budget_verified': (
            d_params <= DISCRIMINATOR_PARAMETER_BUDGET
        ),
        'validation_checkpoint_selection_only': True,
        'test_prediction_count_verified': (
            len(test_rows) == EXPECTED_TEST_PATCHES
        ),
        'test_valid_pixels_verified': (
            int(test_pooled['valid_pixels'])
            == EXPECTED_TEST_VALID_PIXELS
        ),
        'no_test_tuning': True,
        'no_optical_or_derivative_inputs': True,
        'no_natural_image_perceptual_loss': True,
    },
    'rrdb_gan_lite': {
        'generator_parameter_count': g_params,
        'discriminator_parameter_count': d_params,
        'best_epoch': best_epoch,
        'stopped_epoch': stopped_epoch,
        'checkpoint': str(BEST_CHECKPOINT_PATH),
        'checkpoint_sha256': sha256_file(BEST_CHECKPOINT_PATH),
        'run_config': str(RUN_CONFIG_PATH),
        'run_config_sha256': run_config_hash,
        'validation_metrics': val_pooled,
        'test_screening_metrics': test_pooled,
        'efficiency': efficiency,
    },
    'outputs': {
        'training_history': str(TRAINING_HISTORY_PATH),
        'per_patch_metrics': str(PER_PATCH_METRICS_PATH),
        'per_roi_metrics': str(PER_ROI_METRICS_PATH),
        'pooled_metrics': str(POOLED_METRICS_PATH),
        'efficiency': str(EFFICIENCY_PATH),
        'predictions': str(PREDICTION_ROOT),
        'comparison': str(COMPARISON_PATH),
        'run_summary': str(RUN_SUMMARY_PATH),
        'registry_json': str(REGISTRY_JSON_PATH),
        'registry_csv': str(REGISTRY_CSV_PATH),
    },
    'next_stage': (
        'Phase-8F — unified elevation, terrain and frozen '
        'Phase-7D hydrology benchmark.'
    ),
}
write_json(COMPLETION_MANIFEST_PATH, completion_manifest)

# --------------------------------------------------------------------------------------------------
# 12. Console summary
# --------------------------------------------------------------------------------------------------
print('\n' + '=' * 120)
print('PHASE-8E — RRDB-GAN-LITE-DEM')
print('=' * 120)
print(f'Python                  : {platform.python_version()}')
print(f'PyTorch                 : {torch.__version__}')
print(f'Device                  : {device}')
print(
    f'GPU                     : '
    f'{torch.cuda.get_device_name(0) if device.type == "cuda" else "None"}'
)
print('Status                  : COMPLETED')
print(
    f'Training performed      : '
    f'{"NO (reused)" if reuse_run else "YES"}'
)
print(
    f'Generator parameters    : '
    f'{g_params:,} / {GENERATOR_PARAMETER_BUDGET:,}'
)
print(
    f'Discriminator parameters: '
    f'{d_params:,} / {DISCRIMINATOR_PARAMETER_BUDGET:,}'
)
print(f'Architecture            : {RRDB_FEATURES} features, {RRDB_BLOCKS} RRDB blocks')
print(f'Reconstruction warm-up  : {RECONSTRUCTION_WARMUP_EPOCHS} epochs')
print(f'Best epoch              : {best_epoch}')
print(f'Stopped epoch           : {stopped_epoch}')
print(f'Validation pixels       : {val_pooled["valid_pixels"]:,}')
print(f'Validation MAE          : {val_pooled["mae"]:.6f} m')
print(f'Validation RMSE         : {val_pooled["rmse"]:.6f} m')
print(f'Validation bias         : {val_pooled["bias"]:.6f} m')
print(
    f'Test patches            : '
    f'{len(test_rows)} / {EXPECTED_TEST_PATCHES}'
)
print(
    f'Test-valid pixels       : '
    f'{test_pooled["valid_pixels"]:,} / '
    f'{EXPECTED_TEST_VALID_PIXELS:,}'
)
print(f'Test screening MAE      : {test_pooled["mae"]:.6f} m')
print(f'Test screening RMSE     : {test_pooled["rmse"]:.6f} m')
print(f'Test screening bias     : {test_pooled["bias"]:.6f} m')
print(
    f'MAE vs SRCNN            : '
    f'{float(rrdb_row["mae_improvement_vs_srcnn_percent"]):+.3f}%'
)
print(
    f'RMSE vs SRCNN           : '
    f'{float(rrdb_row["rmse_improvement_vs_srcnn_percent"]):+.3f}%'
)
print(
    f'MAE vs EDSR-lite        : '
    f'{float(rrdb_row["mae_improvement_vs_edsr_percent"]):+.3f}%'
)
print(
    f'RMSE vs EDSR-lite       : '
    f'{float(rrdb_row["rmse_improvement_vs_edsr_percent"]):+.3f}%'
)
print(
    f'MAE vs Pix2Pix          : '
    f'{float(rrdb_row["mae_improvement_vs_pix2pix_percent"]):+.3f}%'
)
print(
    f'RMSE vs Pix2Pix         : '
    f'{float(rrdb_row["rmse_improvement_vs_pix2pix_percent"]):+.3f}%'
)
print(
    f'Inference latency       : '
    f'{efficiency["latency_mean_ms"]:.3f} ms/patch'
)
if efficiency['peak_gpu_memory_mib'] is not None:
    print(
        f'Peak GPU memory         : '
        f'{efficiency["peak_gpu_memory_mib"]:.2f} MiB'
    )

print('\nSaved outputs:')
print(f'Best checkpoint         : {BEST_CHECKPOINT_PATH}')
print(f'Training history        : {TRAINING_HISTORY_PATH}')
print(f'Predictions             : {PREDICTION_ROOT}')
print(f'Pooled metrics          : {POOLED_METRICS_PATH}')
print(f'Comparison              : {COMPARISON_PATH}')
print(f'Completion manifest     : {COMPLETION_MANIFEST_PATH}')

print('\nAll Phase-8E hard gates passed.')
print(
    'NEXT: Phase-8F — unified elevation, terrain and frozen '
    'Phase-7D hydrology benchmark.'
)
