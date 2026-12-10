#!/usr/bin/env python3
"""Score a trained model, calibrated SRTM or a null surface on the validation or test patches.

  # a deposited or newly trained checkpoint
  python scripts/evaluate.py --surface checkpoint --checkpoint checkpoints/dgrr_net_seed42_model.pt \
      --split split/split.csv --patches data/patches \
      --normalization normalization/normalization.json --partition test --out eval/dgrr_net_seed42
  # calibrated SRTM, or one of the six null surfaces
  python scripts/evaluate.py --surface calibrated_srtm ...
  python scripts/evaluate.py --surface gaussian_srtm_sigma_2m ...

Writes per_patch_metrics.csv, per_region_metrics.csv and pooled_metrics.json with the
elevation, terrain and drainage metrics of the article. Prediction follows the
executed inference code (AMP float16 forward pass; residual de-normalized and added
to calibrated SRTM); every metric comes from dgrr_net/evaluator.py, unchanged.
Use --save-predictions to keep one .npz per patch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dgrr_net import data, null_surfaces  # noqa: E402
from dgrr_net import evaluator as E  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--surface", required=True,
                    help="checkpoint, calibrated_srtm, flat_surface or gaussian_srtm_sigma_{2,4,8,16,32}m")
    ap.add_argument("--checkpoint", help="required with --surface checkpoint")
    ap.add_argument("--split", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--normalization", required=True)
    ap.add_argument("--partition", choices=["val", "test"], default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-predictions", action="store_true")
    return ap.parse_args()


def patch_batches(core, df, partition, norm, variant, cfg, seed):
    """Yield the executed inference pipeline's batches for one partition."""
    import torch
    from torch.utils.data import DataLoader

    class InferenceDataset(core.CommonDataset):  # same adapter, val/test permitted
        def __init__(self):
            core.ProtocolADualScaleDataset.__init__(self, df, partition, norm)
            self.variant = variant

    loader = DataLoader(InferenceDataset(), batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=cfg["amp"], drop_last=False,
                        generator=torch.Generator().manual_seed(seed))
    yield from loader


def deterministic_runtime():
    """Same GPU settings as the executed inference (training runner's configure_runtime)."""
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main():
    a = parse()
    # cuBLAS needs this before torch is imported, so re-launch if it is missing.
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        os.execvpe(sys.executable, [sys.executable, *sys.argv],
                   {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    import torch
    from dgrr_net import core
    deterministic_runtime()

    cfg = data.training_config()
    df = data.load_split(a.split, a.patches)
    norm = data.load_normalization(a.normalization)
    expected = df[df.split == a.partition].set_index(["roi_id", "patch_name"]).sort_index()

    model, variant, seed, name = None, "E2c", 42, a.surface
    if a.surface == "checkpoint":
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        variant, seed = ck["variant"], int(ck["seed"])
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        core.seed_all(seed)
        model = core.make_model(variant, cfg).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        name = Path(a.checkpoint).stem
    elif a.surface != "calibrated_srtm" and a.surface not in null_surfaces.SURFACES:
        raise SystemExit(f"unknown surface {a.surface}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store, regions, rows = E.empty(), {}, []
    seen = set()
    with torch.no_grad():
        for batch in patch_batches(core, df, a.partition, norm, variant, cfg, seed):
            if model is not None:  # as in the executed inference: all arithmetic on the GPU
                dev = next(model.parameters()).device
                x = batch["x"].to(dev, non_blocking=True)
                base_dev = batch["srtm_bc"].to(dev, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=cfg["amp"] and x.is_cuda):
                    yn = model(x)
                residual = yn.float() * float(norm["y_std"]) + float(norm["y_mean"])
                pred_all = (base_dev + residual).cpu()
            for i, source in enumerate(batch["patch_file"]):
                roi, pname = batch["roi_id"][i], Path(source).name
                ref = batch["dep3"][i, 0].numpy()
                valid = batch["valid"][i, 0].numpy().astype(np.uint8)
                base = batch["srtm_bc"][i, 0].numpy()
                if model is not None:
                    pred = pred_all[i, 0].numpy()
                elif a.surface == "calibrated_srtm":
                    pred = base
                else:
                    pred = null_surfaces.null_dem(base, valid.astype(bool),
                                                  null_surfaces.SURFACES[a.surface])
                c = E.reference_context(ref, valid)
                ps, hydro_row = E.patch_store(pred, c, return_metrics=True)
                m = E.summary(ps)
                m.update(hydro_row)
                rows.append(dict(surface=name, split=a.partition, roi_id=roi, patch_name=pname, **m))
                E.merge(store, ps)
                E.merge(regions.setdefault(roi, E.empty()), ps)
                seen.add((roi, pname))
                if a.save_predictions:
                    p = out / "predictions" / roi / pname
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(p, pred_dem=np.asarray(pred, np.float32), reference_dem=ref,
                                        srtm_bc=base, valid_mask=valid)
    if seen != set(expected.index):
        raise RuntimeError("patch coverage differs from the split")
    pd.DataFrame(rows).to_csv(out / "per_patch_metrics.csv", index=False)
    pd.DataFrame([dict(surface=name, roi_id=r, **E.summary(s)) for r, s in sorted(regions.items())]
                 ).to_csv(out / "per_region_metrics.csv", index=False)
    pooled = dict(surface=name, split=a.partition, **E.summary(store))
    (out / "pooled_metrics.json").write_text(json.dumps(pooled, indent=2, default=float) + "\n")
    print(json.dumps({k: pooled[k] for k in ("surface", "patches", "elevation_mae", "slope_deg_rmse",
                                             "laplacian_m_per_m2_rmse", "stream_1000m2_tol2_f1")},
                     default=float))


if __name__ == "__main__":
    main()
