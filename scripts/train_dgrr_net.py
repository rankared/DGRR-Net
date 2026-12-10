#!/usr/bin/env python3
"""Train DGRR-Net, a conditioning variant or an input ablation for one seed.

  python scripts/train_dgrr_net.py --model dgrr_net --seed 42 \
      --split split/split.csv --patches data/patches \
      --normalization normalization/normalization.json --out runs/

Models: dgrr_net, global_only_conditioning, local_only_conditioning, without_naip,
without_terrain_derivatives. Seeds used in the article: 42, 123, 2026.

The loop is the one that produced the deposited checkpoints: same model, data
pipeline, loss, AMP training step, validation metric, checkpoint rule (minimum
pooled validation elevation MAE, earliest epoch on exact ties) and cosine
schedule (dgrr_net/core.py and dgrr_net/training_helpers.py, unchanged). Test
patches are never opened. Bit-identical weights need the same GPU type and
library versions (configs/training.json, `runtime_used`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


def parse():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--split", required=True)
    ap.add_argument("--patches", required=True, help="folder holding <roi_id>/<patch_name>.npz")
    ap.add_argument("--normalization", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-patches", action="store_true",
                    help="check every train/val/test patch against configs/patch_sha256.csv")
    return ap.parse_args()


def main():
    a = parse()
    # Deterministic runtime: these must be set before torch is imported, so re-launch if needed.
    env = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(a.seed)}
    if any(os.environ.get(k) != v for k, v in env.items()):
        os.execvpe(sys.executable, [sys.executable, *sys.argv], {**os.environ, **env})

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pandas as pd
    import torch
    from dgrr_net import core, data
    from dgrr_net import training_helpers as H

    if a.model not in data.MODELS:
        raise SystemExit(f"--model must be one of {sorted(data.MODELS)}")
    variant = data.MODELS[a.model]
    cfg = data.training_config()
    run_id = f"{a.model}_seed{a.seed}"

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (the article used an NVIDIA Tesla T4).")
    device = torch.device("cuda:0")
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(device))

    hashes = Path(__file__).resolve().parents[1] / "configs" / "patch_sha256.csv"
    df = data.load_split(a.split, a.patches, hashes if a.verify_patches else None)
    df = df[df.split.isin(["train", "val"])].copy()
    norm = data.load_normalization(a.normalization)

    out = Path(a.out) / run_id
    out.mkdir(parents=True, exist_ok=False)
    spec = dict(model=a.model, variant=variant, seed=a.seed, training=cfg, runtime=runtime)
    (out / "run_spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    spec_sha = data.sha256(out / "run_spec.json")

    core.seed_all(a.seed)
    model = core.make_model(variant, cfg).to(device)
    train_loader, val_loader = core.make_loaders(df, norm, variant, a.seed, cfg)
    opt, sched, scaler = core.make_optimization(model, cfg)

    best_mae, best_epoch, best, best_metrics, history = float("inf"), 0, None, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        lr = float(opt.param_groups[0]["lr"])
        steps = [H.train_batch(core, model, opt, scaler, batch, cfg, device) for batch in train_loader]
        with torch.no_grad():
            metrics, _ = core.evaluate_validation(model, val_loader, norm, cfg, device)
        metrics = {k: (int(v) if k in ("valid_pixels", "valid_slope_pairs") else float(v))
                   for k, v in metrics.items()}
        if core.checkpoint_improved(metrics["mae"], best_mae):
            best_mae, best_epoch = metrics["mae"], epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(metrics)
        sched.step()
        n = len(steps)
        history.append(dict(epoch=epoch, lr=lr, next_lr=float(opt.param_groups[0]["lr"]),
                            actual_updates=sum(int(s["updated"]) for s in steps),
                            best_epoch=best_epoch, best_mae=best_mae,
                            **{"train_" + k: sum(s[k] for s in steps) / n
                               for k in ("total", "residual", "slope")},
                            **{"val_" + k: v for k, v in metrics.items()}))
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | val MAE {metrics['mae']:.6f} | "
              f"best {best_mae:.6f} @ {best_epoch}", flush=True)

    torch.save(dict(model_state_dict=best, best_epoch=best_epoch, validation_metrics=best_metrics,
                    run_spec_sha256=spec_sha, variant=variant, seed=a.seed), out / "best_model.pt")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    (out / "best_validation_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
    if not math.isfinite(best_mae):
        raise RuntimeError("no finite validation MAE")
    print(f"Done: {run_id}, selected epoch {best_epoch}, validation MAE {best_mae:.6f}")


if __name__ == "__main__":
    main()
