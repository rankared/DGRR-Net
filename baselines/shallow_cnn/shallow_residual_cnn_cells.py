# Code cells copied unchanged from the Colab notebook that trained this model.
# Cells are concatenated in execution order; the saved cell outputs confirm the deposited run.

# ---- notebook code cell 40 (execution count 9) ----
class B4bPatchDataset(Dataset):
    def __init__(self, split_csv, split_name, norm_stats=None, compute_norm=False):
        self.split_csv = Path(split_csv)
        self.df_all = pd.read_csv(split_csv)

        self.df = self.df_all[self.df_all["split"] == split_name].reset_index(drop=True)
        self.split_name = split_name

        if len(self.df) == 0:
            raise ValueError(f"No samples found for split={split_name} in {split_csv}")

        self.norm_stats = norm_stats

        if compute_norm:
            self.norm_stats = self.compute_norm_stats()

        if self.norm_stats is None:
            raise ValueError("norm_stats must be provided unless compute_norm=True")

    def compute_norm_stats(self):
        x_sum = np.zeros(10, dtype=np.float64)
        x_sumsq = np.zeros(10, dtype=np.float64)
        x_count = np.zeros(10, dtype=np.float64)

        y_sum = 0.0
        y_sumsq = 0.0
        y_count = 0.0

        for path in self.df["patch_file"].tolist():
            data = np.load(path)

            x = data["x"].astype(np.float32)
            y = data["residual"].astype(np.float32)

            for c in range(10):
                xc = x[c]
                m = np.isfinite(xc)
                x_sum[c] += np.nansum(xc[m])
                x_sumsq[c] += np.nansum(xc[m] ** 2)
                x_count[c] += m.sum()

            my = np.isfinite(y)
            y_sum += np.nansum(y[my])
            y_sumsq += np.nansum(y[my] ** 2)
            y_count += my.sum()

        x_mean = x_sum / np.maximum(x_count, 1)
        x_var = (x_sumsq / np.maximum(x_count, 1)) - (x_mean ** 2)
        x_std = np.sqrt(np.maximum(x_var, 1e-8))

        y_mean = y_sum / max(y_count, 1)
        y_var = (y_sumsq / max(y_count, 1)) - (y_mean ** 2)
        y_std = math.sqrt(max(y_var, 1e-8))

        stats = {
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "y_mean": float(y_mean),
            "y_std": float(y_std),
        }

        return stats

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        data = np.load(row["patch_file"])

        x = data["x"].astype(np.float32)
        y = data["residual"].astype(np.float32)

        valid = data["valid"].astype(np.float32)
        valid = valid * np.isfinite(y).astype(np.float32)

        x_mean = np.array(self.norm_stats["x_mean"], dtype=np.float32)[:, None, None]
        x_std = np.array(self.norm_stats["x_std"], dtype=np.float32)[:, None, None]

        y_mean = np.float32(self.norm_stats["y_mean"])
        y_std = np.float32(self.norm_stats["y_std"])

        x = (x - x_mean) / x_std
        y = (y - y_mean) / y_std

        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y[None, :, :]),
            "mask": torch.from_numpy(valid[None, :, :]),
            "roi_id": row["roi_id"],
            "patch_file": row["patch_file"]
        }

# ---- notebook code cell 42 (execution count 11) ----
class B4bDerivativeGuidedResidualCNN(nn.Module):
    """
    B4b derivative-guided residual CNN.
    Input: 10 channels
    Output: 1 residual channel
    """
    def __init__(self, in_channels=10):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.net(x)


model_tmp = B4bDerivativeGuidedResidualCNN(in_channels=10)
num_params = sum(p.numel() for p in model_tmp.parameters())

print("B4b parameter count:", num_params)

# ---- notebook code cell 47 (execution count 17) ----
def evaluate_model(model, loader, norm_stats, device):
    model.eval()

    y_mean = norm_stats["y_mean"]
    y_std = norm_stats["y_std"]

    overall_acc = init_metric_accumulator()
    roi_accs = defaultdict(init_metric_accumulator)

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            roi_ids = batch["roi_id"]

            pred = model(x)

            pred_m = pred * y_std + y_mean
            y_m = y * y_std + y_mean

            update_metric_accumulator(overall_acc, pred_m, y_m, mask)

            for i, roi_id in enumerate(roi_ids):
                update_metric_accumulator(
                    roi_accs[roi_id],
                    pred_m[i:i+1],
                    y_m[i:i+1],
                    mask[i:i+1]
                )

    overall_metrics = finalize_metrics(overall_acc)

    per_roi_rows = []
    for roi_id, acc in roi_accs.items():
        m = finalize_metrics(acc)
        row = {"roi_id": roi_id}
        row.update(m)
        per_roi_rows.append(row)

    per_roi_df = pd.DataFrame(per_roi_rows).sort_values("roi_id").reset_index(drop=True)

    return overall_metrics, per_roi_df


def train_b4b_protocol(
    split_csv,
    experiment_name,
    train_split="train",
    val_split="val",
    test_split="test",
    epochs=80,
    batch_size=4,
    lr=1e-3,
    lambda_slope=0.25
):
    exp_dir = DIRS["models"] / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*100)
    print("Experiment:", experiment_name)
    print("Split CSV:", split_csv)
    print("Train split:", train_split, "| Val split:", val_split, "| Test split:", test_split)
    print("="*100)

    train_ds = B4bPatchDataset(split_csv, train_split, compute_norm=True)
    norm_stats = train_ds.norm_stats

    val_ds = B4bPatchDataset(split_csv, val_split, norm_stats=norm_stats)
    test_ds = B4bPatchDataset(split_csv, test_split, norm_stats=norm_stats)

    with open(exp_dir / "norm_stats.json", "w") as f:
        json.dump(norm_stats, f, indent=2)

    print("Dataset sizes:")
    print("Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))
    print("Residual normalization mean/std:", norm_stats["y_mean"], norm_stats["y_std"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = B4bDerivativeGuidedResidualCNN(in_channels=10).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_val_mae = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()

        train_loss_sum = 0.0
        train_res_sum = 0.0
        train_slope_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                pred = model(x)
                loss, res_loss, slope_loss = b4b_loss(
                    pred, y, mask, lambda_slope=lambda_slope
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.detach().item()
            train_res_sum += res_loss.item()
            train_slope_sum += slope_loss.item()
            n_batches += 1

        scheduler.step()

        val_metrics, val_roi_df = evaluate_model(model, val_loader, norm_stats, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(n_batches, 1),
            "train_residual_loss": train_res_sum / max(n_batches, 1),
            "train_slope_loss": train_slope_sum / max(n_batches, 1),
            "val_MAE": val_metrics["MAE"],
            "val_RMSE": val_metrics["RMSE"],
            "val_Bias": val_metrics["Bias"],
            "val_Slope_MAE": val_metrics["Slope_MAE"],
            "lr": optimizer.param_groups[0]["lr"]
        }

        history.append(row)

        if val_metrics["MAE"] < best_val_mae:
            best_val_mae = val_metrics["MAE"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "norm_stats": norm_stats,
                    "epoch": epoch,
                    "best_val_mae": best_val_mae,
                    "num_params": num_params,
                    "lambda_slope": lambda_slope,
                    "experiment_name": experiment_name
                },
                exp_dir / "best_model.pt"
            )

            val_roi_df.to_csv(exp_dir / "best_val_per_roi_metrics.csv", index=False)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"loss={row['train_loss']:.4f} | "
                f"val MAE={row['val_MAE']:.4f}, RMSE={row['val_RMSE']:.4f}, "
                f"Bias={row['val_Bias']:.4f}, SlopeMAE={row['val_Slope_MAE']:.4f}"
            )

    history_df = pd.DataFrame(history)
    history_df.to_csv(exp_dir / "training_history.csv", index=False)

    ckpt = torch.load(exp_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics, test_roi_df = evaluate_model(model, test_loader, norm_stats, device)

    with open(exp_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    test_roi_df.to_csv(exp_dir / "test_per_roi_metrics.csv", index=False)

    summary = {
        "experiment_name": experiment_name,
        "split_csv": str(split_csv),
        "train_split": train_split,
        "val_split": val_split,
        "test_split": test_split,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "lambda_slope": lambda_slope,
        "num_params": num_params,
        "best_val_mae": best_val_mae,
        "test_metrics": test_metrics,
        "model_path": str(exp_dir / "best_model.pt")
    }

    with open(exp_dir / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nBest val MAE:", best_val_mae)
    print("Test metrics:")
    print(json.dumps(test_metrics, indent=2))

    print("\nPer-ROI test metrics:")
    display(test_roi_df)

    print("\nSaved experiment to:")
    print(exp_dir)

    return summary, history_df, test_roi_df

print("Step 21 train_b4b_protocol function defined.")

# ---- notebook code cell 49 (execution count 19) ----
summary_A, history_A, test_roi_A = train_b4b_protocol(
    split_csv=protocolA_csv,
    experiment_name="A_pooled_multiroi_spatial_B4b_lambda0p25",
    train_split="train",
    val_split="val",
    test_split="test",
    epochs=80,
    batch_size=4,
    lr=1e-3,
    lambda_slope=0.25
)
