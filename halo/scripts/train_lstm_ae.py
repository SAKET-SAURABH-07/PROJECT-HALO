"""
PROJECT HALO - LSTM Autoencoder Training Script (Configurable for Phase 2 & Ablations)
======================================================================================
Architecture:
  - Input: (batch_size, W, input_dim)
  - Encoder: LSTM(64) + Dropout(0.1) -> LSTM(latent_dim) -> Latent Vector (latent_dim)
  - Decoder: RepeatVector(W) -> LSTM(latent_dim) -> LSTM(64) -> Linear(input_dim)
  - Loss: MSE
  - Optimizer: Adam, lr=0.001 with CosineAnnealingLR to 0.00001 over planned epochs
  - Checkpointing every epoch (latest & best)
  - Validation computed on normal validation windows only (is_normal_window == 1)
"""

import os
import sys
import time
import argparse
import json
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(__file__), '..', '.cache', 'mpl')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.set_num_threads(6)


class HALOLSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=2, latent_dim=32, W=48, dropout_rate=0.1):
        super().__init__()
        self.W = W
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        
        # Encoder
        self.enc_lstm1 = nn.LSTM(input_size=input_dim, hidden_size=64, batch_first=True)
        self.enc_dropout = nn.Dropout(dropout_rate)
        self.enc_lstm2 = nn.LSTM(input_size=64, hidden_size=latent_dim, batch_first=True)
        
        # Decoder
        self.dec_lstm1 = nn.LSTM(input_size=latent_dim, hidden_size=latent_dim, batch_first=True)
        self.dec_lstm2 = nn.LSTM(input_size=latent_dim, hidden_size=64, batch_first=True)
        self.dec_dense = nn.Linear(in_features=64, out_features=input_dim)

    def encode(self, x):
        # x: (B, W, input_dim)
        out, _ = self.enc_lstm1(x)              # (B, W, 64)
        out = self.enc_dropout(out)
        _, (h_n, _) = self.enc_lstm2(out)        # h_n: (1, B, latent_dim)
        latent = h_n.squeeze(0)                  # (B, latent_dim)
        return latent

    def decode(self, latent):
        # latent: (B, latent_dim)
        rep = latent.unsqueeze(1).repeat(1, self.W, 1)  # (B, W, latent_dim)
        out, _ = self.dec_lstm1(rep)                    # (B, W, latent_dim)
        out, _ = self.dec_lstm2(out)                    # (B, W, 64)
        rec = self.dec_dense(out)                       # (B, W, input_dim)
        return rec

    def forward(self, x):
        latent = self.encode(x)
        rec = self.decode(latent)
        return rec


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train():
    parser = argparse.ArgumentParser(description="Train HALO LSTM Autoencoder")
    parser.add_argument("--W", type=int, default=48, choices=[24, 48], help="Window length")
    parser.add_argument("--input_dim", type=int, default=2, choices=[1, 2], help="Number of input channels (1=level only, 2=level+roc)")
    parser.add_argument("--latent_dim", type=int, default=32, choices=[16, 32, 64], help="Latent bottleneck dimension")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="Minimum learning rate for cosine decay")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--no_early_stopping", action="store_true", help="Disable early stopping (train for all epochs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--station", type=int, default=10002, help="Training station ID")
    parser.add_argument("--checkpoint_dir", type=str, default=r"F:\MINOR PROJECT\halo\checkpoints\W48")
    parser.add_argument("--log_file", type=str, default=r"F:\MINOR PROJECT\halo\reports\train_W48.log")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_latest.pt")
    args = parser.parse_args()

    if args.no_early_stopping:
        args.patience = 999999

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)

    def log(msg):
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
        full_msg = f"{timestamp} {msg}"
        print(full_msg, flush=True)
        with open(args.log_file, "a", encoding="utf-8") as f:
            f.write(full_msg + "\n")

    log("=" * 70)
    log(f"Starting HALO LSTM Autoencoder Training (W={args.W}, input_dim={args.input_dim}, latent_dim={args.latent_dim}, Station={args.station}, seed={args.seed}, no_early_stopping={args.no_early_stopping})")
    log("=" * 70)

    set_seed(args.seed)

    # 1. Load Data
    data_dir = r"F:\MINOR PROJECT\halo\data\windows"
    train_file = os.path.join(data_dir, f"station_{args.station}_train_normal_W{args.W}.npz")
    val_file = os.path.join(data_dir, f"station_{args.station}_val_W{args.W}.npz")

    log(f"Loading training data from {train_file}...")
    d_train = np.load(train_file)
    X_train_raw = d_train["X"]  # float32 (N, W, 2)
    if args.input_dim == 1:
        X_train_raw = X_train_raw[:, :, :1]
    log(f"Training windows: {X_train_raw.shape}")

    log(f"Loading validation data from {val_file}...")
    d_val = np.load(val_file)
    X_val_all = d_val["X"]
    is_normal_val = d_val["is_normal_window"]
    val_normal_mask = (is_normal_val == 1)
    X_val_normal = X_val_all[val_normal_mask]
    if args.input_dim == 1:
        X_val_normal = X_val_normal[:, :, :1]
    log(f"Validation normal windows: {X_val_normal.shape} (filtered from {X_val_all.shape[0]} total)")

    train_tensor = torch.from_numpy(X_train_raw)
    val_tensor = torch.from_numpy(X_val_normal)

    train_dataset = TensorDataset(train_tensor)
    val_dataset = TensorDataset(val_tensor)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # 2. Build Model
    model = HALOLSTMAutoencoder(input_dim=args.input_dim, latent_dim=args.latent_dim, W=args.W, dropout_rate=0.1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "lr": [], "epoch_time": []}

    latest_ckpt_path = os.path.join(args.checkpoint_dir, "checkpoint_latest.pt")
    best_ckpt_path = os.path.join(args.checkpoint_dir, "checkpoint_best.pt")

    if args.resume and os.path.exists(latest_ckpt_path):
        log(f"Resuming from {latest_ckpt_path}...")
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_epoch = ckpt["best_epoch"]
        patience_counter = ckpt["patience_counter"]
        history = ckpt["history"]
        torch.set_rng_state(ckpt["torch_rng_state"])
        np.random.set_state(ckpt["np_rng_state"])
        log(f"Resumed at epoch {start_epoch}, previous best val_loss: {best_val_loss:.6f} (epoch {best_epoch})")

    # Save training config
    config_path = os.path.join(args.checkpoint_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    total_start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        running_train_loss = 0.0
        n_train_batches = 0

        for (batch_x,) in train_loader:
            optimizer.zero_grad()
            rec = model(batch_x)
            loss = criterion(rec, batch_x)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            n_train_batches += 1

        epoch_train_loss = running_train_loss / n_train_batches

        # Validation
        model.eval()
        running_val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                rec = model(batch_x)
                loss = criterion(rec, batch_x)
                running_val_loss += loss.item()
                n_val_batches += 1

        epoch_val_loss = running_val_loss / n_val_batches
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        epoch_duration = time.time() - epoch_start

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["lr"].append(current_lr)
        history["epoch_time"].append(epoch_duration)

        improved = epoch_val_loss < best_val_loss
        if improved:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        marker = "(*BEST*)" if improved else f"(patience {patience_counter}/{args.patience})"
        log(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f} | LR: {current_lr:.6f} | Time: {epoch_duration:.1f}s {marker}")

        # Checkpoint state
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "np_rng_state": np.random.get_state(),
            "config": vars(args)
        }
        torch.save(state, latest_ckpt_path)

        if improved:
            torch.save(state, best_ckpt_path)

        # Early stopping check
        if patience_counter >= args.patience:
            log(f"Early stopping triggered after {epoch} epochs. No improvement for {args.patience} epochs.")
            break

    total_duration = time.time() - total_start_time
    log("=" * 70)
    log(f"Training Complete! Total Time: {total_duration/60:.2f} min")
    log(f"Best Validation Loss: {best_val_loss:.6f} at Epoch {best_epoch}")
    log(f"Best model saved to: {best_ckpt_path}")
    log("=" * 70)


if __name__ == "__main__":
    train()
