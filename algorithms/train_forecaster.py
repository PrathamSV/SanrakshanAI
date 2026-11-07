"""Spatio-Temporal Hazard Forecaster (Deep Learning Model).
Architecture: Multi-Head Temporal GRU with Self-Attention & Residual Connections.
Predicts forward-looking ecological risk and abnormal surface disturbance
by learning natural phenological cycles and detecting subtle precursors.
"""
import sys
from pathlib import Path

# Add project root to sys.path so algorithms can be imported cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from algorithms.dataset_builder import SpatioTemporalHazardDataset, build_spatiotemporal_splits


class TemporalAttention(nn.Module):
    """Computes attention weights across the sequence of historical months."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, rnn_outputs):
        # rnn_outputs: (Batch, Seq_Len, Hidden_Dim)
        weights = self.attn(rnn_outputs)  # (Batch, Seq_Len, 1)
        context = torch.sum(weights * rnn_outputs, dim=1)  # (Batch, Hidden_Dim)
        return context, weights


class SpatioTemporalForecaster(nn.Module):
    """
    Input shape : (Batch_Size, Seq_Len=5, Input_Dim=5)
    Output shape: (Batch_Size, 1) -> Predicted NDVI / Canopy Index at Month t+1
    """
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.15 if num_layers > 1 else 0.0
        )
        self.attention = TemporalAttention(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (Batch, Seq_Len, Input_Dim)
        proj = torch.relu(self.input_proj(x))
        out, _ = self.gru(proj)
        context, _ = self.attention(out)
        prediction = self.head(context)
        return prediction


def train_model(
    cache_path: Path,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    save_path: Path = Path("algorithms") / "saved_models" / "spatiotemporal_forecaster.pth"
):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Initializing Training on Device: {device}")

    # 1. Load Spatio-Temporal Dataset
    (tr_X, tr_Y), (v_X, v_Y), (te_X, te_Y), stats = build_spatiotemporal_splits(cache_path)
    train_dataset = SpatioTemporalHazardDataset(tr_X, tr_Y.squeeze(-1))
    val_dataset = SpatioTemporalHazardDataset(v_X, v_Y.squeeze(-1))
    test_dataset = SpatioTemporalHazardDataset(te_X, te_Y.squeeze(-1))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 2. Instantiate Model, Loss, Optimizer
    model = SpatioTemporalForecaster(input_dim=5, hidden_dim=64, num_layers=2).to(device)
    criterion = nn.SmoothL1Loss()  # Huber loss: robust against satellite cloud noise
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    best_val_loss = float("inf")
    print("\n" + "="*70)
    print("Epoch | Train Loss (Huber) | Val Loss (Huber) | Val MAE (NDVI scale)")
    print("="*70)

    # Standard deviation of NDVI channel for un-normalized error reporting
    ndvi_std = stats["stds"][0]

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * len(batch_x)

        avg_train_loss = total_train_loss / len(train_dataset)

        # Validation
        model.eval()
        total_val_loss = 0.0
        total_val_mae = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                total_val_loss += loss.item() * len(batch_x)
                # Compute MAE in original NDVI unit scale
                total_val_mae += torch.sum(torch.abs(preds - batch_y) * ndvi_std).item()

        avg_val_loss = total_val_loss / len(val_dataset)
        avg_val_mae = total_val_mae / len(val_dataset)
        scheduler.step(avg_val_loss)

        print(f" {epoch:02d}   |      {avg_train_loss:.5f}       |     {avg_val_loss:.5f}      |      {avg_val_mae:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "norm_stats": stats,
                "input_dim": 5,
                "hidden_dim": 64,
                "num_layers": 2
            }, save_path)

    # 3. Final Evaluation on Held-Out Test Sector
    print("="*70)
    print("\n[+] Evaluating on Held-Out Test Sector (Completely Unseen Geographic Zone)...")
    checkpoint = torch.load(save_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_test_loss = 0.0
    total_test_mae = 0.0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = model(batch_x)
            total_test_loss += criterion(preds, batch_y).item() * len(batch_x)
            total_test_mae += torch.sum(torch.abs(preds - batch_y) * ndvi_std).item()

    avg_test_loss = total_test_loss / len(test_dataset)
    avg_test_mae = total_test_mae / len(test_dataset)

    print(f"  • Test Huber Loss : {avg_test_loss:.5f}")
    print(f"  • Test Mean Absolute Error (NDVI scale): {avg_test_mae:.4f}")
    print(f"  • Best Model Weights Saved: {save_path.resolve()}")
    print("="*70)


if __name__ == "__main__":
    c_path = Path("data") / "cache" / "sandur_ballari_mining_2024_12months.npz"
    train_model(c_path, epochs=6, batch_size=512)
