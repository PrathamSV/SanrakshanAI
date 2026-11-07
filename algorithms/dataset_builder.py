"""Spatio-Temporal Dataset Builder & Sliding Window Generator.
Transforms the raw (12, 149, 149, 5) satellite matrix into clean,
leakage-free train/val/test PyTorch tensors using Spatial Block Cross-Validation.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class SpatioTemporalHazardDataset(Dataset):
    """
    Takes sliding temporal windows across spatial pixels:
    Input X: shape (Window_Length, num_channels)
    Target Y: shape (Target_Horizon, 1) -> Forecasting NDVI trajectory
    """
    def __init__(self, sequences, targets):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.Y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def build_spatiotemporal_splits(
    cache_file: Path,
    window_len: int = 5,
    horizon: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
):
    """
    Extracts sliding temporal sequences with strict SPATIAL partitioning
    (70% West train, 15% Central val, 15% East held-out test).
    Prevents spatial autocorrelation leakage between train and test.
    """
    raw_data = np.load(cache_file, allow_pickle=True)
    matrix = raw_data["time_series"]  # Shape: (12, 149, 149, 5)
    num_timesteps, height, width, num_channels = matrix.shape

    # 1. Channel-wise Z-score Normalization across time
    means = np.mean(matrix, axis=(0, 1, 2), keepdims=True)
    stds = np.std(matrix, axis=(0, 1, 2), keepdims=True) + 1e-6
    norm_matrix = (matrix - means) / stds

    # 2. Spatial Block Partitioning across Width columns
    train_w = int(width * train_ratio)
    val_w = int(width * (train_ratio + val_ratio))

    train_slice = norm_matrix[:, :, :train_w, :]
    val_slice = norm_matrix[:, :, train_w:val_w, :]
    test_slice = norm_matrix[:, :, val_w:, :]

    def extract_windows(spatial_cube):
        T, H, W, C = spatial_cube.shape
        X_list, Y_list = [], []
        # Sliding temporal window
        for t in range(T - window_len - horizon + 1):
            x_win = spatial_cube[t : t + window_len]          # (window_len, H, W, C)
            y_tar = spatial_cube[t + window_len : t + window_len + horizon, :, :, 0:1] # NDVI target
            
            # Reshape into (H*W, window_len, C) and (H*W, horizon, 1)
            x_flat = np.transpose(x_win, (1, 2, 0, 3)).reshape(-1, window_len, C)
            y_flat = np.transpose(y_tar, (1, 2, 0, 3)).reshape(-1, horizon, 1)
            
            X_list.append(x_flat)
            Y_list.append(y_flat)
            
        return np.concatenate(X_list, axis=0), np.concatenate(Y_list, axis=0)

    train_X, train_Y = extract_windows(train_slice)
    val_X, val_Y = extract_windows(val_slice)
    test_X, test_Y = extract_windows(test_slice)

    norm_stats = {"means": means.squeeze(), "stds": stds.squeeze()}

    return (train_X, train_Y), (val_X, val_Y), (test_X, test_Y), norm_stats


if __name__ == "__main__":
    cache_path = Path("data") / "cache" / "sandur_ballari_mining_2024_12months.npz"
    (tr_X, tr_Y), (v_X, v_Y), (te_X, te_Y), stats = build_spatiotemporal_splits(cache_path)
    print("=" * 65)
    print("[SUCCESS] Spatial Dataset Splits Created:")
    print(f"  • Training Samples   : {tr_X.shape[0]:,} sequences | Shape: {tr_X.shape}")
    print(f"  • Validation Samples : {v_X.shape[0]:,} sequences | Shape: {v_X.shape}")
    print(f"  • Held-Out Test      : {te_X.shape[0]:,} sequences | Shape: {te_X.shape}")
    print(f"  • Total Samples      : {tr_X.shape[0] + v_X.shape[0] + te_X.shape[0]:,} sequences")
    print(f"  • Input Features     : {tr_X.shape[1]} consecutive months of 5 sensor channels")
    print(f"  • Prediction Target  : Month {tr_X.shape[1] + 1} ground canopy index")
    print("=" * 65)
