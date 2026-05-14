#!/usr/bin/env python3
"""Offline training script for the TCN drowsiness prediction model.

Loads collected .npz training data, trains a Temporal Convolutional Network,
and exports the trained model to ONNX format for real-time inference.

Usage:
    python scripts/train_tcn.py --data-dir data/training --output models/drowsiness_tcn.onnx --epochs 50

The training data is expected as .npz files (produced by TrainingDataCollector)
containing:
    - features: (N, 28) or (N, seq_len, 28) float32
    - labels: (N, 3) float32 — [p_drowsy_15s, p_drowsy_60s, severity_score]
    - timestamps: (N,) float64
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.error("PyTorch is required for training. Install with: pip install torch")

SEQUENCE_LENGTH = 90
NUM_FEATURES = 28
NUM_OUTPUTS = 3  # p_drowsy_15s, p_drowsy_60s, severity_score


class TCNBlock(nn.Module):
    """Single TCN block: causal dilated Conv1d + residual + BatchNorm + Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation  # causal padding

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

        # Residual connection (1x1 conv if channel dimensions differ)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.relu = nn.ReLU()
        self._causal_trim = padding  # trim right side for causal convolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, channels, seq_len)

        Returns:
            (batch, out_channels, seq_len)
        """
        residual = self.residual(x)

        out = self.conv1(x)
        if self._causal_trim > 0:
            out = out[:, :, : -self._causal_trim]  # causal: trim future
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        if self._causal_trim > 0:
            out = out[:, :, : -self._causal_trim]
        out = self.bn2(out)

        out = self.relu(out + residual)
        return out


class DrowsinessTCN(nn.Module):
    """Temporal Convolutional Network for drowsiness prediction.

    Architecture:
        Input projection: 28 -> 64 channels
        4 TCN blocks with dilations [1, 2, 4, 8]
        Global Average Pooling
        FC: 64 -> 32 -> 16 -> 3

    Total parameters: ~62K
    """

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_outputs: int = NUM_OUTPUTS,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Input projection
        self.input_proj = nn.Conv1d(num_features, hidden_channels, 1)
        self.input_bn = nn.BatchNorm1d(hidden_channels)

        # TCN blocks with exponentially increasing dilation
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            dilation = 2**i  # 1, 2, 4, 8
            self.blocks.append(
                TCNBlock(
                    hidden_channels,
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )

        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(16, num_outputs),
            nn.Sigmoid(),  # outputs are probabilities / scores in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, num_features, seq_len) float tensor

        Returns:
            (batch, num_outputs) predictions
        """
        # Input projection
        out = self.input_proj(x)
        out = self.input_bn(out)
        out = F.relu(out)

        # TCN blocks
        for block in self.blocks:
            out = block(out)

        # Global Average Pooling over time dimension
        out = out.mean(dim=2)  # (batch, hidden_channels)

        # FC head
        out = self.fc(out)
        return out


# ---------------------------------------------------------------------------
# Data loading and augmentation
# ---------------------------------------------------------------------------


def load_training_data(
    data_dir: str, seq_len: int = SEQUENCE_LENGTH
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and assemble training data from .npz files.

    Handles both raw snapshots (N, 28) and pre-assembled sequences (N, seq_len, 28).

    Args:
        data_dir: Directory containing .npz training files.
        seq_len: Sequence length for the model.

    Returns:
        features: (N, seq_len, 28) float32
        labels: (N, 3) float32
    """
    data_path = Path(data_dir)
    npz_files = sorted(data_path.glob("*.npz"))

    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    all_features = []
    all_labels = []

    for f in npz_files:
        data = np.load(str(f))
        features = data["features"]
        labels = data["labels"]

        if features.ndim == 3 and features.shape[1] == seq_len:
            # Already sequenced: (N, seq_len, 28)
            all_features.append(features)
            all_labels.append(labels)
        elif features.ndim == 2 and features.shape[1] == NUM_FEATURES:
            # Raw snapshots: (N, 28) — assemble sliding windows
            seqs, seq_labels = _assemble_sequences(features, labels, seq_len)
            if seqs is not None:
                all_features.append(seqs)
                all_labels.append(seq_labels)
        else:
            logger.warning("Skipping %s — unexpected shape %s", f.name, features.shape)

    if not all_features:
        raise ValueError(
            f"No valid training data assembled from {len(npz_files)} files in {data_dir}"
        )

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)
    logger.info("Loaded %d sequences from %d files", len(X), len(npz_files))
    return X, y


def _assemble_sequences(
    features: np.ndarray, labels: np.ndarray, seq_len: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Create sliding window sequences from raw snapshot data.

    Args:
        features: (N, 28) raw features
        labels: (N, 3) labels
        seq_len: window size

    Returns:
        sequences: (M, seq_len, 28) or None
        seq_labels: (M, 3) or None — label of the last element in each window
    """
    n = len(features)
    if n < seq_len:
        return None, None

    sequences = []
    seq_labels = []
    for i in range(n - seq_len + 1):
        sequences.append(features[i : i + seq_len])
        seq_labels.append(labels[i + seq_len - 1])  # label at end of window

    return np.array(sequences, dtype=np.float32), np.array(
        seq_labels, dtype=np.float32
    )


class AugmentedDataset(Dataset):
    """Dataset with online data augmentation for training."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        augment: bool = True,
        jitter_sigma: float = 0.01,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        channel_dropout_prob: float = 0.1,
    ):
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).float()
        self.augment = augment
        self.jitter_sigma = jitter_sigma
        self.scale_range = scale_range
        self.channel_dropout_prob = channel_dropout_prob

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx].clone()  # (seq_len, 28)
        y = self.labels[idx]

        if self.augment and self.training_mode:
            x = self._apply_augmentation(x)

        # Transpose to (28, seq_len) for Conv1d
        x = x.T
        return x, y

    @property
    def training_mode(self) -> bool:
        return self.augment

    def _apply_augmentation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations to a single sequence."""
        # Jittering: add small Gaussian noise
        if self.jitter_sigma > 0:
            noise = torch.randn_like(x) * self.jitter_sigma
            x = x + noise

        # Scaling: multiply by random factor
        if self.scale_range != (1.0, 1.0):
            scale = (
                torch.rand(1).item() * (self.scale_range[1] - self.scale_range[0])
                + self.scale_range[0]
            )
            x = x * scale

        # Channel dropout: zero out random feature channels
        if self.channel_dropout_prob > 0:
            mask = torch.rand(x.shape[1]) > self.channel_dropout_prob
            x = x * mask.unsqueeze(0)

        return x


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    data_dir: str,
    output_path: str,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    val_split: float = 0.2,
    device_str: str = "auto",
) -> None:
    """Train the TCN model and export to ONNX.

    Args:
        data_dir: Directory with .npz training files.
        output_path: Path for the output ONNX model.
        epochs: Maximum training epochs.
        batch_size: Training batch size.
        lr: Learning rate.
        weight_decay: AdamW weight decay.
        patience: Early stopping patience (epochs without improvement).
        val_split: Fraction of data for validation.
        device_str: "auto", "cpu", "cuda", or "mps".
    """
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Cannot train.")
        sys.exit(1)

    # Device selection
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    logger.info("Training on device: %s", device)

    # Load data
    X, y = load_training_data(data_dir)
    logger.info("Dataset: %d samples, features shape %s, labels shape %s", len(X), X.shape, y.shape)

    # Print label distribution
    pos_15s = np.mean(y[:, 0] > 0.5) * 100
    pos_60s = np.mean(y[:, 1] > 0.5) * 100
    logger.info("Label distribution: %.1f%% positive (15s), %.1f%% positive (60s)", pos_15s, pos_60s)

    # Train/val split
    n = len(X)
    indices = np.random.permutation(n)
    val_size = max(1, int(n * val_split))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    logger.info("Train: %d samples, Val: %d samples", len(X_train), len(X_val))

    # Compute normalization stats from training data
    # Flatten sequences to (N*seq_len, 28) for per-feature stats
    flat_train = X_train.reshape(-1, NUM_FEATURES)
    means = flat_train.mean(axis=0).astype(np.float32)
    stds = flat_train.std(axis=0).astype(np.float32)
    stds[stds < 1e-8] = 1.0  # avoid division by zero

    # Normalize
    X_train = (X_train - means) / stds
    X_val = (X_val - means) / stds

    # Datasets
    train_dataset = AugmentedDataset(X_train, y_train, augment=True)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    # Model
    model = DrowsinessTCN().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %d (~%.1fK)", param_count, param_count / 1000)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Loss weights
    bce = nn.BCELoss()
    mse = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(x_batch)

            # Loss: BCE for p_drowsy_15s + 0.5*BCE for p_drowsy_60s + 0.3*MSE for severity
            loss_15s = bce(pred[:, 0], y_batch[:, 0])
            loss_60s = bce(pred[:, 1], y_batch[:, 1])
            loss_sev = mse(pred[:, 2], y_batch[:, 2])
            loss = loss_15s + 0.5 * loss_60s + 0.3 * loss_sev

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        scheduler.step()
        train_loss = train_loss_sum / max(train_batches, 1)

        # --- Validation ---
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                pred = model(x_batch)

                loss_15s = bce(pred[:, 0], y_batch[:, 0])
                loss_60s = bce(pred[:, 1], y_batch[:, 1])
                loss_sev = mse(pred[:, 2], y_batch[:, 2])
                loss = loss_15s + 0.5 * loss_60s + 0.3 * loss_sev

                val_loss_sum += loss.item()
                val_batches += 1
                all_preds.append(pred.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())

        val_loss = val_loss_sum / max(val_batches, 1)

        logger.info(
            "Epoch %d/%d — train_loss=%.4f, val_loss=%.4f, lr=%.6f",
            epoch,
            epochs,
            train_loss,
            val_loss,
            optimizer.param_groups[0]["lr"],
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            logger.info("  -> New best val_loss=%.4f", val_loss)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch, patience)
                break

    # --- Evaluation on best model ---
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device)
            pred = model(x_batch)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y_batch.numpy())

    if all_preds:
        preds_arr = np.concatenate(all_preds, axis=0)
        targets_arr = np.concatenate(all_targets, axis=0)
        _print_metrics(preds_arr, targets_arr)

    # --- Export to ONNX ---
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    model = model.cpu()
    dummy_input = torch.randn(1, NUM_FEATURES, SEQUENCE_LENGTH)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_file),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    logger.info("ONNX model exported to %s", output_file)

    # Save normalization stats
    stats_path = str(output_file).replace(".onnx", "_stats.npz")
    np.savez(stats_path, means=means, stds=stds)
    logger.info("Normalization stats saved to %s", stats_path)

    # Verify ONNX model
    _verify_onnx(str(output_file), dummy_input.numpy())

    logger.info("Training complete. Best val_loss=%.4f", best_val_loss)


def _print_metrics(preds: np.ndarray, targets: np.ndarray) -> None:
    """Print AUC-ROC, precision, recall, F1 for each output."""
    try:
        from sklearn.metrics import (
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError:
        logger.warning("scikit-learn not installed — skipping detailed metrics")
        return

    output_names = ["p_drowsy_15s", "p_drowsy_60s", "severity_score"]

    print("\n" + "=" * 60)
    print("EVALUATION METRICS (Validation Set)")
    print("=" * 60)

    for i, name in enumerate(output_names):
        y_true = targets[:, i]
        y_pred = preds[:, i]

        if i < 2:
            # Binary classification metrics
            y_binary = (y_true > 0.5).astype(int)
            y_pred_binary = (y_pred > 0.5).astype(int)

            try:
                auc = roc_auc_score(y_binary, y_pred)
            except ValueError:
                auc = float("nan")

            precision = precision_score(y_binary, y_pred_binary, zero_division=0)
            recall = recall_score(y_binary, y_pred_binary, zero_division=0)
            f1 = f1_score(y_binary, y_pred_binary, zero_division=0)

            print(f"\n{name}:")
            print(f"  AUC-ROC:   {auc:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1:        {f1:.4f}")
        else:
            # Regression metric for severity
            mse_val = float(np.mean((y_true - y_pred) ** 2))
            mae_val = float(np.mean(np.abs(y_true - y_pred)))
            print(f"\n{name}:")
            print(f"  MSE: {mse_val:.4f}")
            print(f"  MAE: {mae_val:.4f}")

    print("=" * 60 + "\n")


def _verify_onnx(onnx_path: str, dummy_input: np.ndarray) -> None:
    """Verify the exported ONNX model produces valid output."""
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: dummy_input})

        pred = output[0][0]
        assert len(pred) == NUM_OUTPUTS, f"Expected {NUM_OUTPUTS} outputs, got {len(pred)}"
        assert all(
            0.0 <= p <= 1.0 for p in pred
        ), f"Output values out of [0,1] range: {pred}"

        logger.info(
            "ONNX verification passed — sample output: [%.4f, %.4f, %.4f]",
            pred[0],
            pred[1],
            pred[2],
        )
    except ImportError:
        logger.warning("onnxruntime not installed — skipping ONNX verification")
    except Exception as exc:
        logger.warning("ONNX verification failed: %s", exc)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train TCN drowsiness prediction model"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/training",
        help="Directory containing .npz training data files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/drowsiness_tcn.onnx",
        help="Output path for the ONNX model",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Maximum training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Training batch size"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="AdamW weight decay"
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Early stopping patience"
    )
    parser.add_argument(
        "--val-split", type=float, default=0.2, help="Validation split fraction"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Training device",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    train(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        val_split=args.val_split,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
