"""Train a behavior-cloning MLP on ml/dataset.npz using PyTorch.

Architecture:
  Linear(444, 512) -> ReLU -> Dropout(0.2)
  -> Linear(512, 256) -> ReLU -> Dropout(0.2)
  -> Linear(256, C)

where C is the number of unique teacher guess classes appearing in y_train.

Outputs:
  - ml/mlp_best.pt         best checkpoint (lowest val_loss) incl. class_to_guess_idx
  - ml/training_curves.png loss and accuracy curves across epochs
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ML_DIR = Path(__file__).resolve().parent
DATASET_PATH = ML_DIR / "dataset.npz"
CHECKPOINT_PATH = ML_DIR / "mlp_best.pt"
PLOT_PATH = ML_DIR / "training_curves.png"

BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_1 = 512
HIDDEN_2 = 256
SEED = 42


class WordleMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_1: int = HIDDEN_1,
        hidden_2: int = HIDDEN_2,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Return (avg_loss, overall_acc, turn2plus_acc)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_correct = 0
    t2_samples = 0
    t2_correct = 0

    for x_batch, y_batch, turn_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        turn_batch = turn_batch.to(device, non_blocking=True)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        batch_n = y_batch.size(0)
        total_loss += loss.item() * batch_n
        total_samples += batch_n

        preds = logits.argmax(dim=1)
        correct = preds == y_batch
        total_correct += int(correct.sum().item())

        t2_mask = turn_batch >= 2
        if t2_mask.any():
            t2_samples += int(t2_mask.sum().item())
            t2_correct += int(correct[t2_mask].sum().item())

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    t2_acc = (t2_correct / t2_samples) if t2_samples > 0 else 0.0
    return avg_loss, acc, t2_acc


def save_plot(history: dict[str, list[float]], best_epoch: int, out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax_loss.plot(epochs, history["train_loss"], label="train_loss", linewidth=2)
    ax_loss.plot(epochs, history["val_loss"], label="val_loss", linewidth=2)
    ax_loss.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"best (ep {best_epoch})")
    ax_loss.set_title("Cross-Entropy Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="train_acc", linewidth=2)
    ax_acc.plot(epochs, history["val_acc"], label="val_acc", linewidth=2)
    ax_acc.plot(epochs, history["val_acc_t2"], label="val_acc_turn2+", linewidth=2)
    ax_acc.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"best (ep {best_epoch})")
    ax_acc.set_title("Classification Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data = np.load(DATASET_PATH)
    X_train = data["X_train"].astype(np.float32)
    y_train_raw = data["y_train"].astype(np.int64)
    turn_train = data["turn_train"].astype(np.int64)

    X_val_all = data["X_val"].astype(np.float32)
    y_val_raw = data["y_val"].astype(np.int64)
    turn_val_all = data["turn_val"].astype(np.int64)

    # Map unique teacher guess IDs in y_train to compact class indices 0..C-1.
    class_to_guess_idx = np.unique(y_train_raw).astype(np.int64)
    num_classes = int(class_to_guess_idx.shape[0])
    guess_to_class = {int(g): c for c, g in enumerate(class_to_guess_idx.tolist())}

    y_train = np.array([guess_to_class[int(g)] for g in y_train_raw], dtype=np.int64)

    # Track and drop validation rows whose teacher guess never appeared in y_train.
    in_train_mask = np.array([int(g) in guess_to_class for g in y_val_raw], dtype=bool)
    n_val_total = int(y_val_raw.shape[0])
    n_val_dropped = int((~in_train_mask).sum())
    n_val_kept = int(in_train_mask.sum())
    n_val_t2_dropped = int((~in_train_mask & (turn_val_all >= 2)).sum())
    n_val_t2_total = int((turn_val_all >= 2).sum())

    X_val = X_val_all[in_train_mask]
    y_val = np.array([guess_to_class[int(g)] for g in y_val_raw[in_train_mask]], dtype=np.int64)
    turn_val = turn_val_all[in_train_mask]

    print(
        f"Compact classes C = {num_classes} | "
        f"Train samples: {len(y_train)} | "
        f"Val samples kept: {n_val_kept}/{n_val_total} "
        f"(dropped {n_val_dropped} unseen-class rows; "
        f"{n_val_t2_dropped}/{n_val_t2_total} on turn 2+)"
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.from_numpy(turn_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val),
        torch.from_numpy(turn_val),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    input_dim = int(X_train.shape[1])
    model = WordleMLP(input_dim=input_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_acc_t2": [],
    }

    best_val_loss = float("inf")
    best_epoch = -1

    print(
        f"\n{'Ep':>3} | {'train_loss':>10} | {'val_loss':>10} | "
        f"{'train_acc':>9} | {'val_acc':>9} | {'val_acc_t2+':>11}"
    )
    print("-" * 68)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for x_batch, y_batch, _turn_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            # 1. Clear gradients from the previous batch.
            optimizer.zero_grad()

            # 2. Forward pass: compute unnormalized class logits.
            logits = model(x_batch)

            # 3. Compute cross-entropy loss against teacher class indices.
            loss = criterion(logits, y_batch)

            # 4. Backward pass: compute gradients via backpropagation.
            loss.backward()

            # 5. Optimizer step: update model weights.
            optimizer.step()

            batch_n = y_batch.size(0)
            running_loss += loss.item() * batch_n
            running_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
            running_samples += batch_n

        train_loss = running_loss / running_samples
        train_acc = running_correct / running_samples
        val_loss, val_acc, val_acc_t2 = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_acc_t2"].append(val_acc_t2)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_guess_idx": torch.from_numpy(class_to_guess_idx),
                    "input_dim": input_dim,
                    "hidden_1": HIDDEN_1,
                    "hidden_2": HIDDEN_2,
                    "dropout": DROPOUT,
                    "num_classes": num_classes,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": val_acc,
                    "best_val_acc_turn2plus": val_acc_t2,
                    "val_dropped_unseen": n_val_dropped,
                    "val_total_raw": n_val_total,
                },
                CHECKPOINT_PATH,
            )
            marker = "  *"

        print(
            f"{epoch:3d} | {train_loss:10.4f} | {val_loss:10.4f} | "
            f"{train_acc:9.4f} | {val_acc:9.4f} | {val_acc_t2:11.4f}{marker}"
        )

    save_plot(history, best_epoch, PLOT_PATH)

    print(
        f"\nBest checkpoint saved to {CHECKPOINT_PATH} "
        f"(epoch {best_epoch}, val_loss={best_val_loss:.4f}, "
        f"val_acc={history['val_acc'][best_epoch - 1]:.4f}, "
        f"val_acc_turn2+={history['val_acc_t2'][best_epoch - 1]:.4f})"
    )
    print(f"Training curves saved to {PLOT_PATH}")
    print(
        f"(Note: on all {n_val_total} raw val rows incl. {n_val_dropped} unseen classes, "
        f"turn2+ seen-class upper bound = {(n_val_t2_total - n_val_t2_dropped) / n_val_t2_total:.4f})"
    )


if __name__ == "__main__":
    main()
