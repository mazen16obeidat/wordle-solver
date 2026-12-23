"""Train a listwise candidate-scoring MLP: (state, candidate) -> scalar score.

For each game step in ml/dataset.npz:
  - Reconstructs the exact hard-mode valid remaining answer pool using
    ml/patterns.npy and the game's prior (guess, feedback) sequence.
  - Keeps samples where the teacher guess is in answers.txt (mapped to its
    column 0..2314 as the positive) and >= 2 valid remaining answers exist.
    Samples where the teacher guess is not in answers.txt (e.g. turn 1 `tarse`)
    or only 1 candidate remains are skipped and counted explicitly.

Feature vector (float32, length 602):
  [0:444]    state vector from ml/dataset.npz
  [444:574]  candidate letter one-hot per position (5 x 26 = 130)
  [574:600]  candidate unique letter presence (26, 0/1)
  [600]      candidate num_unique_letters / 5.0 (1)
  [601]      sum(state[418:444] over candidate's unique letters) / 5.0 (1)

Architecture:
  Linear(602, 256) -> ReLU -> Dropout(0.15)
  -> Linear(256, 128) -> ReLU -> Dropout(0.15)
  -> Linear(128, 1)

Training:
  Listwise Cross-Entropy over positive + up to 63 random valid negatives
  (all valid remaining answers if <= 64). Validation scores ALL valid
  remaining answers so val_loss and val_acc are exact.
  Adam(lr=1e-3, weight_decay=1e-4), 15 epochs, 64 samples per optimizer step.

Outputs:
  - ml/scorer_best.pt
  - ml/scorer_curves.png
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ML_DIR = Path(__file__).resolve().parent
DATASET_PATH = ML_DIR / "dataset.npz"
PATTERNS_PATH = ML_DIR / "patterns.npy"
ANSWER_INDICES_PATH = ML_DIR / "answer_indices.npy"
ANSWERS_PATH = ML_DIR / "answers.txt"
CHECKPOINT_PATH = ML_DIR / "scorer_best.pt"
PLOT_PATH = ML_DIR / "scorer_curves.png"

STATE_DIM = 444
STATIC_CAND_DIM = 5 * 26 + 26 + 1  # 157
DYNAMIC_CAND_DIM = 1
INPUT_DIM = STATE_DIM + STATIC_CAND_DIM + DYNAMIC_CAND_DIM  # 602
assert INPUT_DIM == 602

HIDDEN_1 = 256
HIDDEN_2 = 128
DROPOUT = 0.15
MAX_TRAIN_CANDS = 64  # 1 positive + up to 63 negatives
BATCH_SAMPLES = 64
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


@dataclass
class Sample:
    state: np.ndarray       # (444,) float32
    pos_col: int            # answer column index in 0..2314
    valid_cols: np.ndarray  # (K,) int32, all valid remaining answer cols (K >= 2)
    neg_cols: np.ndarray    # (K-1,) int32, valid_cols excluding pos_col
    turn: int               # 1..6


class CandidateScorerMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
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
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_static_candidate_features(answers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (static_feats (A, 157) float32, unique_presence (A, 26) float32)."""
    n_a = len(answers)
    arr = np.frombuffer("".join(answers).encode("ascii"), dtype=np.uint8).reshape(n_a, 5) - ord("a")

    pos_onehot = np.zeros((n_a, 5, 26), dtype=np.float32)
    rows = np.arange(n_a)[:, None]
    pos_idx = np.arange(5)[None, :]
    pos_onehot[rows, pos_idx, arr] = 1.0

    unique_pres = np.zeros((n_a, 26), dtype=np.float32)
    unique_pres[rows, arr] = 1.0
    num_unique = (unique_pres.sum(axis=1, keepdims=True) / 5.0).astype(np.float32)

    static_feats = np.concatenate(
        [pos_onehot.reshape(n_a, 130), unique_pres, num_unique],
        axis=1,
    ).astype(np.float32)
    assert static_feats.shape == (n_a, STATIC_CAND_DIM)
    return static_feats, unique_pres


def reconstruct_samples(
    split_name: str,
    X: np.ndarray,
    y: np.ndarray,
    turns: np.ndarray,
    ans_cols: np.ndarray,
    patterns: np.ndarray,
    guess_to_ans_col: dict[int, int],
) -> tuple[list[Sample], dict[str, int]]:
    """Reconstruct exact hard-mode valid remaining answer pools per game turn."""
    n_answers = patterns.shape[1]
    all_cols = np.arange(n_answers, dtype=np.int32)

    # Group row indices by answer_col so we replay each game in turn order.
    by_ans: dict[int, list[int]] = defaultdict(list)
    for row_i, ac in enumerate(ans_cols.tolist()):
        by_ans[ac].append(row_i)

    samples: list[Sample] = []
    skipped_single_cand = 0
    skipped_non_answer_teacher = 0
    skipped_by_turn_non_ans: dict[int, int] = defaultdict(int)
    total_rows = len(y)

    for ac, row_indices in by_ans.items():
        row_indices.sort(key=lambda r: int(turns[r]))
        valid_cols = all_cols

        for expected_turn, r in enumerate(row_indices, start=1):
            t = int(turns[r])
            assert t == expected_turn, f"{split_name} ans={ac}: expected turn {expected_turn}, got {t}"
            g_idx = int(y[r])
            pat = int(patterns[g_idx, ac])

            pos_col = guess_to_ans_col.get(g_idx)
            if valid_cols.shape[0] <= 1:
                skipped_single_cand += 1
            elif pos_col is None:
                skipped_non_answer_teacher += 1
                skipped_by_turn_non_ans[t] += 1
            else:
                neg_cols = valid_cols[valid_cols != pos_col]
                assert neg_cols.shape[0] == valid_cols.shape[0] - 1, (
                    f"{split_name} ans={ac} turn={t}: teacher guess col={pos_col} not in valid pool!"
                )
                samples.append(
                    Sample(
                        state=X[r].astype(np.float32),
                        pos_col=pos_col,
                        valid_cols=valid_cols.copy(),
                        neg_cols=neg_cols.copy(),
                        turn=t,
                    )
                )

            # Advance hard-mode candidate pool using exact patterns.npy lookup.
            valid_cols = valid_cols[patterns[g_idx, valid_cols] == pat]

    stats = {
        "total": total_rows,
        "kept": len(samples),
        "skipped_single_cand": skipped_single_cand,
        "skipped_non_answer_teacher": skipped_non_answer_teacher,
        "skipped_non_ans_by_turn": dict(sorted(skipped_by_turn_non_ans.items())),
    }
    return samples, stats


def build_pair_features_gpu(
    sample_states: torch.Tensor,         # (B, 444)
    cand_cols_flat: torch.Tensor,        # (M,)
    sample_idx_for_cand: torch.Tensor,   # (M,) mapping each cand row -> sample index 0..B-1
    static_feats_gpu: torch.Tensor,      # (2315, 157)
    unique_pres_gpu: torch.Tensor,       # (2315, 26)
) -> torch.Tensor:
    """Build (M, 602) feature matrix directly on GPU."""
    states_rep = sample_states[sample_idx_for_cand]         # (M, 444)
    c_static = static_feats_gpu[cand_cols_flat]             # (M, 157)
    c_pres = unique_pres_gpu[cand_cols_flat]                # (M, 26)
    letter_freqs = states_rep[:, 418:444]                   # (M, 26)
    overlap = (letter_freqs * c_pres).sum(dim=1, keepdim=True) / 5.0  # (M, 1)
    return torch.cat([states_rep, c_static, overlap], dim=1)  # (M, 602)


def pack_batch_train(
    batch_samples: list[Sample],
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    states_np = np.stack([s.state for s in batch_samples], axis=0)
    cols_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    sizes: list[int] = []

    for bi, s in enumerate(batch_samples):
        n_neg = s.neg_cols.shape[0]
        max_neg = MAX_TRAIN_CANDS - 1
        if n_neg > max_neg:
            chosen = rng.choice(n_neg, size=max_neg, replace=False)
            negs = s.neg_cols[chosen]
        else:
            negs = s.neg_cols
        # Positive is always placed at slot 0.
        cols = np.empty(1 + negs.shape[0], dtype=np.int64)
        cols[0] = s.pos_col
        cols[1:] = negs
        cols_list.append(cols)
        idx_list.append(np.full(cols.shape[0], bi, dtype=np.int64))
        sizes.append(cols.shape[0])

    return (
        torch.from_numpy(states_np).to(device, non_blocking=True),
        torch.from_numpy(np.concatenate(cols_list)).to(device, non_blocking=True),
        torch.from_numpy(np.concatenate(idx_list)).to(device, non_blocking=True),
        sizes,
    )


def pack_batch_val(
    batch_samples: list[Sample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], list[int]]:
    states_np = np.stack([s.state for s in batch_samples], axis=0)
    cols_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    sizes: list[int] = []
    pos_offsets: list[int] = []
    turns: list[int] = []

    for bi, s in enumerate(batch_samples):
        cols = s.valid_cols.astype(np.int64)
        pos_matches = np.flatnonzero(cols == s.pos_col)
        pos_offsets.append(int(pos_matches[0]))
        cols_list.append(cols)
        idx_list.append(np.full(cols.shape[0], bi, dtype=np.int64))
        sizes.append(cols.shape[0])
        turns.append(s.turn)

    return (
        torch.from_numpy(states_np).to(device, non_blocking=True),
        torch.from_numpy(np.concatenate(cols_list)).to(device, non_blocking=True),
        torch.from_numpy(np.concatenate(idx_list)).to(device, non_blocking=True),
        sizes,
        pos_offsets,
        turns,
    )


@torch.no_grad()
def evaluate(
    model: CandidateScorerMLP,
    val_samples: list[Sample],
    static_feats_gpu: torch.Tensor,
    unique_pres_gpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float, float]:
    """Score ALL valid remaining candidates per validation sample."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    t2_correct = 0
    t2_n = 0

    for start in range(0, len(val_samples), batch_size):
        batch = val_samples[start : start + batch_size]
        states_t, cols_t, idx_t, sizes, pos_offsets, turns = pack_batch_val(batch, device)
        x = build_pair_features_gpu(states_t, cols_t, idx_t, static_feats_gpu, unique_pres_gpu)
        scores_flat = model(x)
        split_scores = torch.split(scores_flat, sizes)

        for scores_i, target_pos, turn_i in zip(split_scores, pos_offsets, turns):
            target = torch.tensor(target_pos, dtype=torch.long, device=device)
            loss_i = F.cross_entropy(scores_i.unsqueeze(0), target.unsqueeze(0))
            pred = int(scores_i.argmax().item())
            is_correct = int(pred == target_pos)

            total_loss += float(loss_i.item())
            total_correct += is_correct
            total_n += 1
            if turn_i >= 2:
                t2_correct += is_correct
                t2_n += 1

    avg_loss = total_loss / total_n
    acc = total_correct / total_n
    t2_acc = (t2_correct / t2_n) if t2_n > 0 else 0.0
    return avg_loss, acc, t2_acc


def save_plot(history: dict[str, list[float]], best_epoch: int, out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax_loss.plot(epochs, history["train_loss"], label="train_loss (<=64 cands)", linewidth=2)
    ax_loss.plot(epochs, history["val_loss"], label="val_loss (all valid cands)", linewidth=2)
    ax_loss.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"best (ep {best_epoch})")
    ax_loss.set_title("Listwise Cross-Entropy Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["val_acc"], label="val_acc", linewidth=2)
    ax_acc.plot(epochs, history["val_acc_t2"], label="val_acc_turn2+", linewidth=2, linestyle=":")
    ax_acc.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"best (ep {best_epoch})")
    ax_acc.set_title("Exact Validation Accuracy (All Valid Cands)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data = np.load(DATASET_PATH)
    patterns = np.load(PATTERNS_PATH)
    answer_indices = np.load(ANSWER_INDICES_PATH)
    answers = ANSWERS_PATH.read_text(encoding="utf-8").split()

    guess_to_ans_col = {int(g): col for col, g in enumerate(answer_indices.tolist())}
    static_feats_np, unique_pres_np = build_static_candidate_features(answers)
    static_feats_gpu = torch.from_numpy(static_feats_np).to(device)
    unique_pres_gpu = torch.from_numpy(unique_pres_np).to(device)

    train_samples, tr_stats = reconstruct_samples(
        "train",
        data["X_train"],
        data["y_train"],
        data["turn_train"],
        data["ans_train"],
        patterns,
        guess_to_ans_col,
    )
    val_samples, va_stats = reconstruct_samples(
        "val",
        data["X_val"],
        data["y_val"],
        data["turn_val"],
        data["ans_val"],
        patterns,
        guess_to_ans_col,
    )

    print(
        f"Train samples kept: {tr_stats['kept']}/{tr_stats['total']} "
        f"(skipped {tr_stats['skipped_single_cand']} single-cand, "
        f"{tr_stats['skipped_non_answer_teacher']} non-answer teacher: {tr_stats['skipped_non_ans_by_turn']})"
    )
    print(
        f"Val samples kept:   {va_stats['kept']}/{va_stats['total']} "
        f"(skipped {va_stats['skipped_single_cand']} single-cand, "
        f"{va_stats['skipped_non_answer_teacher']} non-answer teacher: {va_stats['skipped_non_ans_by_turn']})"
    )

    model = CandidateScorerMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_acc_t2": [],
    }
    best_val_loss = float("inf")
    best_epoch = -1

    print(f"\n{'Ep':>3} | {'train_loss':>10} | {'val_loss':>10} | {'val_acc':>9} | {'val_acc_t2+':>11}")
    print("-" * 55)

    n_train = len(train_samples)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(n_train)
        running_loss = 0.0
        running_n = 0

        for start in range(0, n_train, BATCH_SAMPLES):
            batch_idx = order[start : start + BATCH_SAMPLES]
            batch = [train_samples[int(i)] for i in batch_idx]

            states_t, cols_t, idx_t, sizes = pack_batch_train(batch, rng, device)
            x = build_pair_features_gpu(states_t, cols_t, idx_t, static_feats_gpu, unique_pres_gpu)

            # 1. Clear gradients.
            optimizer.zero_grad()

            # 2. Forward pass across all packed (state, candidate) pairs.
            scores_flat = model(x)

            # 3. Compute mean listwise cross-entropy loss (positive is slot 0).
            split_scores = torch.split(scores_flat, sizes)
            target_zero = torch.zeros(1, dtype=torch.long, device=device)
            batch_loss = torch.stack(
                [F.cross_entropy(s.unsqueeze(0), target_zero) for s in split_scores]
            ).mean()

            # 4. Backward pass.
            batch_loss.backward()

            # 5. Update weights.
            optimizer.step()

            bs = len(batch)
            running_loss += float(batch_loss.item()) * bs
            running_n += bs

        train_loss = running_loss / running_n
        val_loss, val_acc, val_acc_t2 = evaluate(
            model, val_samples, static_feats_gpu, unique_pres_gpu, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_acc_t2"].append(val_acc_t2)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": INPUT_DIM,
                    "hidden_1": HIDDEN_1,
                    "hidden_2": HIDDEN_2,
                    "dropout": DROPOUT,
                    "state_dim": STATE_DIM,
                    "static_cand_dim": STATIC_CAND_DIM,
                    "dynamic_cand_dim": DYNAMIC_CAND_DIM,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": val_acc,
                    "best_val_acc_turn2plus": val_acc_t2,
                    "train_stats": tr_stats,
                    "val_stats": va_stats,
                },
                CHECKPOINT_PATH,
            )
            marker = "  *"

        print(
            f"{epoch:3d} | {train_loss:10.4f} | {val_loss:10.4f} | "
            f"{val_acc:9.4f} | {val_acc_t2:11.4f}{marker}"
        )

    save_plot(history, best_epoch, PLOT_PATH)
    print(
        f"\nBest checkpoint saved to {CHECKPOINT_PATH} "
        f"(epoch {best_epoch}, val_loss={best_val_loss:.4f}, "
        f"val_acc={history['val_acc'][best_epoch - 1]:.4f}, "
        f"val_acc_turn2+={history['val_acc_t2'][best_epoch - 1]:.4f})"
    )
    print(f"Training curves saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
