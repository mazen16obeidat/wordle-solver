"""Generate supervised (state, teacher_guess) dataset from the baseline solver.

Runs the exact hard-mode max-entropy solver (matching simulate.cpp) across all
2,315 target answers and records every step up to and including the winning
guess or turn 6 (nothing is recorded after a win or loss).

State vector layout (float32, length 444):
  [0:26]     letter guessed yet (0/1)
  [26:156]   green at position i (5 x 26, row-major pos*26 + letter)
  [156:286]  yellow at position i (5 x 26)
  [286:416]  gray at position i (5 x 26)
  [416]      turn / 6.0   (turn is 1-indexed: 1..6)
  [417]      log1p(num_remaining_answers) / log1p(2315)
  [418:444]  fraction of remaining valid answers containing each letter a-z

Splits the 2,315 answers deterministically (seed=42) 80/20 by target word so no
target word appears in both train and val, and saves ml/dataset.npz.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_baseline import (
    MAX_GUESSES,
    ML_DIR,
    SOLVED_CODE,
    feedback_against_guess,
    load_words,
    select_best_guess,
    words_to_chars,
)

STATE_DIM = 26 + 5 * 26 + 5 * 26 + 5 * 26 + 1 + 1 + 26
assert STATE_DIM == 444
LOG1P_MAX_ANS = math.log1p(2315)
SPLIT_SEED = 42
TRAIN_FRAC = 0.8


def decode_digits(code: int) -> tuple[int, int, int, int, int]:
    """Decode base-3 pattern code (0..242) into 5 digits (first letter = MSB)."""
    d4 = code % 3
    code //= 3
    d3 = code % 3
    code //= 3
    d2 = code % 3
    code //= 3
    d1 = code % 3
    d0 = code // 3
    return d0, d1, d2, d3, d4


def answer_letter_presence(answer_chars: np.ndarray) -> np.ndarray:
    """Return float32 matrix (A, 26) where entry (a, c) is 1.0 if answer a contains letter c."""
    n_a = answer_chars.shape[0]
    pres = np.zeros((n_a, 26), dtype=np.float32)
    rows = np.arange(n_a)[:, None]
    pres[rows, answer_chars] = 1.0
    return pres


def encode_state(
    guessed: np.ndarray,
    green: np.ndarray,
    yellow: np.ndarray,
    gray: np.ndarray,
    turn: int,
    cand_indices: np.ndarray,
    ans_letter_pres: np.ndarray,
    norm_log_denom: float,
) -> np.ndarray:
    n_c = cand_indices.shape[0]
    state = np.empty(STATE_DIM, dtype=np.float32)
    state[0:26] = guessed
    state[26:156] = green.ravel()
    state[156:286] = yellow.ravel()
    state[286:416] = gray.ravel()
    state[416] = float(turn) / float(MAX_GUESSES)
    state[417] = math.log1p(n_c) / norm_log_denom
    if n_c > 0:
        state[418:444] = ans_letter_pres[cand_indices].mean(axis=0)
    else:
        state[418:444] = 0.0
    return state


def main() -> None:
    guesses = load_words(ML_DIR / "guesses.txt")
    answers = load_words(ML_DIR / "answers.txt")
    patterns = np.load(ML_DIR / "patterns.npy")
    answer_indices = np.load(ML_DIR / "answer_indices.npy")

    n_guesses = len(guesses)
    n_answers = len(answers)
    norm_log_denom = math.log1p(n_answers)
    assert n_answers == 2315, f"Expected 2315 answers, got {n_answers}"

    guess_chars = words_to_chars(guesses)
    answer_chars = guess_chars[answer_indices]
    ans_letter_pres = answer_letter_presence(answer_chars)

    all_pool = np.arange(n_guesses, dtype=np.int32)
    all_cands = np.arange(n_answers, dtype=np.int32)

    is_cand_init = np.zeros(n_guesses, dtype=bool)
    is_cand_init[answer_indices] = True
    first_idx, _, _ = select_best_guess(
        patterns, guess_chars, answer_indices, all_pool, all_cands, is_cand_init
    )

    node_cache: dict[tuple[tuple[int, int], ...], tuple[int, np.ndarray, np.ndarray]] = {}
    cand_mask_buf = np.zeros(n_guesses, dtype=bool)

    states: list[np.ndarray] = []
    targets: list[int] = []
    turns: list[int] = []
    ans_cols: list[int] = []

    for ans_i in range(n_answers):
        history: list[tuple[int, int]] = []
        pool = all_pool
        cands = all_cands

        guessed = np.zeros(26, dtype=np.float32)
        green = np.zeros((5, 26), dtype=np.float32)
        yellow = np.zeros((5, 26), dtype=np.float32)
        gray = np.zeros((5, 26), dtype=np.float32)

        for turn in range(1, MAX_GUESSES + 1):
            if turn == 1:
                g_idx = first_idx
            else:
                key = tuple(history)
                cached = node_cache.get(key)
                if cached is not None:
                    g_idx, pool, cands = cached
                else:
                    cand_mask_buf.fill(False)
                    cand_mask_buf[answer_indices[cands]] = True
                    g_idx, _, _ = select_best_guess(
                        patterns, guess_chars, answer_indices, pool, cands, cand_mask_buf
                    )
                    node_cache[key] = (g_idx, pool, cands)

            # Record (state BEFORE this guess, teacher_guess_idx, turn, answer_col).
            states.append(
                encode_state(
                    guessed, green, yellow, gray, turn, cands, ans_letter_pres, norm_log_denom
                )
            )
            targets.append(g_idx)
            turns.append(turn)
            ans_cols.append(ans_i)

            pat = int(patterns[g_idx, ans_i])
            if pat == SOLVED_CODE or turn == MAX_GUESSES:
                break

            # Update observed clue features from (g_idx, pat).
            digits = decode_digits(pat)
            g_word_chars = guess_chars[g_idx]
            for pos in range(5):
                ch = int(g_word_chars[pos])
                guessed[ch] = 1.0
                d = digits[pos]
                if d == 2:
                    green[pos, ch] = 1.0
                elif d == 1:
                    yellow[pos, ch] = 1.0
                else:
                    gray[pos, ch] = 1.0

            history.append((g_idx, pat))
            cands = cands[patterns[g_idx, cands] == pat]
            pool_fb = feedback_against_guess(guess_chars[g_idx], guess_chars[pool])
            pool = pool[pool_fb == pat]

    X = np.stack(states, axis=0).astype(np.float32)
    y = np.array(targets, dtype=np.int32)
    turn_arr = np.array(turns, dtype=np.uint8)
    ans_arr = np.array(ans_cols, dtype=np.int32)

    assert X.shape[1] == STATE_DIM
    assert np.isfinite(X).all(), "Non-finite values in state matrix"

    # Deterministic 80/20 split by target word (answer_col).
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n_answers)
    n_train_ans = int(round(TRAIN_FRAC * n_answers))
    train_ans_set = np.zeros(n_answers, dtype=bool)
    train_ans_set[perm[:n_train_ans]] = True

    train_mask = train_ans_set[ans_arr]
    val_mask = ~train_mask

    X_train, y_train, turn_train, ans_train = (
        X[train_mask],
        y[train_mask],
        turn_arr[train_mask],
        ans_arr[train_mask],
    )
    X_val, y_val, turn_val, ans_val = (
        X[val_mask],
        y[val_mask],
        turn_arr[val_mask],
        ans_arr[val_mask],
    )

    # Assert strict disjointness of target words between train and val.
    unique_train_ans = set(ans_train.tolist())
    unique_val_ans = set(ans_val.tolist())
    assert len(unique_train_ans & unique_val_ans) == 0, "Target word leakage between train and val!"
    assert len(unique_train_ans) + len(unique_val_ans) == n_answers

    out_path = ML_DIR / "dataset.npz"
    np.savez_compressed(
        out_path,
        X_train=X_train,
        y_train=y_train,
        turn_train=turn_train,
        ans_train=ans_train,
        X_val=X_val,
        y_val=y_val,
        turn_val=turn_val,
        ans_val=ans_val,
    )

    unique_y_train = set(y_train.tolist())
    unique_y_val = set(y_val.tolist())
    unique_y_all = unique_y_train | unique_y_val
    counts_y = Counter(y.tolist())

    print(f"Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"State shape: {X.shape} ({X.dtype})")
    print(f"Train samples: {len(y_train)}  |  Val samples: {len(y_val)}  |  Total: {len(y)}")
    print(
        f"Unique target words -> train: {len(unique_train_ans)}, val: {len(unique_val_ans)}, "
        f"intersection: {len(unique_train_ans & unique_val_ans)}"
    )
    print(
        f"Unique teacher guess classes (y) -> train: {len(unique_y_train)}, "
        f"val: {len(unique_y_val)}, total: {len(unique_y_all)}"
    )
    print("Top 5 most common teacher guesses:")
    for rank, (g_idx, cnt) in enumerate(counts_y.most_common(5), start=1):
        print(f"  {rank}. {guesses[g_idx]} (idx={g_idx}): {cnt}")


if __name__ == "__main__":
    main()
