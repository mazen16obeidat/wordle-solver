"""Evaluate ml/mlp_best.pt on all held-out validation target words.

Compares three solvers side-by-side on np.unique(ans_val):
  1. Pure MLP (no repeats):
       Pick highest-logit class not already guessed. No fallback to answers.
  2. MLP + Candidate Masking:
       Mask out already-guessed words. When 1-2 valid remaining answers exist,
       or when 3 remain and the MLP's top unplayed guess is inconsistent with
       prior feedback, pick a valid remaining answer (highest-logit among
       remaining answers if represented in the model's classes, else cands[0]).
  3. Baseline (hard-mode max-entropy solver matching simulate.cpp).

Prints win rate (<= 6), average guesses (solved), max guesses, full guess
distribution (1-6 + losses), and fallback counts.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from benchmark_baseline import (
    MAX_GUESSES,
    ML_DIR,
    SOLVED_CODE,
    feedback_against_guess,
    load_words,
    select_best_guess,
    words_to_chars,
)
from generate_dataset import answer_letter_presence, decode_digits, encode_state
from train_mlp import WordleMLP

CHECKPOINT_PATH = ML_DIR / "mlp_best.pt"
DATASET_PATH = ML_DIR / "dataset.npz"


def update_clues(
    guessed: np.ndarray,
    green: np.ndarray,
    yellow: np.ndarray,
    gray: np.ndarray,
    g_word_chars: np.ndarray,
    pat: int,
) -> None:
    digits = decode_digits(pat)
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


def summarize_results(
    name: str,
    solved_turns: list[int],
    losses: int,
    n_total: int,
    fallback_stats: dict[str, int] | None = None,
    max_turns_all: int | None = None,
) -> dict[str, object]:
    wins = len(solved_turns)
    win_rate = wins / n_total
    avg_solved = (sum(solved_turns) / wins) if wins > 0 else float("nan")
    max_solved = max(solved_turns) if wins > 0 else 0
    dist = {k: sum(1 for t in solved_turns if t == k) for k in range(1, MAX_GUESSES + 1)}
    return {
        "name": name,
        "wins": wins,
        "losses": losses,
        "n_total": n_total,
        "win_rate": win_rate,
        "avg_solved": avg_solved,
        "max_solved": max_solved,
        "max_turns_all": max_turns_all,
        "dist": dist,
        "fallback_stats": fallback_stats or {},
    }


@torch.no_grad()
def eval_mlp_mode(
    name: str,
    use_masking: bool,
    model: WordleMLP,
    class_to_guess_idx: np.ndarray,
    guess_to_class: dict[int, int],
    device: torch.device,
    val_ans_cols: np.ndarray,
    patterns: np.ndarray,
    guess_chars: np.ndarray,
    answer_indices: np.ndarray,
    ans_letter_pres: np.ndarray,
    norm_log_denom: float,
    all_pool: np.ndarray,
    all_cands: np.ndarray,
) -> dict[str, object]:
    n_total = len(val_ans_cols)
    num_classes = len(class_to_guess_idx)
    solved_turns: list[int] = []
    losses = 0
    loss_examples: list[str] = []

    fallback_turns = 0
    fallback_outside_pool = 0
    fallback_le2 = 0
    fallback_inconsistent_le3 = 0
    top_outside_pool_any_turn = 0
    unsolvable_target_count = 0

    for ans_i in val_ans_cols.tolist():
        if int(answer_indices[ans_i]) not in guess_to_class:
            unsolvable_target_count += 1

        cands = all_cands
        pool = all_pool
        used_guesses: set[int] = set()
        guessed = np.zeros(26, dtype=np.float32)
        green = np.zeros((5, 26), dtype=np.float32)
        yellow = np.zeros((5, 26), dtype=np.float32)
        gray = np.zeros((5, 26), dtype=np.float32)

        solved = False
        for turn in range(1, MAX_GUESSES + 1):
            state = encode_state(
                guessed, green, yellow, gray, turn, cands, ans_letter_pres, norm_log_denom
            )
            x = torch.from_numpy(state).unsqueeze(0).to(device)
            logits = model(x).squeeze(0).cpu().numpy()

            # Mask out already-guessed words (by mapping used guess IDs -> class IDs).
            masked_logits = logits.copy()
            for ug in used_guesses:
                c = guess_to_class.get(ug)
                if c is not None:
                    masked_logits[c] = -np.inf

            top_class = int(np.argmax(masked_logits))
            top_g_idx = int(class_to_guess_idx[top_class])

            # Check whether top_g_idx is inside the current hard-mode consistent pool.
            top_in_pool = bool(np.any(pool == top_g_idx))
            if not top_in_pool:
                top_outside_pool_any_turn += 1

            g_idx = top_g_idx
            if use_masking:
                n_c = int(cands.shape[0])
                need_fallback = False
                if n_c <= 2:
                    need_fallback = True
                    fallback_le2 += 1
                    if not top_in_pool:
                        fallback_outside_pool += 1
                elif n_c == 3 and not top_in_pool:
                    need_fallback = True
                    fallback_inconsistent_le3 += 1
                    fallback_outside_pool += 1

                if need_fallback:
                    # Pick valid remaining candidate: prefer highest-logit unplayed
                    # candidate known to the model; otherwise fall back to cands[0].
                    best_c_g: int | None = None
                    best_c_logit = -math.inf
                    for ci in cands.tolist():
                        cg = int(answer_indices[ci])
                        if cg in used_guesses:
                            continue
                        cls = guess_to_class.get(cg)
                        if cls is not None:
                            val = float(logits[cls])
                            if val > best_c_logit:
                                best_c_logit = val
                                best_c_g = cg
                    if best_c_g is None:
                        for ci in cands.tolist():
                            cg = int(answer_indices[ci])
                            if cg not in used_guesses:
                                best_c_g = cg
                                break
                    if best_c_g is None:
                        best_c_g = int(answer_indices[cands[0]])
                    if best_c_g != top_g_idx:
                        fallback_turns += 1
                    g_idx = best_c_g

            used_guesses.add(g_idx)
            pat = int(patterns[g_idx, ans_i])
            if pat == SOLVED_CODE:
                solved_turns.append(turn)
                solved = True
                break

            update_clues(guessed, green, yellow, gray, guess_chars[g_idx], pat)
            cands = cands[patterns[g_idx, cands] == pat]
            pool_fb = feedback_against_guess(guess_chars[g_idx], guess_chars[pool])
            pool = pool[pool_fb == pat]

        if not solved:
            losses += 1
            loss_examples.append(str(ans_i))

    stats = {
        "fallback_turns": fallback_turns,
        "fallback_outside_pool": fallback_outside_pool,
        "fallback_le2": fallback_le2,
        "fallback_inconsistent_le3": fallback_inconsistent_le3,
        "top_outside_pool_any_turn": top_outside_pool_any_turn,
        "unsolvable_targets_not_in_classes": unsolvable_target_count,
    }
    return summarize_results(name, solved_turns, losses, n_total, fallback_stats=stats)


def eval_baseline_on_subset(
    val_ans_cols: np.ndarray,
    patterns: np.ndarray,
    guess_chars: np.ndarray,
    answer_indices: np.ndarray,
    all_pool: np.ndarray,
    all_cands: np.ndarray,
) -> dict[str, object]:
    n_guesses = guess_chars.shape[0]
    is_cand_init = np.zeros(n_guesses, dtype=bool)
    is_cand_init[answer_indices] = True
    first_idx, _, _ = select_best_guess(
        patterns, guess_chars, answer_indices, all_pool, all_cands, is_cand_init
    )

    node_cache: dict[tuple[tuple[int, int], ...], tuple[int, np.ndarray, np.ndarray]] = {}
    cand_mask_buf = np.zeros(n_guesses, dtype=bool)

    solved_turns: list[int] = []
    all_turns: list[int] = []
    losses = 0

    for ans_i in val_ans_cols.tolist():
        history: list[tuple[int, int]] = []
        pool = all_pool
        cands = all_cands
        turn = 0
        while True:
            turn += 1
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

            pat = int(patterns[g_idx, ans_i])
            if pat == SOLVED_CODE:
                all_turns.append(turn)
                if turn <= MAX_GUESSES:
                    solved_turns.append(turn)
                else:
                    losses += 1
                break

            history.append((g_idx, pat))
            cands = cands[patterns[g_idx, cands] == pat]
            pool_fb = feedback_against_guess(guess_chars[g_idx], guess_chars[pool])
            pool = pool[pool_fb == pat]

    return summarize_results(
        "Baseline (Hard-Mode Entropy)",
        solved_turns,
        losses,
        len(val_ans_cols),
        max_turns_all=max(all_turns),
    )


def print_comparison(results: list[dict[str, object]]) -> None:
    col_w = 24
    header = f"{'Metric':<34} | " + " | ".join(f"{r['name']:>{col_w}}" for r in results)
    print("\n" + header)
    print("-" * len(header))

    def row(label: str, values: list[str]) -> None:
        print(f"{label:<34} | " + " | ".join(f"{v:>{col_w}}" for v in values))

    row(
        "Win rate (<= 6 guesses)",
        [
            f"{r['wins']}/{r['n_total']} ({r['win_rate'] * 100:.2f}%)"
            for r in results
        ],
    )
    row("Losses (> 6 guesses)", [str(r["losses"]) for r in results])
    row("Avg guesses (solved only)", [f"{r['avg_solved']:.4f}" for r in results])
    row(
        "Max guesses (solved / true)",
        [
            (
                f"{r['max_solved']} / {r['max_turns_all']}"
                if r["max_turns_all"] is not None
                else f"{r['max_solved']} (capped at {MAX_GUESSES})"
            )
            for r in results
        ],
    )
    print("-" * len(header))
    for k in range(1, MAX_GUESSES + 1):
        row(f"  Solved in {k}", [str(r["dist"][k]) for r in results])
    row("  Losses (> 6)", [str(r["losses"]) for r in results])
    print("-" * len(header))
    row(
        "Fallbacks: changed top guess",
        [str(r["fallback_stats"].get("fallback_turns", "-")) for r in results],
    )
    row(
        "Fallbacks: top outside pool",
        [str(r["fallback_stats"].get("fallback_outside_pool", "-")) for r in results],
    )
    row(
        "  (via <=2 remaining rule)",
        [str(r["fallback_stats"].get("fallback_le2", "-")) for r in results],
    )
    row(
        "  (via ==3 inconsistent rule)",
        [str(r["fallback_stats"].get("fallback_inconsistent_le3", "-")) for r in results],
    )
    row(
        "Top guess outside pool (all turns)",
        [str(r["fallback_stats"].get("top_outside_pool_any_turn", "-")) for r in results],
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    guesses = load_words(ML_DIR / "guesses.txt")
    answers = load_words(ML_DIR / "answers.txt")
    patterns = np.load(ML_DIR / "patterns.npy")
    answer_indices = np.load(ML_DIR / "answer_indices.npy")
    data = np.load(DATASET_PATH)

    val_ans_cols = np.unique(data["ans_val"].astype(np.int32))
    print(f"Evaluating on {len(val_ans_cols)} unique held-out target words (np.unique(ans_val)).")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    class_to_guess_idx = ckpt["class_to_guess_idx"].cpu().numpy().astype(np.int64)
    guess_to_class = {int(g): c for c, g in enumerate(class_to_guess_idx.tolist())}

    model = WordleMLP(
        input_dim=int(ckpt["input_dim"]),
        num_classes=int(ckpt["num_classes"]),
        hidden_1=int(ckpt["hidden_1"]),
        hidden_2=int(ckpt["hidden_2"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    unseen_targets = sum(
        1 for ai in val_ans_cols.tolist() if int(answer_indices[ai]) not in guess_to_class
    )
    print(
        f"Loaded {CHECKPOINT_PATH.name} (epoch {ckpt['best_epoch']}, "
        f"C={ckpt['num_classes']} classes). "
        f"Held-out targets absent from model's classes: {unseen_targets}/{len(val_ans_cols)}."
    )

    guess_chars = words_to_chars(guesses)
    answer_chars = guess_chars[answer_indices]
    ans_letter_pres = answer_letter_presence(answer_chars)
    norm_log_denom = math.log1p(len(answers))
    all_pool = np.arange(len(guesses), dtype=np.int32)
    all_cands = np.arange(len(answers), dtype=np.int32)

    res_pure = eval_mlp_mode(
        "Pure MLP (no repeats)",
        False,
        model,
        class_to_guess_idx,
        guess_to_class,
        device,
        val_ans_cols,
        patterns,
        guess_chars,
        answer_indices,
        ans_letter_pres,
        norm_log_denom,
        all_pool,
        all_cands,
    )
    res_masked = eval_mlp_mode(
        "MLP + Cand Masking",
        True,
        model,
        class_to_guess_idx,
        guess_to_class,
        device,
        val_ans_cols,
        patterns,
        guess_chars,
        answer_indices,
        ans_letter_pres,
        norm_log_denom,
        all_pool,
        all_cands,
    )
    res_base = eval_baseline_on_subset(
        val_ans_cols,
        patterns,
        guess_chars,
        answer_indices,
        all_pool,
        all_cands,
    )

    print_comparison([res_pure, res_masked, res_base])


if __name__ == "__main__":
    main()
