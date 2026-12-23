"""Evaluate ml/scorer_best.pt on all 463 unique held-out validation target words.

At every turn (including turn 1), computes the 444-dim state vector, scores all
valid remaining answers using scorer_best.pt, and picks the highest-scoring
answer (no hardcoded opener, no fallback rule, only standard hard-mode
consistency filtering).

Prints a side-by-side comparison against:
  - Pure MLP (no repeats)
  - MLP + Candidate Masking
  - Baseline (Hard-Mode Max-Entropy)
"""

from __future__ import annotations

import math

import numpy as np
import torch

from benchmark_baseline import (
    MAX_GUESSES,
    ML_DIR,
    SOLVED_CODE,
    load_words,
    words_to_chars,
)
from eval_mlp import eval_baseline_on_subset, eval_mlp_mode, summarize_results, update_clues
from generate_dataset import answer_letter_presence, encode_state
from train_mlp import WordleMLP
from train_scorer import (
    CandidateScorerMLP,
    build_pair_features_gpu,
    build_static_candidate_features,
)

SCORER_CKPT_PATH = ML_DIR / "scorer_best.pt"
MLP_CKPT_PATH = ML_DIR / "mlp_best.pt"
DATASET_PATH = ML_DIR / "dataset.npz"


@torch.no_grad()
def eval_scorer(
    model: CandidateScorerMLP,
    static_feats_gpu: torch.Tensor,
    unique_pres_gpu: torch.Tensor,
    device: torch.device,
    val_ans_cols: np.ndarray,
    answers: list[str],
    patterns: np.ndarray,
    guess_chars: np.ndarray,
    answer_indices: np.ndarray,
    ans_letter_pres: np.ndarray,
    norm_log_denom: float,
    all_cands: np.ndarray,
) -> tuple[dict[str, object], str, list[tuple[str, int]]]:
    n_total = len(val_ans_cols)
    solved_turns: list[int] = []
    all_turns: list[int] = []
    losses = 0
    failed_words: list[tuple[str, int]] = []

    # Cache turn-1 choice since turn-1 state is identical for every game.
    opening_state = encode_state(
        np.zeros(26, dtype=np.float32),
        np.zeros((5, 26), dtype=np.float32),
        np.zeros((5, 26), dtype=np.float32),
        np.zeros((5, 26), dtype=np.float32),
        1,
        all_cands,
        ans_letter_pres,
        norm_log_denom,
    )
    st_t = torch.from_numpy(opening_state).unsqueeze(0).to(device)
    cols_t = torch.from_numpy(all_cands.astype(np.int64)).to(device)
    idx_t = torch.zeros(all_cands.shape[0], dtype=torch.long, device=device)
    x_open = build_pair_features_gpu(st_t, cols_t, idx_t, static_feats_gpu, unique_pres_gpu)
    open_col = int(all_cands[int(model(x_open).argmax().item())])
    open_word = answers[open_col]

    for ans_i in val_ans_cols.tolist():
        cands = all_cands
        guessed = np.zeros(26, dtype=np.float32)
        green = np.zeros((5, 26), dtype=np.float32)
        yellow = np.zeros((5, 26), dtype=np.float32)
        gray = np.zeros((5, 26), dtype=np.float32)

        turn = 0
        while True:
            turn += 1
            if turn == 1:
                chosen_col = open_col
            else:
                state = encode_state(
                    guessed, green, yellow, gray, turn, cands, ans_letter_pres, norm_log_denom
                )
                s_t = torch.from_numpy(state).unsqueeze(0).to(device)
                c_t = torch.from_numpy(cands.astype(np.int64)).to(device)
                i_t = torch.zeros(cands.shape[0], dtype=torch.long, device=device)
                x = build_pair_features_gpu(s_t, c_t, i_t, static_feats_gpu, unique_pres_gpu)
                scores = model(x)
                chosen_col = int(cands[int(scores.argmax().item())])

            g_idx = int(answer_indices[chosen_col])
            pat = int(patterns[g_idx, ans_i])
            if pat == SOLVED_CODE:
                all_turns.append(turn)
                if turn <= MAX_GUESSES:
                    solved_turns.append(turn)
                else:
                    losses += 1
                    failed_words.append((answers[ans_i], turn))
                break

            if turn >= 20:
                all_turns.append(turn)
                losses += 1
                failed_words.append((answers[ans_i], turn))
                break

            update_clues(guessed, green, yellow, gray, guess_chars[g_idx], pat)
            cands = cands[patterns[g_idx, cands] == pat]

    res = summarize_results(
        "Candidate Scorer MLP",
        solved_turns,
        losses,
        n_total,
        max_turns_all=max(all_turns) if all_turns else 0,
    )
    return res, open_word, sorted(failed_words, key=lambda item: (-item[1], item[0]))


def print_4way_table(results: list[dict[str, object]]) -> None:
    col_w = 21
    header = f"{'Metric':<28} | " + " | ".join(f"{r['name']:>{col_w}}" for r in results)
    print("\n" + header)
    print("-" * len(header))

    def row(label: str, values: list[str]) -> None:
        print(f"{label:<28} | " + " | ".join(f"{v:>{col_w}}" for v in values))

    row(
        "Win rate (<= 6 guesses)",
        [f"{r['wins']}/{r['n_total']} ({r['win_rate'] * 100:.2f}%)" for r in results],
    )
    row("Losses (> 6 guesses)", [str(r["losses"]) for r in results])
    row("Avg guesses (solved only)", [f"{r['avg_solved']:.4f}" for r in results])
    row(
        "Max guesses (solved / true)",
        [
            (
                f"{r['max_solved']} / {r['max_turns_all']}"
                if r["max_turns_all"] is not None
                else f"{r['max_solved']} (cap {MAX_GUESSES})"
            )
            for r in results
        ],
    )
    print("-" * len(header))
    for k in range(1, MAX_GUESSES + 1):
        row(f"  Solved in {k}", [str(r["dist"][k]) for r in results])
    row("  Losses (> 6)", [str(r["losses"]) for r in results])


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

    guess_chars = words_to_chars(guesses)
    answer_chars = guess_chars[answer_indices]
    ans_letter_pres = answer_letter_presence(answer_chars)
    norm_log_denom = math.log1p(len(answers))
    all_pool = np.arange(len(guesses), dtype=np.int32)
    all_cands = np.arange(len(answers), dtype=np.int32)

    # Load candidate scorer model.
    s_ckpt = torch.load(SCORER_CKPT_PATH, map_location=device, weights_only=True)
    scorer = CandidateScorerMLP(
        input_dim=int(s_ckpt["input_dim"]),
        hidden_1=int(s_ckpt["hidden_1"]),
        hidden_2=int(s_ckpt["hidden_2"]),
        dropout=float(s_ckpt["dropout"]),
    ).to(device)
    scorer.load_state_dict(s_ckpt["model_state_dict"])
    scorer.eval()

    static_feats_np, unique_pres_np = build_static_candidate_features(answers)
    static_feats_gpu = torch.from_numpy(static_feats_np).to(device)
    unique_pres_gpu = torch.from_numpy(unique_pres_np).to(device)

    res_scorer, scorer_opener, scorer_failed = eval_scorer(
        scorer,
        static_feats_gpu,
        unique_pres_gpu,
        device,
        val_ans_cols,
        answers,
        patterns,
        guess_chars,
        answer_indices,
        ans_letter_pres,
        norm_log_denom,
        all_cands,
    )
    print(
        f"Loaded {SCORER_CKPT_PATH.name} (epoch {s_ckpt['best_epoch']}). "
        f"Scorer's chosen opening guess: '{scorer_opener}'"
    )

    # Load behavior-cloning MLP for side-by-side comparison.
    m_ckpt = torch.load(MLP_CKPT_PATH, map_location=device, weights_only=True)
    class_to_guess_idx = m_ckpt["class_to_guess_idx"].cpu().numpy().astype(np.int64)
    guess_to_class = {int(g): c for c, g in enumerate(class_to_guess_idx.tolist())}
    mlp = WordleMLP(
        input_dim=int(m_ckpt["input_dim"]),
        num_classes=int(m_ckpt["num_classes"]),
        hidden_1=int(m_ckpt["hidden_1"]),
        hidden_2=int(m_ckpt["hidden_2"]),
        dropout=float(m_ckpt["dropout"]),
    ).to(device)
    mlp.load_state_dict(m_ckpt["model_state_dict"])
    mlp.eval()

    res_pure = eval_mlp_mode(
        "Pure MLP",
        False,
        mlp,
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
        "MLP + Masking",
        True,
        mlp,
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
    res_base["name"] = "Baseline (Entropy)"

    print_4way_table([res_pure, res_masked, res_scorer, res_base])

    if scorer_failed:
        failed_str = ", ".join(f"{w} ({t})" for w, t in scorer_failed)
        print(f"\nCandidate Scorer failed words (> {MAX_GUESSES}): {failed_str}")


if __name__ == "__main__":
    main()
