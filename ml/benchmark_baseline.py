"""Benchmark the repo's existing hard-mode entropy solver using ml/patterns.npy.

Faithfully matches formula.cpp and simulate.cpp:
  - Initial guess pool: sorted unique union (ml/guesses.txt, 14,855 words).
  - Candidates: ml/answers.txt (2,315 words).
  - If <= 2 candidates remain, guess candidates[0] (first in answerWords order).
  - Otherwise maximize Shannon entropy H = -sum(p * log2(p)) over current pool
    (with eps = 1e-9).
  - Tie-breakers:
      1. Prefer remaining candidates over non-candidates.
      2. Higher positional letter-frequency score across remaining candidates.
      3. Earlier word in pool order (preserved on tie, matching formula.cpp).
  - Hard mode: filter both candidates and pool with feedback(guess, w) == pattern.

Because the solver is deterministic, we memoize bestGuess by exact (pool, cands)
history tuple (turn-1 guess is shared across all 2,315 games; turn-2 guesses are
shared across every game producing the same first-turn pattern, etc.).

Continues solving past turn 6 to record true worst-case and all-games average
guesses, while reporting <= 6 as solved (win) and > 6 as losses.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parent
MAX_GUESSES = 6
SOLVED_CODE = 242
EPS = 1e-9


def load_words(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split()


def words_to_chars(words: list[str]) -> np.ndarray:
    arr = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
    return arr.reshape(len(words), 5) - ord("a")


def feedback_against_guess(guess_char: np.ndarray, words_chars: np.ndarray) -> np.ndarray:
    """Compute base-3 feedback codes for one guess (5,) against many words (N, 5)."""
    n = words_chars.shape[0]
    green = words_chars == guess_char[None, :]  # (N, 5)
    ans_used = green.copy()
    res = np.zeros((n, 5), dtype=np.uint8)
    res[green] = 2

    for i in range(5):
        need = ~green[:, i]
        gi = guess_char[i]
        for j in range(5):
            match = need & (~ans_used[:, j]) & (words_chars[:, j] == gi)
            res[match, i] = 1
            ans_used[match, j] = True
            need &= ~match

    return (
        res[:, 0] * np.uint8(81)
        + res[:, 1] * np.uint8(27)
        + res[:, 2] * np.uint8(9)
        + res[:, 3] * np.uint8(3)
        + res[:, 4]
    )


def score_pool_entropy(
    patterns: np.ndarray,
    pool_indices: np.ndarray,
    cand_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (H, E) arrays for every guess in pool_indices against cand_indices."""
    n_p = pool_indices.shape[0]
    n_c = cand_indices.shape[0]
    sub = patterns[np.ix_(pool_indices, cand_indices)]  # (P, C) uint8

    # Count pattern histograms in one vectorized bincount per chunk.
    chunk_size = max(1, (8_000_000 // max(1, n_c)))
    h = np.empty(n_p, dtype=np.float64)
    e = np.empty(n_p, dtype=np.float64)
    inv_n = 1.0 / n_c

    for start in range(0, n_p, chunk_size):
        end = min(start + chunk_size, n_p)
        block = sub[start:end]
        m = end - start
        offsets = (np.arange(m, dtype=np.int32)[:, None] * 243) + block.astype(np.int32)
        counts = np.bincount(offsets.ravel(), minlength=m * 243).reshape(m, 243)

        p = counts.astype(np.float64) * inv_n
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(counts > 0, np.log2(p), 0.0)
        h[start:end] = -np.sum(p * logp, axis=1)
        e[start:end] = np.sum(counts.astype(np.float64) ** 2, axis=1) * inv_n

    return h, e


def positional_scores(
    guess_chars: np.ndarray,
    cand_chars: np.ndarray,
    pool_indices: np.ndarray,
    cand_indices: np.ndarray,
) -> np.ndarray:
    """Compute formula.cpp positionalScore for every guess in pool_indices."""
    n_c = cand_indices.shape[0]
    # Per-position letter frequencies among remaining candidates: (5, 26).
    freqs = np.empty((5, 26), dtype=np.float64)
    cc = cand_chars[cand_indices]
    for pos in range(5):
        freqs[pos] = np.bincount(cc[:, pos], minlength=26) / n_c

    gc = guess_chars[pool_indices]  # (P, 5)
    scores = np.zeros(pool_indices.shape[0], dtype=np.float64)
    for pos in range(5):
        scores += freqs[pos, gc[:, pos]]
    return scores


def select_best_guess(
    patterns: np.ndarray,
    guess_chars: np.ndarray,
    answer_indices: np.ndarray,
    pool_indices: np.ndarray,
    cand_indices: np.ndarray,
    is_cand_mask_full: np.ndarray,
) -> tuple[int, float, float]:
    """Exact replica of formula.cpp::bestGuess().

    Returns (guess_idx_in_pool_array, H, E).
    """
    n_c = cand_indices.shape[0]
    if n_c == 0:
        raise ValueError("No candidates left")

    if n_c <= 2:
        g_idx = int(answer_indices[cand_indices[0]])
        counts = np.bincount(patterns[g_idx, cand_indices], minlength=243)
        nz = counts[counts > 0].astype(np.float64)
        p = nz / n_c
        h = float(-np.sum(p * np.log2(p)))
        e = float(np.sum(nz * nz) / n_c)
        return g_idx, h, e

    h_arr, e_arr = score_pool_entropy(patterns, pool_indices, cand_indices)
    max_h = float(h_arr.max())

    # Narrow to guesses within eps of max_h to match formula.cpp tie-breaking
    # while preserving exact left-to-right scan order.
    # Note: because formula.cpp scans sequentially with bestScore.H updating only
    # when s.H > bestScore.H + eps, the sequential scan over pool indices is exact
    # and fast when pre-filtered to within 2*eps of max_h.
    near_mask = h_arr >= (max_h - 2.0 * EPS)
    near_positions = np.flatnonzero(near_mask)

    is_cand_near = is_cand_mask_full[pool_indices[near_positions]]
    pos_scores_all: np.ndarray | None = None

    def get_pos(local_idx: int) -> float:
        nonlocal pos_scores_all
        if pos_scores_all is None:
            pos_scores_all = positional_scores(
                guess_chars,
                guess_chars[answer_indices],
                pool_indices[near_positions],
                cand_indices,
            )
        return float(pos_scores_all[local_idx])

    have_best = False
    best_local = 0
    best_h = -math.inf
    best_is_cand = False
    best_pos = 0.0

    for local_idx in range(near_positions.shape[0]):
        pi = int(near_positions[local_idx])
        s_h = float(h_arr[pi])
        is_cand = bool(is_cand_near[local_idx])

        better = False
        pos_val = 0.0
        if not have_best or s_h > best_h + EPS:
            better = True
        elif abs(s_h - best_h) <= EPS:
            if is_cand and not best_is_cand:
                better = True
            elif is_cand == best_is_cand:
                pos_val = get_pos(local_idx)
                if best_pos == 0.0:
                    best_pos = get_pos(best_local)
                if pos_val > best_pos + EPS:
                    better = True

        if better:
            best_local = local_idx
            best_h = s_h
            best_is_cand = is_cand
            best_pos = pos_val if pos_val != 0.0 else 0.0
            have_best = True

    chosen_pi = int(near_positions[best_local])
    return int(pool_indices[chosen_pi]), float(h_arr[chosen_pi]), float(e_arr[chosen_pi])


def main() -> None:
    t0 = time.perf_counter()
    guesses = load_words(ML_DIR / "guesses.txt")
    answers = load_words(ML_DIR / "answers.txt")
    patterns = np.load(ML_DIR / "patterns.npy")
    answer_indices = np.load(ML_DIR / "answer_indices.npy")

    n_guesses = len(guesses)
    n_answers = len(answers)
    guess_chars = words_to_chars(guesses)
    all_pool = np.arange(n_guesses, dtype=np.int32)
    all_cands = np.arange(n_answers, dtype=np.int32)

    # Precompute opening guess (identical for every game).
    is_cand_init = np.zeros(n_guesses, dtype=bool)
    is_cand_init[answer_indices] = True
    first_idx, first_h, first_e = select_best_guess(
        patterns, guess_chars, answer_indices, all_pool, all_cands, is_cand_init
    )
    first_word = guesses[first_idx]
    print(f"Opening guess: {first_word} (H = {first_h:.6f} bits, E = {first_e:.6f})")

    # Memoize state transitions by exact (guess_idx, pattern) history tuple.
    # This avoids recomputing identical turn-2, turn-3, ... bestGuess calls.
    node_cache: dict[tuple[tuple[int, int], ...], tuple[int, np.ndarray, np.ndarray]] = {}
    cand_mask_buf = np.zeros(n_guesses, dtype=bool)

    guess_counts: list[int] = []
    failed_words: list[dict[str, object]] = []
    hard_mode_violations = 0
    turn2_guesses: Counter[str] = Counter()

    for ans_i in range(n_answers):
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

            if turn == 2:
                turn2_guesses[guesses[g_idx]] += 1

            # Verify hard mode: g_idx must agree with every previous (pg, pf).
            for pg, pf in history:
                fb = int(feedback_against_guess(guess_chars[pg], guess_chars[g_idx : g_idx + 1])[0])
                if fb != pf:
                    hard_mode_violations += 1
                    break

            pat = int(patterns[g_idx, ans_i])
            if pat == SOLVED_CODE:
                guess_counts.append(turn)
                if turn > MAX_GUESSES:
                    failed_words.append({"word": answers[ans_i], "guesses": turn})
                break

            history.append((g_idx, pat))
            cands = cands[patterns[g_idx, cands] == pat]
            pool_fb = feedback_against_guess(guess_chars[g_idx], guess_chars[pool])
            pool = pool[pool_fb == pat]

            if turn > 20:
                raise RuntimeError(f"Exceeded safety limit solving {answers[ans_i]!r}")

    elapsed = time.perf_counter() - t0
    counts_arr = np.array(guess_counts, dtype=np.int32)
    solved_mask = counts_arr <= MAX_GUESSES
    wins = int(solved_mask.sum())
    losses = int((~solved_mask).sum())
    win_rate = wins / n_answers
    avg_all = float(counts_arr.mean())
    avg_solved = float(counts_arr[solved_mask].mean()) if wins > 0 else None
    max_guesses = int(counts_arr.max())

    dist = {str(k): int((counts_arr == k).sum()) for k in range(1, MAX_GUESSES + 1)}
    dist["losses"] = losses

    dist_extended = {str(k): int((counts_arr == k).sum()) for k in range(1, max_guesses + 1)}

    metrics = {
        "solver": "hard_mode_max_entropy_baseline",
        "mode": "hard",
        "num_answers": n_answers,
        "num_guesses_pool": n_guesses,
        "max_allowed_guesses": MAX_GUESSES,
        "opening_guess": first_word,
        "opening_entropy_bits": round(first_h, 6),
        "opening_expected_remaining": round(first_e, 6),
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 6),
        "avg_guesses_all": round(avg_all, 6),
        "avg_guesses_solved_only": round(avg_solved, 6) if avg_solved is not None else None,
        "max_guesses": max_guesses,
        "distribution": dist,
        "distribution_including_beyond_6": dist_extended,
        "hard_mode_violations": hard_mode_violations,
        "failed_words": sorted(failed_words, key=lambda x: (-int(x["guesses"]), str(x["word"]))),
        "top_second_guesses": [
            {"word": w, "count": c} for w, c in turn2_guesses.most_common(10)
        ],
        "runtime_seconds": round(elapsed, 2),
    }

    out_path = ML_DIR / "baseline_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"\nResults over {n_answers} answers ({elapsed:.2f}s):")
    print(f"  Opening guess:        {first_word} (H = {first_h:.4f} bits, E = {first_e:.4f})")
    print(f"  Wins (<= {MAX_GUESSES}):          {wins} / {n_answers} ({win_rate * 100:.2f}%)")
    print(f"  Losses (> {MAX_GUESSES}):         {losses}")
    print(f"  Avg guesses (all):    {avg_all:.4f}")
    if avg_solved is not None:
        print(f"  Avg guesses (solved): {avg_solved:.4f}")
    print(f"  Max guesses:          {max_guesses}")
    print(f"  Hard-mode violations: {hard_mode_violations}")
    print("  Distribution:")
    for k in range(1, MAX_GUESSES + 1):
        print(f"    {k}: {dist[str(k)]:5d}")
    print(f"    losses (>{MAX_GUESSES}): {losses:5d}")
    if failed_words:
        words_str = ", ".join(f"{x['word']} ({x['guesses']})" for x in metrics["failed_words"])
        print(f"  Failed words: {words_str}")
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()
