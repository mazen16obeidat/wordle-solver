# Wordle Solver ML (Behavior Cloning)

A compact PyTorch project exploring machine learning fundamentals by cloning the behavior of this repository's existing C++ hard-mode Wordle solver (`formula.cpp` / `simulate.cpp`).

## Goal

Replicate the repository's max-entropy hard-mode solver using neural networks trained on CUDA, compare **closed-vocabulary classification** against **open-vocabulary listwise candidate scoring**, and understand where offline accuracy metrics diverge from real gameplay performance.

## Pipeline Overview

| Script | Role | Key Output |
| --- | --- | --- |
| [`build_table.py`](build_table.py) | Vectorized NumPy precomputation of all `14,855 × 2,315 = 34,389,325` feedback patterns as base-3 `uint8` (`0=gray, 1=yellow, 2=green`, `242=solved`). Verified against `formula.cpp` with **0 mismatches**. | `patterns.npy`, `answer_indices.npy`, `guesses.txt`, `answers.txt` |
| [`benchmark_baseline.py`](benchmark_baseline.py) | Faithful Python/NumPy replica of the C++ hard-mode entropy solver over all 2,315 answers (opener: `tarse`, `2,309/2,315 = 99.74%`, `3.5301` avg solved, `6` losses at 7 guesses). Matches `simulate.cpp` exactly. | [`baseline_metrics.json`](baseline_metrics.json) |
| [`generate_dataset.py`](generate_dataset.py) | Records every `(state, teacher_guess, turn, answer_col)` step up to win or turn 6 (`8,187` samples total). Uses a 444-dim `float32` state vector and a deterministic, leak-free **80/20 split by target word** (`seed=42`: `1,852` train / `463` val targets, `0` overlap). | `dataset.npz` |
| [`train_mlp.py`](train_mlp.py) | Trains a closed-vocabulary classifier `444 → 512 → 256 → 2,022` (`878,822` params) with `CrossEntropyLoss`, `Dropout(0.2)`, and `Adam(lr=1e-3, wd=1e-4)` for 30 epochs. | `mlp_best.pt`, [`training_curves.png`](training_curves.png) |
| [`eval_mlp.py`](eval_mlp.py) | Evaluates the classifier on all 463 held-out target words in two modes (Pure MLP vs. MLP + Candidate Masking) alongside the baseline solver. | Console report |
| [`train_scorer.py`](train_scorer.py) | Trains an open-vocabulary listwise candidate scorer `(state, candidate) → score` (`602 → 256 → 128 → 1`, `187,393` params) using listwise cross-entropy (positive + up to 63 valid negatives) for 15 epochs. | `scorer_best.pt`, [`scorer_curves.png`](scorer_curves.png) |
| [`eval_scorer.py`](eval_scorer.py) | Runs full end-to-end Wordle games across all 463 held-out targets using only `scorer_best.pt` (no hardcoded opener, no fallback rule) alongside all prior models. | Console report |

### State & Feature Layout
- **State vector (`444` floats):**
  - `[0:26]` letter guessed yet (`0/1`)
  - `[26:156]` green at position `i` (`5×26`)
  - `[156:286]` yellow at position `i` (`5×26`)
  - `[286:416]` per-position gray (`5×26`, preserving duplicate-letter semantics like `SPEED`→`ABIDE` = `00101`)
  - `[416]` `turn / 6.0` (1-indexed turns `1..6`)
  - `[417]` `log1p(remaining_answers) / log1p(2315)`
  - `[418:444]` fraction of remaining valid answers containing each letter `a–z`
- **Candidate features for the scorer (`+158` floats → `602` total):**
  - `130` (`5×26`) letter one-hot per position
  - `26` unique letter presence (`0/1`)
  - `1` `num_unique_letters / 5.0`
  - `1` dynamic letter-coverage score: sum of `state[418:444]` over the candidate's unique letters divided by `5.0`

## Results: 4-Way Comparison (463 Held-Out Target Words)

Evaluated on the exact same held-out split (`np.unique(ans_val)` — zero target-word overlap with training):

| Metric | Pure MLP | MLP + Masking | Candidate Scorer MLP | Baseline (Entropy) |
| --- | ---: | ---: | ---: | ---: |
| **Win rate (≤ 6)** | `112/463` (**24.19%**) | `461/463` (**99.57%**) | `461/463` (**99.57%**) | `461/463` (**99.57%**) |
| **Losses (> 6)** | `351` | `2` | `2` | `2` |
| **Avg guesses (solved only)** | `3.1696` | `3.5748` | `3.7766` | `3.5727` |
| **Max guesses (solved / true)** | `6` *(cap 6)* | `6` *(cap 6)* | `6 / 7` | `6 / 7` |
| Solved in 1 | `0` | `0` | `1` *(`scalp`)* | `0` |
| Solved in 2 | `14` | `22` | `23` | `22` |
| Solved in 3 | `71` | `194` | `144` | `194` |
| Solved in 4 | `22` | `208` | `208` | `209` |
| Solved in 5 | `4` | `32` | `80` | `31` |
| Solved in 6 | `1` | `5` | `5` | `5` |
| Losses (> 6) | `351` | `2` | `2` | `2` |

- **Classifier offline metrics (`mlp_best.pt`, epoch 30):** `val_loss = 0.0185`, `val_acc = 0.9977`, `val_acc_turn2+ = 0.9964` on the `1,298` seen-class val rows (`361 / 1,659` unseen-class rows dropped).
- **Scorer offline metrics (`scorer_best.pt`, epoch 11):** `val_loss = 0.0428`, `val_acc = 0.9883` across all valid remaining answers on `600` val rows.
- **Full-corpus baseline (all 2,315 answers):** `2,309/2,315` (`99.74%`), avg solved `3.5301`, avg all `3.5391`, max `7`, opening guess `tarse` (`H = 5.9467` bits).

## Key ML Takeaways

1. **Why 99.77% offline `val_acc` only produced a 24.19% pure win rate:**
   Because the classifier only has `C = 2,022` output classes (words seen in `y_train`), **`351 / 463`** held-out target words literally do not exist in its output layer. Offline `val_acc` looked near-perfect only because those 361 unseen-class late-turn validation rows were dropped and shared early-turn states after `tarse` appear in both splits. In real gameplay, Pure MLP solved **112/112 (100%)** of the held-out targets it knew and lost **351/351** of the ones it couldn't represent.
2. **Why reformulating to `(state, candidate)` scoring fixed it:**
   Scoring arbitrary `(state, candidate)` pairs makes the solver genuinely **open-vocabulary**. The Candidate Scorer MLP matched the baseline's **461/463 (99.57%)** win rate with **zero hardcoded fallback rules**, while using **4.7× fewer parameters** (`187,393` vs. `878,822`).
3. **Why the scorer trails the baseline by +0.204 avg guesses (`3.7766` vs. `3.5727`):**
   Training was restricted to turns where the teacher guess appeared in `answers.txt`. That excluded all turn-1 states (`tarse` is a non-answer word, so the scorer picked `scalp` on its own) and `48%` of turn-2 states (plus `8%` of turn-3 states) where the entropy teacher chose non-answer probe words from `allowedWords.txt`.

## Training Curves

### Closed-Vocabulary Classifier (`train_mlp.py`)
![Classifier MLP training curves](training_curves.png)

### Open-Vocabulary Candidate Scorer (`train_scorer.py`)
![Candidate Scorer MLP training curves](scorer_curves.png)

## Reproduction

Requires Python with **PyTorch 2.7+ (CUDA 12.8 / `cu128` for Blackwell / RTX 50-series GPUs)**, `numpy`, and `matplotlib`.

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy matplotlib

# 3. Run the pipeline from repo root
python ml/build_table.py          # ~2s  -> ml/patterns.npy + word lists
python ml/benchmark_baseline.py   # ~5s  -> ml/baseline_metrics.json
python ml/generate_dataset.py     # ~5s  -> ml/dataset.npz
python ml/train_mlp.py            # ~27s on RTX 5070 -> ml/mlp_best.pt, ml/training_curves.png
python ml/eval_mlp.py             # ~17s -> 3-way eval report
python ml/train_scorer.py         # ~25s on RTX 5070 -> ml/scorer_best.pt, ml/scorer_curves.png
python ml/eval_scorer.py          # ~23s -> 4-way eval report
```

Large generated artifacts (`ml/*.npy`, `ml/*.npz`, `ml/*.pt`) and `.venv/` are excluded via `.gitignore` and regenerated cleanly by the commands above.
