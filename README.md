[README.md](https://github.com/user-attachments/files/36772345/README.md)
# Wordle Solver (C++ & ML)

A fast hard-mode Wordle solver written in **C++17** using Shannon entropy maximization, paired with a **PyTorch** machine learning suite in [`ml/`](ml/README.md) that clones and evaluates the solver's behavior on GPU.

## Repository Structure

```text
.
├── main.cpp              # Interactive hard-mode CLI solver (supports undo/quit)
├── simulate.cpp          # Full benchmark simulator over answerWords.txt
├── formula.hpp / .cpp    # Base-3 feedback encoder, entropy/expected-remaining scorer, tie-breaking
├── loadWords.hpp / .cpp  # Whitespace-delimited word list loader
├── allowedWords.txt      # 14,855 valid guesses (sorted; includes all 2,315 answers)
├── answerWords.txt       # 2,315 target solutions
├── wordle / simulate     # Prebuilt macOS Mach-O binaries (recompile on Windows/Linux)
└── ml/                   # PyTorch behavior-cloning pipeline & experiments (see ml/README.md)
```

## C++ Solver

### How It Works
- **Feedback encoding** ([`formula.cpp`](formula.cpp)): Two-pass Wordle scorer returning a base-3 integer `0..242` (`0` = gray, `1` = yellow, `2` = green, first letter = most significant digit, `242` = `22222` solved). Correctly handles duplicate letters.
- **Guess selection:**
  - If `<= 2` candidates remain, guesses `candidates[0]`.
  - Otherwise picks the guess maximizing Shannon entropy `H = -Σ p log₂ p` across the current pool (`eps = 1e-9`).
  - Tie-breakers prefer remaining candidates over non-candidates, then higher positional letter-frequency match rate.
- **Hard mode:** Both the candidate list and the guess pool are filtered by `feedback(guess, w) == pattern` after each turn.

### Build & Run

Requires a C++17 compiler (no external dependencies).

```powershell
# Windows (PowerShell + g++)
g++ -std=c++17 -O2 main.cpp formula.cpp loadWords.cpp -o wordle.exe
.\wordle.exe

g++ -std=c++17 -O2 simulate.cpp formula.cpp loadWords.cpp -o simulate.exe
.\simulate.exe        # all 2,315 answers (pass a number, e.g. 200, for a quick run)
```

```bash
# macOS / Linux
g++ -std=c++17 -O2 main.cpp formula.cpp loadWords.cpp -o wordle && ./wordle
g++ -std=c++17 -O2 simulate.cpp formula.cpp loadWords.cpp -o simulate && ./simulate
```

Interactive replies use 5 digits of `0`/`1`/`2` (gray/yellow/green), plus `undo` and `quit`.

### Baseline Benchmark (All 2,315 Answers)
- **Opening guess:** `tarse` (`H = 5.9467` bits, `E = 66.0445` expected remaining)
- **Win rate (≤ 6 guesses):** `2,309 / 2,315` (**99.74%**)
- **Average guesses:** `3.5301` (solved games) / `3.5391` (all games)
- **Max guesses:** `7` (`0` hard-mode violations)
- **Distribution:** `1: 0` | `2: 118` | `3: 1,060` | `4: 954` | `5: 143` | `6: 34` | `losses (>6): 6` (`boxer`, `grown`, `hound`, `joker`, `patch`, `willy`)

## ML Behavior-Cloning Experiments ([`ml/`](ml/README.md))

The `ml/` directory reimplements the pattern table in NumPy (verified against `formula.cpp` across all **34,389,325** pairs with **0 mismatches**), generates a leak-free 80/20 split by target word (`seed=42`), and trains two PyTorch models on CUDA:

1. **Closed-vocabulary Classifier (`train_mlp.py`):** `444 → 512 → 256 → 2,022` (`878,822` params)
2. **Open-vocabulary Candidate Scorer (`train_scorer.py`):** `602 → 256 → 128 → 1` (`187,393` params) trained with listwise cross-entropy

### Held-Out Results (463 Unseen Target Words)

| Metric | Pure MLP | MLP + Masking | Candidate Scorer MLP | Baseline (Entropy) |
| --- | ---: | ---: | ---: | ---: |
| **Win rate (≤ 6)** | `112/463` (**24.19%**) | `461/463` (**99.57%**) | `461/463` (**99.57%**) | `461/463` (**99.57%**) |
| **Avg guesses (solved)** | `3.1696` | `3.5748` | `3.7766` | `3.5727` |
| **Losses (> 6)** | `351` | `2` | `2` | `2` |

See [`ml/README.md`](ml/README.md) for full architecture details, training curves, key takeaways, and step-by-step reproduction commands (PyTorch 2.7+ with CUDA 12.8 for Blackwell/RTX 50-series GPUs, `numpy`, and `matplotlib`).
