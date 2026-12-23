"""Precompute the Wordle feedback pattern table for the repo's exact word lists.

Encoding matches formula.cpp:
  - Base-3 integer in 0..242 stored as uint8
  - 0 = gray, 1 = yellow, 2 = green
  - First letter is the most significant digit (81, 27, 9, 3, 1)
  - 22222 (solved) = 242

Outputs (in ml/):
  - patterns.npy        uint8 array of shape (len(guesses), len(answers))
  - guesses.txt         exact row word ordering (sorted union of allowed + answers)
  - answers.txt         exact column word ordering (answerWords.txt order)
  - answer_indices.npy  int32 array mapping each answer col -> row index in guesses.txt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWED = REPO_ROOT / "allowedWords.txt"
DEFAULT_ANSWERS = REPO_ROOT / "answerWords.txt"
OUT_DIR = Path(__file__).resolve().parent

WEIGHTS = np.array([81, 27, 9, 3, 1], dtype=np.uint8)
SOLVED_CODE = 242


def load_words(path: Path) -> list[str]:
    words = path.read_text(encoding="utf-8").split()
    for w in words:
        if len(w) != 5 or not w.isascii() or not w.islower() or not w.isalpha():
            raise ValueError(f"Invalid word {w!r} in {path}")
    return words


def encode_pattern(pattern: str) -> int:
    if len(pattern) != 5 or any(ch not in "012" for ch in pattern):
        raise ValueError(f"Pattern must be 5 digits of 0/1/2, got {pattern!r}")
    code = 0
    for ch in pattern:
        code = code * 3 + (ord(ch) - ord("0"))
    return code


def decode_pattern(code: int) -> str:
    if not (0 <= code <= SOLVED_CODE):
        raise ValueError(f"Pattern code out of range: {code}")
    digits = ["0"] * 5
    for i in range(4, -1, -1):
        digits[i] = str(code % 3)
        code //= 3
    return "".join(digits)


def feedback_code(guess: str, answer: str) -> int:
    """Two-pass reference Wordle feedback matching formula.cpp exactly."""
    result = [0, 0, 0, 0, 0]
    remaining = [0] * 26

    # Pass 1: greens; count non-green answer letters.
    for i in range(5):
        if guess[i] == answer[i]:
            result[i] = 2
        else:
            remaining[ord(answer[i]) - ord("a")] += 1

    # Pass 2: yellows left-to-right using unmatched answer letters.
    for i in range(5):
        if result[i] == 2:
            continue
        idx = ord(guess[i]) - ord("a")
        if remaining[idx] > 0:
            result[i] = 1
            remaining[idx] -= 1

    code = 0
    for d in result:
        code = code * 3 + d
    return code


def words_to_chars(words: list[str]) -> np.ndarray:
    arr = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
    return arr.reshape(len(words), 5) - ord("a")


def compute_patterns(
    guesses: list[str],
    answers: list[str],
    chunk_size: int = 256,
) -> np.ndarray:
    g_chars = words_to_chars(guesses)
    a_chars = words_to_chars(answers)
    n_g, n_a = len(guesses), len(answers)
    table = np.empty((n_g, n_a), dtype=np.uint8)

    for start in range(0, n_g, chunk_size):
        end = min(start + chunk_size, n_g)
        gc = g_chars[start:end]  # (C, 5)

        green = gc[:, None, :] == a_chars[None, :, :]  # (C, A, 5)
        ans_used = green.copy()
        res = np.zeros_like(green, dtype=np.uint8)
        res[green] = 2

        for i in range(5):
            need = ~green[:, :, i]
            gi = gc[:, None, i]
            for j in range(5):
                match = need & (~ans_used[:, :, j]) & (gi == a_chars[None, :, j])
                res[:, :, i][match] = 1
                ans_used[:, :, j] |= match
                need &= ~match

        # Safe in uint8: max dot product is 2 * (81 + 27 + 9 + 3 + 1) = 242 <= 255.
        table[start:end] = (
            res[:, :, 0] * WEIGHTS[0]
            + res[:, :, 1] * WEIGHTS[1]
            + res[:, :, 2] * WEIGHTS[2]
            + res[:, :, 3] * WEIGHTS[3]
            + res[:, :, 4] * WEIGHTS[4]
        )

    return table


def run_sanity_tests(
    guesses: list[str],
    answers: list[str],
    answer_indices: np.ndarray,
    table: np.ndarray,
) -> None:
    cases = [
        # (guess, answer, expected pattern string)
        ("speed", "abide", "00101"),  # only one E in answer; first E yellow, second gray
        ("alley", "llama", "12100"),  # one green L, one yellow L, one yellow A
        ("llama", "alley", "12100"),  # reversed duplicate L/A case
        ("eerie", "crate", "00102"),  # final E green consumes the only E; R is yellow
        ("abbey", "kebab", "11210"),  # B green + B yellow; A and E yellow
        ("floor", "robot", "00121"),  # O green + O yellow; R yellow
        ("sassy", "grass", "11020"),  # S at 3 green, S at 0 yellow, S at 2 gray, A yellow
        ("geese", "eagle", "11002"),  # E green at 4 + E yellow at 1
        ("cigar", "cigar", "22222"),  # exact match
        ("mummy", "myths", "20001"),  # triple M guess vs single M green
        ("robot", "floor", "11020"),  # O at 3 green, O at 1 yellow, R yellow
        ("crane", "slate", "00202"),  # standard non-duplicate check
    ]

    guess_to_idx = {w: i for i, w in enumerate(guesses)}
    answer_to_idx = {w: i for i, w in enumerate(answers)}

    for guess, answer, expected_pat in cases:
        expected = encode_pattern(expected_pat)
        got_ref = feedback_code(guess, answer)
        assert got_ref == expected, (
            f"Ref mismatch for ({guess!r}, {answer!r}): "
            f"got {decode_pattern(got_ref)} ({got_ref}), expected {expected_pat} ({expected})"
        )

        # Check vectorized implementation directly on this pair.
        got_vec = int(compute_patterns([guess], [answer], chunk_size=1)[0, 0])
        assert got_vec == expected, (
            f"Vec mismatch for ({guess!r}, {answer!r}): "
            f"got {decode_pattern(got_vec)} ({got_vec}), expected {expected_pat} ({expected})"
        )

        # Check precomputed table if both words are in the word lists.
        if guess in guess_to_idx and answer in answer_to_idx:
            got_tbl = int(table[guess_to_idx[guess], answer_to_idx[answer]])
            assert got_tbl == expected, (
                f"Table mismatch for ({guess!r}, {answer!r}): "
                f"got {decode_pattern(got_tbl)} ({got_tbl}), expected {expected_pat} ({expected})"
            )

    # Global table invariants.
    assert table.dtype == np.uint8, f"Expected uint8, got {table.dtype}"
    assert table.shape == (len(guesses), len(answers)), f"Unexpected shape {table.shape}"
    assert int(table.min()) >= 0 and int(table.max()) <= SOLVED_CODE

    diag = table[answer_indices, np.arange(len(answers))]
    assert np.all(diag == SOLVED_CODE), "Not all (answer, answer) entries equal 242"
    assert int(np.sum(table == SOLVED_CODE)) == len(answers), "Unexpected duplicate solved entries"

    # Random spot-check against pure-Python reference.
    rng = np.random.default_rng(42)
    sample_g = rng.integers(0, len(guesses), size=5000)
    sample_a = rng.integers(0, len(answers), size=5000)
    for gi, ai in zip(sample_g.tolist(), sample_a.tolist()):
        got = int(table[gi, ai])
        ref = feedback_code(guesses[gi], answers[ai])
        assert got == ref, (
            f"Spot-check mismatch for ({guesses[gi]!r}, {answers[ai]!r}): "
            f"table={got}, ref={ref}"
        )

    print(
        f"Sanity tests passed: {len(cases)} duplicate/edge cases, global invariants, "
        "and 5,000 random pairs matched reference implementation."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wordle feedback pattern table.")
    parser.add_argument("--allowed", type=Path, default=DEFAULT_ALLOWED)
    parser.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()

    allowed = load_words(args.allowed)
    answers = load_words(args.answers)

    # Match main.cpp / simulate.cpp pool construction: sorted unique union.
    guesses = sorted(set(allowed) | set(answers))
    guess_to_idx = {w: i for i, w in enumerate(guesses)}
    answer_indices = np.array([guess_to_idx[w] for w in answers], dtype=np.int32)

    t0 = time.perf_counter()
    table = compute_patterns(guesses, answers, chunk_size=args.chunk_size)
    elapsed = time.perf_counter() - t0
    print(
        f"Computed pattern table {table.shape} ({table.dtype}, "
        f"{table.nbytes / (1024 * 1024):.2f} MiB) in {elapsed:.2f}s."
    )

    run_sanity_tests(guesses, answers, answer_indices, table)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "patterns.npy", table)
    np.save(args.out_dir / "answer_indices.npy", answer_indices)
    (args.out_dir / "guesses.txt").write_text("\n".join(guesses) + "\n", encoding="utf-8")
    (args.out_dir / "answers.txt").write_text("\n".join(answers) + "\n", encoding="utf-8")
    print(f"Saved patterns.npy, answer_indices.npy, guesses.txt, answers.txt to {args.out_dir}")


if __name__ == "__main__":
    main()
