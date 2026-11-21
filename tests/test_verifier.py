"""Run: python -m tests.test_verifier   (from the repo root)"""
from src.verifier import extract_boxed, extract_gsm8k_reference, reward, is_correct

CASES = [
    # (model_output, reference, dataset, expected)
    ("so she pays \\boxed{46}", "46", "gsm8k", 1.0),
    ("\\boxed{46.0}", "46", "gsm8k", 1.0),
    ("\\boxed{\\$1,234}", "1234", "gsm8k", 1.0),
    ("\\boxed{18 dollars}", "18", "gsm8k", 1.0),
    ("\\boxed{\\text{18}}", "18", "gsm8k", 1.0),
    ("\\boxed{75\\%}", "75", "gsm8k", 1.0),
    ("\\boxed{-3}", "-3", "gsm8k", 1.0),
    ("\\boxed{\\frac{3}{4}}", "0.75", "gsm8k", 1.0),
    ("first \\boxed{5} then actually \\boxed{7}", "7", "gsm8k", 1.0),  # last box wins
    ("\\boxed{47}", "46", "gsm8k", 0.0),
    ("the answer is 46", "46", "gsm8k", 0.0),                         # no box -> 0 reward
    ("\\boxed{46", "46", "gsm8k", 0.0),                               # truncated
    ("\\boxed{abc}", "46", "gsm8k", 0.0),
    ("\\boxed{\\frac{\\sqrt{3}}{2}}", "\\frac{\\sqrt{3}}{2}", "math500", 1.0),
    ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", "math500", 1.0),
    ("\\boxed{(3, 4)}", "(3,4)", "math500", 1.0),
    ("\\boxed{0.5}", "\\frac{1}{2}", "math500", 1.0),
    ("\\boxed{\\frac{1}{3}}", "\\frac{1}{2}", "math500", 0.0),
]


def main():
    assert extract_boxed("a \\boxed{\\frac{1}{2}} b") == "\\frac{1}{2}"
    assert extract_gsm8k_reference("48/2 = 24\n#### 1,072") == "1072"
    assert is_correct("answer: 46", "46", strict=False)
    fails = 0
    for out, ref, ds, exp in CASES:
        got = reward(out, ref, ds)
        if got != exp:
            fails += 1
            print(f"FAIL  {out!r} vs {ref!r} [{ds}] expected {exp} got {got}")
    print(f"{len(CASES) - fails}/{len(CASES)} passed")
    assert fails == 0


if __name__ == "__main__":
    main()
