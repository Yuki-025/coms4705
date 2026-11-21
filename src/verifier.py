"""Answer checking for GSM8K and MATH-500.

Shared interface (used by GRPO reward and by evaluation):

    reward(model_output: str, reference: str, dataset: str = "gsm8k") -> float   # 1.0 or 0.0

GSM8K: our own implementation (numeric comparison of the last \\boxed{...}).
MATH-500: uses HuggingFace `math-verify` (https://github.com/huggingface/Math-Verify),
with a simple string-normalisation fallback if the library is not installed.
Cite math-verify in the milestone since it is not our code.
"""
from __future__ import annotations

import re
from fractions import Fraction

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    """Return the content of the LAST \\boxed{...} (or \\fbox{...}) in text, handling nested braces."""
    if text is None:
        return None
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    i = starts[-1]
    depth = 1
    j = i
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    if depth != 0:
        return None  # unbalanced, e.g. generation was cut off
    return text[i:j - 1].strip()


def extract_gsm8k_reference(solution: str) -> str:
    """GSM8K gold answers come after '####'."""
    return solution.split("####")[-1].strip().replace(",", "")


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*(?:/\d+)?|-?\.\d+")


def _last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text or "")
    return nums[-1] if nums else None


# ---------------------------------------------------------------------------
# GSM8K: numeric comparison
# ---------------------------------------------------------------------------

def _to_number(s: str) -> Fraction | None:
    """Parse things like '1,234', '$18', '18.00', '75%', '\\frac{3}{4}', '3/4', '\\$5' into a Fraction."""
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^}]*)\}", r" \1 ", s)  # unit words stripped below
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\!", "").replace("~", "")
    s = re.sub(r"\\[dt]?frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    s = s.strip().rstrip(".")
    # drop trailing unit words: "18 dollars", "5 apples"
    m = re.match(r"^\(?(-?[\d.]+)\)?\s*(?:/\s*\(?(-?[\d.]+)\)?)?\s*[A-Za-z ]*$", s)
    if not m:
        return None
    try:
        num = Fraction(m.group(1))
        if m.group(2) is not None:
            den = Fraction(m.group(2))
            if den == 0:
                return None
            num = num / den
        return num
    except (ValueError, ZeroDivisionError):
        return None


def gsm8k_correct(pred: str | None, reference: str) -> bool:
    p, r = _to_number(pred), _to_number(reference)
    if p is None or r is None:
        return False
    return abs(float(p) - float(r)) <= 1e-6 * max(1.0, abs(float(r)))


# ---------------------------------------------------------------------------
# MATH-500: math-verify with fallback
# ---------------------------------------------------------------------------

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
    _HAS_MATH_VERIFY = True
except ImportError:  # pragma: no cover
    _HAS_MATH_VERIFY = False


def _normalize_latex(s: str) -> str:
    s = s.strip().strip("$")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|displaystyle|,|!|;|quad)", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace(" ", "").rstrip(".")
    return s


def math_correct(pred: str | None, reference: str) -> bool:
    if pred is None:
        return False
    if _HAS_MATH_VERIFY:
        try:
            gold = _mv_parse("$" + reference + "$")
            ans = _mv_parse("$" + pred + "$")
            if _mv_verify(gold, ans):
                return True
        except Exception:
            pass
    if _normalize_latex(pred) == _normalize_latex(reference):
        return True
    p, r = _to_number(pred), _to_number(reference)
    return p is not None and r is not None and p == r


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def extract_answer(model_output: str, strict: bool = True) -> str | None:
    """Final answer from a model response. strict=True requires \\boxed{}; else falls back to the last number."""
    ans = extract_boxed(model_output)
    if ans is None and not strict:
        ans = _last_number(model_output)
    return ans


def is_correct(model_output: str, reference: str, dataset: str = "gsm8k", strict: bool = True) -> bool:
    pred = extract_answer(model_output, strict=strict)
    if dataset == "gsm8k":
        return gsm8k_correct(pred, reference)
    if dataset in ("math", "math500"):
        return math_correct(pred, reference)
    raise ValueError(f"unknown dataset {dataset!r}")


def reward(model_output: str, reference: str, dataset: str = "gsm8k") -> float:
    """Outcome reward for GRPO: 1.0 if the boxed answer is correct, else 0.0."""
    return 1.0 if is_correct(model_output, reference, dataset, strict=True) else 0.0
