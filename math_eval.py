"""Answer extraction and math-equivalence checking for MATH-500.

Kept deliberately small: pull the last \\boxed{...}, normalize common LaTeX
variations, then compare as string and (if possible) as a number.
"""

import re
from fractions import Fraction


def last_boxed(text: str):
    """Return the content of the LAST \\boxed{...} / \\fbox{...} in text."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        # fallback: "the answer is X"
        m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n\.\$]+)", text, re.I)
        return m[-1].strip() if m else None

    # \boxed 42  (no braces)
    brace = text.find("{", idx)
    if brace < 0:
        tail = text[idx:].split(None, 1)
        return tail[1].split()[0] if len(tail) > 1 else None

    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i].strip()
    return text[brace + 1:].strip()  # unbalanced (truncated generation)


_REPLACEMENTS = [
    ("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
    ("\\ ", " "), ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""),
    ("^{\\circ}", ""), ("^\\circ", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
    ("\\cdot", "*"), ("\\text{ }", " "), ("dfrac", "frac"),
]


def normalize(ans) -> str:
    if ans is None:
        return ""
    s = str(ans).strip()
    s = re.sub(r"\\(?:text|mbox|mathrm|textbf)\{([^{}]*)\}", r"\1", s)
    for a, b in _REPLACEMENTS:
        s = s.replace(a, b)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\frac(\d)(\d)", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\sqrt", "sqrt")
    s = s.rstrip(".").strip()
    s = s.replace(" ", "").replace("\\", "").replace("{", "").replace("}", "")
    s = re.sub(r"^(x|y|z|n|k)=", "", s)          # "x=5" -> "5"
    s = re.sub(r"(\d),(\d\d\d)", r"\1\2", s)      # 1,000 -> 1000
    return s.lower()


_ARITH = re.compile(r"^[0-9+\-*/().\s]+$")


def _as_number(s: str):
    """Numeric value of simple expressions: 0.5, 3/4, (1)/(2), sqrt(9), 2^3."""
    try:
        return float(Fraction(s))
    except Exception:
        pass
    t = s.replace("^", "**")
    t = re.sub(r"sqrt\(([^()]+)\)", r"((\1)**0.5)", t)
    t = re.sub(r"sqrt([0-9.]+)", r"((\1)**0.5)", t)
    if not _ARITH.fullmatch(t.replace("**", "")):
        return None
    try:
        return float(eval(t, {"_builtins_": {}}, {}))  # charset-restricted above
    except Exception:
        return None


def is_equiv(pred, gold) -> bool:
    p, g = normalize(pred), normalize(gold)
    if p == "" or g == "":
        return False
    if p == g:
        return True
    pn, gn = _as_number(p), _as_number(g)
    if pn is not None and gn is not None:
        return abs(pn - gn) < 1e-6
    return False


def grade(answer_text: str, gold: str):
    """Return (predicted_answer_or_None, is_correct)."""
    pred = last_boxed(answer_text)
    return pred, is_equiv(pred, gold)
