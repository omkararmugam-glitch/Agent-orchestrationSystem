"""Deterministic grading: no model judges another model here."""
from __future__ import annotations

import re

FINAL = re.compile(r"(?im)^[\s*_>#`]*final answer\s*[*_]*\s*:\s*[*_]*\s*(.+?)\s*$")


def final_line(text: str) -> str:
    """The last 'Final answer: ...' line. No such line counts as no answer, so nothing is guessed from prose."""
    text = (text or "").split("⚠ Reviewer's unresolved concern")[0]
    hits = FINAL.findall(text)
    return hits[-1].strip().strip("*`").strip() if hits else ""


def _number(s: str) -> float | None:
    s = re.sub(r"\\[$,!]|[$,€£\s*`]|\\text\{.*?\}", "", s)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:[a-zA-Z%./]*)", s)
    return float(m.group(1)) if m else None


def _mixed(s: str) -> str:
    """A mixed number ("1 4/5" or "1\\frac{4}{5}") as one fraction; anything else is unchanged."""
    m = re.fullmatch(r"(-?)(\d+)(?:\s+(\d+)\s*/\s*(\d+)|\s*\\[dt]?frac\{(\d+)\}\{(\d+)\})", s)
    if not m:
        return s
    sign, whole, n, d = m[1], int(m[2]), int(m[3] or m[5]), int(m[4] or m[6])
    return f"{sign}\\frac{{{whole * d + n}}}{{{d}}}" if d else s


def _math_equal(gold: str, got: str) -> bool:
    from math_verify import parse, verify

    strip = lambda s: s.strip().strip("$").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "").strip()  # noqa: E731
    g, a = strip(gold), strip(got)
    a = re.sub(r"√\s*\(([^()]*)\)", r"\\sqrt{\1}", a)
    a = re.sub(r"√\s*(\w+)", r"\\sqrt{\1}", a)
    for u, t in (("∞", "\\infty "), ("∪", "\\cup "), ("π", "\\pi "), ("−", "-"), ("±", "\\pm ")):
        a = a.replace(u, t)
    if "," not in g and re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", a):
        a = a.replace(",", "")  # thousands separators
    g, a = _mixed(g), _mixed(a)
    if re.sub(r"\s", "", g) == re.sub(r"\s", "", a):
        return True
    if g.count(",") != a.count(",") and "\\pm" not in g + a and "\\!" not in g and "$" not in g:
        return False  # a list or tuple with a different number of entries (the checker would accept "1" for "1,-2")
    # The parser's own timeouts use signals, which only work on the main thread.
    kw = {"parsing_timeout": None}
    gs = [parse(f"${g}$", **kw), parse(g, **kw)]
    as_ = [parse(f"${a}$", **kw), parse(a, **kw)]
    return any(x and y and verify(x, y, timeout_seconds=None) for x in gs for y in as_)


def grade(question: dict, answer_text: str) -> tuple[bool, str]:
    """(correct, the answer that was read from the reply)."""
    got, gold, kind = final_line(answer_text), question["answer"], question["kind"]
    if not got:
        return False, ""
    if kind == "choice":
        m = re.match(r"\W*(?:option\s*)?\(?([A-Z])\b", got, re.I)
        return bool(m) and m.group(1).upper() == gold.upper(), got
    if kind == "number":
        a, b = _number(got), _number(gold)
        return a is not None and abs(a - b) <= 0.011, got
    if kind == "brackets":
        return re.sub(r"[^\[\](){}<>]", "", got) == gold.replace(" ", ""), got
    if kind == "words":
        return re.findall(r"[^\s,]+", got.lower()) == gold.lower().split(), got
    if kind == "math":
        try:
            return _math_equal(gold, got), got
        except Exception:  # noqa: BLE001  (unparseable answer = wrong)
            return False, got
    return re.sub(r"[^a-z0-9-]", "", got.lower()) == re.sub(r"[^a-z0-9-]", "", gold.lower()), got
