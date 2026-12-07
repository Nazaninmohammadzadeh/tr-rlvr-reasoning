"""Answer extraction and checking — PILOT version.

Answer types:
- number: integers and decimals in Turkish or English notation
  (1.000 / 1,000 = thousand; 3,5 / 3.5 = decimal), suffixes after an
  apostrophe ("15'tir") and units ("15 TL") are ignored.
- set: a set of names or event numbers, checked by exact set match
  (order does not matter). Pilot v2 B-type items.
- choice, yes_no: pilot v1 B-type items (kept so v1 can be re-scored).

Extraction order: last non-empty \\boxed{...} -> line after the last answer
marker ("The answer is", "Cevap:", "####", ...) -> for numbers only, the last
number in the output, and only if the output was NOT cut at the token limit
(the last number of a truncated, usually looping, output is noise).

Before extraction, sentences copied verbatim from the question are removed:
otherwise an output that only repeats the question would often be scored as
correct.

Every scored output falls in exactly one outcome:
correct / wrong / noans_truncated / noans_complete. "wrong" includes explicit
answers that cannot be parsed or name no candidate (e.g. \\boxed{Murat} when
Murat is the father); "noans" means no explicit answer and, for numbers, no
usable last number.
"""

import re

ANSWER_MARKER = re.compile(
    r"(the answer is|final answer|answer\s*:|cevap\s*:|yanıt\s*:|sonuç\s*:|####)",
    re.IGNORECASE,
)
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
INTEGER = re.compile(r"\d+")
YES_NO = {"evet": "evet", "hayır": "hayır", "hayir": "hayır", "yes": "evet", "no": "hayır"}
YES_NO_RE = re.compile(r"\b(evet|hayır|hayir|yes|no)\b", re.IGNORECASE)
OUTCOMES = ("correct", "wrong", "noans_truncated", "noans_complete")


def _boxed_at(text: str, start: int) -> str | None:
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None  # unclosed (e.g. truncated output)


def last_boxed(text: str) -> str | None:
    """Content of the last closed, non-empty \\boxed{...} (nested braces handled).

    Empty boxes are skipped: a model that repeats the instruction
    "put your final answer within \\boxed{}" must not hide its real answer."""
    pos = len(text)
    while (start := text.rfind("\\boxed{", 0, pos)) >= 0:
        content = _boxed_at(text, start)
        if content is not None and content.strip():
            return content
        pos = start
    return None


def answer_span(text: str) -> tuple[str | None, str]:
    """Return (span, method). span is None when nothing explicit was found."""
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed, "boxed"
    markers = list(ANSWER_MARKER.finditer(text))
    if markers:
        rest = text[markers[-1].end():]
        line = rest.strip().split("\n", 1)[0]
        if line.strip():
            return line, "marker"
    return None, "none"


def parse_number(token: str) -> float | None:
    """Parse one number token, treating '.' or ',' as decimal or 3-digit grouping."""
    neg = token.startswith("-")
    t = token.lstrip("-")
    if "." in t and "," in t:
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        thousands = "," if dec == "." else "."
        t = t.replace(thousands, "").replace(dec, ".")
    elif "." in t or "," in t:
        sep = "." if "." in t else ","
        parts = t.split(sep)
        grouped = 1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:])
        if grouped and (len(parts) > 2 or len(parts[1]) == 3):
            t = "".join(parts)  # 1.250 / 1,250 / 1.250.000 -> grouping
        elif len(parts) == 2:
            t = parts[0] + "." + parts[1]  # 3,5 / 3.5 -> decimal
        else:
            return None
    try:
        value = float(t)
    except ValueError:
        return None
    return -value if neg else value


def extract_number(text: str, truncated: bool = False) -> tuple[float | None, str]:
    span, method = answer_span(text)
    if span is None:
        if truncated:
            return None, "none"
        source, method = text, "last_number"
    else:
        source = span
    source = source.replace("{,}", ",")  # LaTeX digit grouping: 1{,}250
    tokens = NUMBER.findall(source)
    if not tokens:
        return None, ("none" if span is None else method)
    return parse_number(tokens[-1]), method


def _name_in(name: str, text: str) -> bool:
    # Case-sensitive (avoids Turkish I/ı casing problems); "Nur'dur" counts as Nur.
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def extract_set(text: str, item: dict) -> tuple[frozenset | None, str]:
    """Set answers come only from \\boxed{} or an answer-marker line (no fallback).

    names: the candidate names (from item["candidates"]) found in the span.
    numbers: every integer in the span (numbers outside the candidates count,
    so they make the answer wrong)."""
    span, method = answer_span(text)
    if span is None:
        return None, "none"
    if item["set_of"] == "numbers":
        found = frozenset(int(x) for x in INTEGER.findall(span))
    elif item["set_of"] == "names":
        found = frozenset(n for n in item["candidates"] if _name_in(n, span))
    else:
        raise ValueError(f"unknown set_of: {item['set_of']}")
    return (found or None), method


def _tail(text: str, n: int = 300) -> str:
    return text[-n:]


def extract_choice(text: str, choices: list[str]) -> tuple[str | None, str]:
    span, method = answer_span(text)
    source = span if span is not None else _tail(text)
    best, best_pos = None, -1
    for c in choices:
        pos = source.rfind(c)
        if pos > best_pos:
            best, best_pos = c, pos
    return best, (method if span is not None else "tail")


def extract_yes_no(text: str) -> tuple[str | None, str]:
    span, method = answer_span(text)
    source = span if span is not None else _tail(text)
    hits = YES_NO_RE.findall(source)
    if not hits:
        return None, method
    return YES_NO[hits[-1].lower()], (method if span is not None else "tail")


_SENTENCE = re.compile(r"[^.?!\n]+[.?!]?")


def strip_echo(text: str, question: str, min_words: int = 3) -> str:
    """Remove verbatim copies of the question's sentences from the output."""
    sentences = {m.group().strip() for m in _SENTENCE.finditer(question)}
    for s in sorted(sentences, key=len, reverse=True):
        if len(s.split()) >= min_words:
            text = text.replace(s, " ")
    return text


def chance(item: dict) -> float:
    """Probability that a uniform random guess is correct.

    number: 0 (unbounded answer space). set: one of the 2^N - 1 non-empty
    subsets of the N candidates, uniformly. choice / yes_no: 1 / #choices."""
    kind = item["answer_type"]
    if kind == "number":
        return 0.0
    if kind == "set":
        return 1.0 / (2 ** len(item["candidates"]) - 1)
    if kind in ("choice", "yes_no"):
        return 1.0 / len(item["choices"])
    raise ValueError(f"unknown answer_type: {kind}")


def outcome(method: str, correct: bool, truncated: bool) -> str:
    if correct:
        return "correct"
    if method != "none":
        return "wrong"
    return "noans_truncated" if truncated else "noans_complete"


def check(item: dict, text: str, question: str | None = None, truncated: bool = False) -> dict:
    """Score one model output against a pilot item.

    question: the question text the model saw; its verbatim copies are ignored.
    truncated: the output hit the token limit (finish_reason == "length")."""
    if question:
        text = strip_echo(text, question)
    kind = item["answer_type"]
    if kind == "number":
        pred, method = extract_number(text, truncated)
        correct = pred is not None and abs(pred - float(item["answer"])) < 1e-6
    elif kind == "set":
        pred, method = extract_set(text, item)
        correct = pred is not None and pred == frozenset(item["answer"])
        pred = sorted(pred) if pred is not None else None  # JSON-friendly
    elif kind == "choice":
        pred, method = extract_choice(text, item["choices"])
        correct = pred == item["answer"]
    elif kind == "yes_no":
        pred, method = extract_yes_no(text)
        correct = pred == item["answer"]
    else:
        raise ValueError(f"unknown answer_type: {kind}")
    return {"pred": pred, "correct": bool(correct), "method": method,
            "outcome": outcome(method, bool(correct), truncated)}
