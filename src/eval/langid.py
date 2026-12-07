"""Turkish/English share of a reasoning text (word level).

Uses lingua (restricted to TR + EN) on each line, splitting mixed lines into
single-language spans and counting words per span. Math, LaTeX commands and
digits are removed first. Approximate: span borders inside code-switched
sentences can be off by a word or two, and words copied from the question
(names, nouns) count as Turkish.
"""

import re
from functools import lru_cache

from lingua import Language, LanguageDetectorBuilder

_LATEX_CMD = re.compile(r"\\[a-zA-Z]+")
_NON_TEXT = re.compile(r"[^\w\s'’.,!?;:]|\d|_")


@lru_cache(maxsize=1)
def _detector():
    return LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.TURKISH).build()


def clean(text: str) -> str:
    return _NON_TEXT.sub(" ", _LATEX_CMD.sub(" ", text))


def word_counts(text: str) -> dict[str, int]:
    counts = {"tr": 0, "en": 0}
    for line in clean(text).splitlines():
        if not re.search(r"[^\W\d_]{2,}", line):
            continue
        for r in _detector().detect_multiple_languages_of(line):
            key = "tr" if r.language == Language.TURKISH else "en"
            counts[key] += r.word_count
    return counts
