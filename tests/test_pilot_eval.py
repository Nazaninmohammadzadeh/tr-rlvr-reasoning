"""Tests for the pilot evaluation helpers (src/eval). Run: python -m pytest tests -q"""

import math

import pytest

from src.eval.answer_check import OUTCOMES, chance, check, extract_number, last_boxed, parse_number
from src.eval.langid import word_counts
from src.eval.passk import pass_at_k
from src.eval.prompts import build_prompt, stop_sequences


# --- numbers ---------------------------------------------------------------
@pytest.mark.parametrize("token, value", [
    ("29", 29), ("-7", -7),
    ("1.250", 1250), ("1,250", 1250), ("1.250.000", 1250000), ("1,250,000", 1250000),
    ("3,5", 3.5), ("3.5", 3.5), ("12,75", 12.75),
    ("1.234,5", 1234.5), ("1,234.5", 1234.5), ("1250.00", 1250),
])
def test_parse_number(token, value):
    assert parse_number(token) == pytest.approx(value)


@pytest.mark.parametrize("text, value, method", [
    ("so 36 - 7 = 29. Therefore \\boxed{29}.", 29, "boxed"),
    ("The total is \\boxed{1{,}250} lira.", 1250, "boxed"),
    ("36 - 7 = 29\nThe answer is: 29", 29, "marker"),
    ("100 - 20 = 80\n#### 80", 80, "marker"),
    ("Toplam 1.250 lira eder.\nCevap: 1.250 TL", 1250, "marker"),
    ("Ali has 36 pencils, gives 7, so 29 remain.", 29, "last_number"),
    ("no number here", None, "none"),
])
def test_extract_number(text, value, method):
    got, how = extract_number(text)
    assert how == method
    assert got == (None if value is None else pytest.approx(value))


def test_last_boxed_nested_and_unclosed():
    assert last_boxed("\\boxed{1} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert last_boxed("cut off \\boxed{12") is None


def test_last_boxed_skips_empty_and_unclosed():
    # an echoed instruction "... within \boxed{}." must not hide the answer
    assert last_boxed("So \\boxed{15}. Put your final answer within \\boxed{}.") == "15"
    assert last_boxed("Son cevabını \\boxed{ } içine yaz.") is None
    assert last_boxed("\\boxed{7} and then cut off \\boxed{12") == "7"


# --- Turkish number formats (CLAUDE.md: the checker normalizes them) -------
@pytest.mark.parametrize("text, value, method", [
    ("Ali'nin kalan kalem sayısı 15'tir.", 15, "last_number"),
    ("Cevap: 15'tir.", 15, "marker"),
    ("Ayşe kasiyere ödedikten sonra 15 TL para üstü alır.", 15, "last_number"),
    ("Cevap: 15 TL", 15, "marker"),
    ("Her pakette 3,5 kilogram elma var.", 3.5, "last_number"),
    ("Cevap: 3,5'tir", 3.5, "marker"),
    ("Toplam 1.000 lira ödenir.", 1000, "last_number"),
    ("Cevap: 1.000'dir.", 1000, "marker"),
    ("Cevap: 15", 15, "marker"),
    ("Cevap:\n15", 15, "marker"),
    ("Sonuç: 1.250,5 lira", 1250.5, "marker"),
    ("Yani \\boxed{15 \\text{ TL}} olur.", 15, "boxed"),
    ("Yani \\boxed{1.000} lira.", 1000, "boxed"),
])
def test_turkish_number_formats(text, value, method):
    got, how = extract_number(text)
    assert how == method
    assert got == pytest.approx(value)


def test_truncated_output_has_no_last_number_fallback():
    looping = "75 + 5 = 80\nHarfler yazmamak zorunda değiliz.\n" * 3
    assert extract_number(looping, truncated=False) == (pytest.approx(80), "last_number")
    assert extract_number(looping, truncated=True) == (None, "none")
    # an explicit answer before the cut still counts
    assert extract_number("\\boxed{80} sonra döngü 1 2 3", truncated=True) == (pytest.approx(80), "boxed")


NUM = {"answer_type": "number", "answer": 15}


def test_outcomes_are_disjoint():
    cases = {
        "correct": check(NUM, "Cevap: 15", truncated=False),
        "wrong": check(NUM, "Cevap: 16", truncated=True),
        "noans_truncated": check(NUM, "bir iki 15 üç", truncated=True),
        "noans_complete": check(NUM, "hiç sayı yok", truncated=False),
    }
    # an explicit but unusable answer is a wrong answer, not "no answer"
    assert check(NUM, "Cevap: bilmiyorum")["outcome"] == "wrong"
    assert check(KIN_SET, "\\boxed{Murat}")["outcome"] == "wrong"
    for name, res in cases.items():
        assert res["outcome"] == name
    assert set(cases) == set(OUTCOMES)


# --- set answers (pilot v2 B type) ---------------------------------------
KIN_SET = {"answer_type": "set", "set_of": "names", "answer": ["Elif", "Nur"],
           "candidates": ["Nur", "Elif", "Kemal", "Sinan", "Zeynep", "Derya", "Hasan"]}
EVI_SET = {"answer_type": "set", "set_of": "numbers", "answer": [1, 3, 5],
           "candidates": [1, 2, 3, 4, 5]}


def test_set_names():
    assert check(KIN_SET, "Teyzeleri annesinin kız kardeşleridir: \\boxed{Elif, Nur}")["correct"]
    assert check(KIN_SET, "\\boxed{\\text{Nur ve Elif}}")["correct"]  # order does not matter
    assert check(KIN_SET, "Cevap: Elif ve Nur'dur.")["correct"]  # suffix after apostrophe
    assert not check(KIN_SET, "\\boxed{Elif}")["correct"]  # subset is wrong
    assert not check(KIN_SET, "\\boxed{Elif, Nur, Zeynep}")["correct"]  # superset is wrong
    # no box and no marker: no answer (no fallback for sets)
    res = check(KIN_SET, "Annesinin kız kardeşleri Elif ve Nur.")
    assert res["pred"] is None and res["outcome"] == "noans_complete"


def test_set_numbers():
    assert check(EVI_SET, "-dı ile anlatılanlar görülmüştür. \\boxed{1, 3, 5}")["correct"]
    assert check(EVI_SET, "Cevap: 5, 3 ve 1")["correct"]
    assert not check(EVI_SET, "\\boxed{1, 3}")["correct"]
    assert not check(EVI_SET, "\\boxed{1, 3, 5, 7}")["correct"]  # out-of-range number counts
    assert check(EVI_SET, "\\boxed{2, 4}")["pred"] == [2, 4]


def test_chance():
    assert chance(NUM) == 0.0
    assert chance(KIN_SET) == pytest.approx(1 / 127)  # 7 candidates
    assert chance(EVI_SET) == pytest.approx(1 / 31)   # 5 events


# --- choices and yes/no ----------------------------------------------------
KIN = {"answer_type": "choice", "answer": "Elif", "choices": ["Zeynep", "Elif"]}
EVI = {"answer_type": "yes_no", "answer": "hayır", "choices": ["evet", "hayır"]}


def test_choice():
    assert check(KIN, "Babasının kız kardeşi Zeynep halasıdır. Teyzesi ise Elif'tir.")["correct"]
    assert check(KIN, "So the aunt is \\boxed{Elif}.")["correct"]
    assert not check(KIN, "Mehmet'in teyzesi Elif değil, Zeynep.")["correct"]


KIN_Q = "Mehmet'in babasının kız kardeşinin adı Zeynep, annesinin kız kardeşinin adı Elif. Mehmet'in teyzesinin adı nedir?"
EVI_Q = 'Zeynep şöyle diyor: "Kardeşim dün gece pastanın hepsini yemiş." Zeynep anlattığı olayı kendi gözüyle gördü mü? Evet ya da hayır diye cevap ver.'


def test_question_echo_is_not_an_answer():
    # Only repeating the question must not score, even though the gold answer
    # is the last name / last yes-no word in the question.
    assert check(KIN, "Bir şey düşünelim.\n" + KIN_Q, question=KIN_Q)["pred"] is None
    assert check(EVI, EVI_Q + "\n" + EVI_Q, question=EVI_Q)["pred"] is None
    # An echo followed by a real answer still scores.
    assert check(KIN, KIN_Q + "\nAnnesinin kız kardeşi teyzedir, yani Elif.", question=KIN_Q)["correct"]
    assert check(EVI, EVI_Q + "\n-mış eki duyduğunu gösterir. Cevap: Hayır.", question=EVI_Q)["correct"]


def test_yes_no():
    assert check(EVI, "-mış eki duyulan geçmiş zamanı gösterir. Cevap: Hayır.")["correct"]
    assert check(EVI, "The suffix shows hearsay, so the answer is no.")["correct"]
    assert not check(EVI, "Evet, gördü.")["correct"]
    assert check(EVI, "I do not know")["pred"] is None  # "not" / "know" are not "no"


# --- pass@k ----------------------------------------------------------------
def test_pass_at_k():
    assert pass_at_k(16, 0, 1) == 0.0
    assert pass_at_k(16, 4, 1) == pytest.approx(4 / 16)
    assert pass_at_k(16, 1, 16) == 1.0
    assert pass_at_k(16, 0, 16) == 0.0
    # matches the closed form 1 - C(n-c,k)/C(n,k)
    assert pass_at_k(16, 3, 4) == pytest.approx(1 - math.comb(13, 4) / math.comb(16, 4))
    with pytest.raises(ValueError):
        pass_at_k(16, 17, 1)


# --- prompts ---------------------------------------------------------------
def test_prompts():
    assert build_prompt("abel", "en", "Q?") == "Question:\nQ?\nAnswer:\nLet's think step by step.\n"
    assert build_prompt("abel", "tr", "S?") == "Soru:\nS?\nCevap:\nAdım adım düşünelim.\n"
    # braces in the question must survive (no str.format)
    assert "{x}" in build_prompt("qwen-boxed", "en", "{x}")
    assert "\\boxed{}" in build_prompt("qwen-boxed", "tr", "S?")
    assert stop_sequences("abel") == ["\nQuestion:", "\nSoru:"]
    # pilot v2: final-answer line between the question and "Answer:"
    assert build_prompt("abel-boxed", "en", "Q?") == (
        "Question:\nQ?\nPut your final answer within \\boxed{}.\nAnswer:\nLet's think step by step.\n")
    assert build_prompt("abel-boxed", "tr", "S?") == (
        "Soru:\nS?\nSon cevabını \\boxed{} içine yaz.\nCevap:\nAdım adım düşünelim.\n")
    assert stop_sequences("abel-boxed") == ["\nQuestion:", "\nSoru:"]


# --- language share --------------------------------------------------------
def test_word_counts():
    en = word_counts("We know that Ali has a total of 36 pencils, so he has 29 left.")
    tr = word_counts("Ali'nin toplam 36 kalemi var, arkadaşlarına 7 tanesini veriyor.")
    assert en["en"] > 0 and en["tr"] == 0
    assert tr["tr"] > 0 and tr["en"] == 0
    assert word_counts("36 - 7 = 29") == {"tr": 0, "en": 0}
