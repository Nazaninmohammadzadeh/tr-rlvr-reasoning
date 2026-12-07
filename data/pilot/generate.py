"""PILOT ONLY — not used in the paper.

Generates 50 parallel Turkish/English arithmetic word problems (2-4 steps,
roughly GSM8K difficulty) for the Phase 1 pilot.

Turkish grammar notes for the templates:
- Numbers are never followed by a suffix (no "12'den" / "40'tan"): a number
  always precedes a noun ("12 kalem") and suffixes attach to the noun. Suffixes
  after numerals depend on how the number is pronounced, which is easy to get
  wrong for random numbers.
- Names carry hand-written case forms (genitive, dative) for the same reason.
- English versions reuse the same Turkish names and repeat the name instead of
  using he/she, so no gender is introduced (Turkish "o" is gender-neutral).

Versions:
- v2 (default, 2026-12-07): a draw is rejected when its answer also appears
  as a number in the question (v1 had 4/50 such items, e.g. 29 students per
  class -> 29 groups; an output that only echoes numbers could score).
- v1: the first pilot's data, kept so its results can be reproduced.

Usage:
    python data/pilot/generate.py                 # writes data/pilot/arith.jsonl (v2)
    python data/pilot/generate.py --check         # regenerate and compare with the file
    python data/pilot/generate.py --v1 [--check]  # data/pilot/arith_v1.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

# Seed reserved for the pilot. The final dataset (Phase 2) must use a different seed.
PILOT_SEED = 20261207
PER_TEMPLATE = 5
OUT = {"v2": Path(__file__).with_name("arith.jsonl"),
       "v1": Path(__file__).with_name("arith_v1.jsonl")}

# name -> (genitive, dative)
NAMES = {
    "Ayşe": ("Ayşe'nin", "Ayşe'ye"),
    "Ali": ("Ali'nin", "Ali'ye"),
    "Mehmet": ("Mehmet'in", "Mehmet'e"),
    "Zeynep": ("Zeynep'in", "Zeynep'e"),
    "Elif": ("Elif'in", "Elif'e"),
    "Can": ("Can'ın", "Can'a"),
    "Emre": ("Emre'nin", "Emre'ye"),
    "Burak": ("Burak'ın", "Burak'a"),
    "Selin": ("Selin'in", "Selin'e"),
    "Murat": ("Murat'ın", "Murat'a"),
}


def pick_name(rng):
    n = rng.choice(sorted(NAMES))
    gen, dat = NAMES[n]
    return {"n": n, "gen": gen, "dat": dat}


# Each template: rng -> (params, answer) or None to resample.
def t_pencils(rng):
    p = pick_name(rng) | {"b": rng.randint(3, 9), "c": rng.randint(8, 24)}
    p["d"] = rng.randint(5, p["b"] * p["c"] - 5)
    return p, p["b"] * p["c"] - p["d"]


def t_shopping(rng):
    p = pick_name(rng) | {"n1": rng.randint(2, 6), "p1": rng.randint(15, 60),
                          "n2": rng.randint(2, 8), "p2": rng.randint(5, 25),
                          "bill": rng.choice([200, 500])}
    total = p["n1"] * p["p1"] + p["n2"] * p["p2"]
    if total >= p["bill"]:
        return None
    return p, p["bill"] - total


def t_book(rng):
    p = pick_name(rng) | {"r": rng.randint(15, 40), "k": rng.choice([2, 3])}
    p["P"] = rng.randint(p["r"] * (1 + p["k"]) + 20, 400)
    p["k_en"] = {2: "twice", 3: "three times"}[p["k"]]
    p["k_tr"] = {2: "iki", 3: "üç"}[p["k"]]
    return p, p["P"] - p["r"] - p["k"] * p["r"]


def t_orchard(rng):
    p = {"r": rng.randint(4, 12), "t": rng.randint(6, 15), "k": rng.randint(5, 20)}
    return p, p["r"] * p["t"] * p["k"]


def t_savings(rng):
    p = pick_name(rng) | {"s": rng.randint(15, 60), "w": rng.randint(4, 12), "g": rng.randint(20, 100)}
    p["x"] = rng.randint(20, p["s"] * p["w"] - 10)
    return p, p["s"] * p["w"] - p["x"] + p["g"]


def t_groups(rng):
    p = {"c": rng.randint(3, 8), "s": rng.randint(18, 32), "g": rng.choice([3, 4, 5, 6])}
    if (p["c"] * p["s"]) % p["g"]:
        return None
    return p, p["c"] * p["s"] // p["g"]


def t_cookies(rng):
    p = pick_name(rng) | {"b": rng.randint(2, 5), "c": rng.randint(12, 24), "k": rng.choice([4, 5, 6])}
    total = p["b"] * p["c"]
    options = [e for e in range(3, total // 2) if (total - e) % p["k"] == 0]
    p["e"] = rng.choice(options)
    return p, (total - p["e"]) // p["k"]


def t_bus(rng):
    p = {"p0": rng.randint(20, 45)}
    p["o1"] = rng.randint(3, p["p0"] - 5)
    p["i1"] = rng.randint(2, 15)
    after1 = p["p0"] - p["o1"] + p["i1"]
    p["o2"] = rng.randint(2, after1 - 2)
    p["i2"] = rng.randint(2, 15)
    return p, after1 - p["o2"] + p["i2"]


def t_wages(rng):
    p = pick_name(rng) | {"h": rng.randint(4, 9), "d": rng.randint(3, 7), "r": rng.randint(40, 120)}
    p["x"] = rng.randint(100, p["h"] * p["d"] * p["r"] - 100)
    return p, p["h"] * p["d"] * p["r"] - p["x"]


def t_fence(rng):
    p = {"L": rng.randint(8, 30), "c": rng.randint(10, 40), "x": rng.randint(20, 100)}
    p["W"] = rng.randint(5, p["L"] - 1)
    return p, 2 * (p["L"] + p["W"]) * p["c"] - p["x"]


TEMPLATES = [
    {
        "id": "pencils", "steps": 2, "make": t_pencils,
        "en": "{n} has {b} boxes, and each box contains {c} pencils. {n} gives {d} of the pencils to friends. How many pencils does {n} have left?",
        "tr": "{gen}, her birinde {c} kalem bulunan {b} kutusu var. {n} kalemlerden {d} tanesini arkadaşlarına veriyor. {gen} kaç kalemi kalır?",
    },
    {
        "id": "shopping", "steps": 4, "make": t_shopping,
        "en": "{n} buys {n1} notebooks for {p1} lira each and {n2} pens for {p2} lira each. {n} gives the cashier a {bill} lira banknote. How many lira of change does {n} get?",
        "tr": "{n}, tanesi {p1} lira olan defterlerden {n1} tane ve tanesi {p2} lira olan kalemlerden {n2} tane alıyor. {n} kasiyere {bill} liralık bir banknot veriyor. {n} kaç lira para üstü alır?",
    },
    {
        "id": "book", "steps": 3, "make": t_book,
        "en": "A book has {P} pages. {n} reads {r} pages on Monday and {k_en} as many pages on Tuesday. How many pages does {n} still have to read to finish the book?",
        "tr": "Bir kitap {P} sayfadır. {n} pazartesi günü {r} sayfa, salı günü ise bunun {k_tr} katı kadar sayfa okuyor. {gen} kitabı bitirmek için okuması gereken kaç sayfa kalır?",
    },
    {
        "id": "orchard", "steps": 2, "make": t_orchard,
        "en": "A farmer has {r} rows of apple trees with {t} trees in each row. Each tree gives {k} kilograms of apples. How many kilograms of apples does the farmer harvest in total?",
        "tr": "Bir çiftçinin, her sırasında {t} ağaç bulunan {r} sıra elma ağacı var. Her ağaçtan {k} kilogram elma toplanıyor. Çiftçi toplam kaç kilogram elma toplar?",
    },
    {
        "id": "savings", "steps": 3, "make": t_savings,
        "en": "{n} saves {s} lira every week. After {w} weeks, {n} spends {x} lira of the savings on a gift. Then {n}'s grandmother gives {n} {g} lira. How many lira does {n} have now?",
        "tr": "{n} her hafta {s} lira biriktiriyor. {w} hafta sonra biriktirdiği paranın {x} lirasıyla bir hediye alıyor. Ardından büyükannesi {dat} {g} lira veriyor. {gen} şimdi kaç lirası var?",
    },
    {
        "id": "groups", "steps": 2, "make": t_groups,
        "en": "A school has {c} classes with {s} students in each class. All the students are divided into groups of {g}. How many groups are there?",
        "tr": "Bir okulda her birinde {s} öğrenci bulunan {c} sınıf var. Bütün öğrenciler {g} kişilik gruplara ayrılıyor. Kaç grup oluşur?",
    },
    {
        "id": "cookies", "steps": 3, "make": t_cookies,
        "en": "{n} bakes {b} trays of cookies with {c} cookies on each tray. The family eats {e} of the cookies. {n} packs the remaining cookies into bags of {k}. How many bags does {n} fill?",
        "tr": "{n}, her tepside {c} kurabiye olacak şekilde {b} tepsi kurabiye pişiriyor. Ailesi kurabiyelerden {e} tanesini yiyor. {n} kalan kurabiyeleri her pakete {k} tane koyarak paketliyor. {n} kaç paket doldurur?",
    },
    {
        "id": "bus", "steps": 4, "make": t_bus,
        "en": "A bus leaves the terminal with {p0} passengers. At the first stop, {o1} passengers get off and {i1} passengers get on. At the second stop, {o2} passengers get off and {i2} passengers get on. How many passengers are on the bus now?",
        "tr": "Bir otobüs terminalden {p0} yolcuyla hareket ediyor. İlk durakta {o1} yolcu iniyor, {i1} yolcu biniyor. İkinci durakta {o2} yolcu iniyor, {i2} yolcu biniyor. Otobüste şimdi kaç yolcu var?",
    },
    {
        "id": "wages", "steps": 3, "make": t_wages,
        "en": "{n} works {h} hours a day for {d} days and earns {r} lira per hour. Then {n} pays {x} lira of the earnings for rent. How many lira does {n} have left?",
        "tr": "{n} {d} gün boyunca günde {h} saat çalışıyor ve saatte {r} lira kazanıyor. Ardından kazancının {x} lirasını kiraya ödüyor. {gen} elinde kaç lira kalır?",
    },
    {
        "id": "fence", "steps": 4, "make": t_fence,
        "en": "A rectangular garden is {L} meters long and {W} meters wide. A fence will be built around the whole garden. The fence costs {c} lira per meter, and the seller gives a discount of {x} lira on the total price. How many lira are paid for the fence?",
        "tr": "Uzunluğu {L} metre, genişliği {W} metre olan dikdörtgen bir bahçenin çevresine çit yapılacak. Çitin metresi {c} lira ve satıcı toplam fiyattan {x} lira indirim yapıyor. Çit için kaç lira ödenir?",
    },
]


def answer_in_question(question: str, answer: int) -> bool:
    return answer in {int(x) for x in re.findall(r"\d+", question)}


def generate(seed: int = PILOT_SEED, version: str = "v2") -> list[dict]:
    rng = random.Random(seed)
    items = []
    for t in TEMPLATES:
        seen = set()
        while len(seen) < PER_TEMPLATE:
            made = t["make"](rng)
            if made is None:
                continue
            params, answer = made
            q_en, q_tr = t["en"].format(**params), t["tr"].format(**params)
            if q_en in seen:
                continue
            if version == "v2" and answer_in_question(q_en, answer):
                continue
            assert isinstance(answer, int) and answer > 0, (t["id"], params, answer)
            assert "{" not in q_en + q_tr, (t["id"], q_en, q_tr)
            seen.add(q_en)
            items.append({
                "id": f"pilot-a-{len(items) + 1:03d}",
                "set": "arith",
                "template": t["id"],
                "steps": t["steps"],
                "question_en": q_en,
                "question_tr": q_tr,
                "answer": answer,
                "answer_type": "number",
            })
    return items


def to_jsonl(items: list[dict]) -> str:
    return "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify the file matches a fresh generation")
    parser.add_argument("--v1", action="store_true", help="first pilot's data (answer may appear in the question)")
    args = parser.parse_args()
    version = "v1" if args.v1 else "v2"
    out = OUT[version]
    text = to_jsonl(generate(version=version))
    if args.check:
        same = out.read_text(encoding="utf-8") == text
        print(f"{out.name} matches generator ({version}):", same)
        raise SystemExit(0 if same else 1)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({text.count(chr(10))} items, seed {PILOT_SEED}, {version})")


if __name__ == "__main__":
    main()
