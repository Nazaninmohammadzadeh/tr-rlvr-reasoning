"""Phase 1 pilot — scoring and summary. PILOT ONLY, not used in the paper.

Reads samples_<member>.jsonl + timing_<member>.json (+ optional log_<member>.txt
with vLLM's memory lines) from the run directory, scores every sample, and
writes samples_scored.jsonl.gz, summary.json, summary.md and passk_curves.png.

Reporting rules (decision 2026-12-07):
- Every sample is in exactly one outcome: correct / wrong / noans_truncated /
  noans_complete (src/eval/answer_check.py).
- pass@k curves only over items whose random-guess chance is below
  `chance_threshold` (arithmetic: chance 0; set answers: 1 / (2^N - 1)).
- Other items: mean accuracy over the n samples and the chance-corrected score
  (acc - chance) / (1 - chance), averaged over items.

Usage:
    python -m src.eval.summarize_pilot --config configs/pilot_v2.yaml --pair qwen2.5-0.5b [--dir DIR]
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.eval.answer_check import OUTCOMES, chance, check
from src.eval.langid import word_counts
from src.eval.passk import pass_at_k
from src.eval.run_pilot import ROOT, load_config, read_jsonl

MEMBERS = ["base", "rl"]
VLLM_MEM = re.compile(r"Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\), "
                      r"([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory")
VLLM_KV = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
OUTCOME_TR = {"correct": "doğru", "wrong": "yanlış cevap",
              "noans_truncated": "cevapsız, kesilmiş", "noans_complete": "cevapsız, kesilmemiş"}


def vllm_memory(log: Path) -> dict | None:
    if not log.exists():
        return None
    text = log.read_text(encoding="utf-8", errors="replace")
    m, kv = VLLM_MEM.search(text), VLLM_KV.search(text)
    if not m:
        return None
    weights, act, graphs = (float(x) for x in m.groups())
    return {"weights_plus_non_torch_gib": weights, "peak_activation_gib": act, "cuda_graph_gib": graphs,
            "needed_without_kv_cache_gib": round(weights + act + graphs, 2),
            "kv_cache_tokens": int(kv.group(1).replace(",", "")) if kv else None}


def stop_kind(row: dict) -> str:
    if row["finish_reason"] == "length":
        return "length"
    reason = row.get("stop_reason", "missing")  # pilot v1 did not record it
    if reason is None:
        return "eos"
    # vLLM reports the end-of-text token from generation_config as a stop token id
    return reason if isinstance(reason, str) else f"eos({reason})"


def per_item(rows: list[dict]) -> dict[str, dict]:
    items = defaultdict(lambda: {"n": 0, "c": 0, "chance": 0.0})
    for r in rows:
        it = items[r["item_id"]]
        it["n"] += 1
        it["c"] += r["correct"]
        it["chance"] = r["chance"]
    return items


def passk_curve(items: dict, ks) -> dict[int, float]:
    return {k: sum(pass_at_k(v["n"], v["c"], k) for v in items.values()) / len(items) for k in ks}


def aggregate(rows: list[dict], ks: list[int], threshold: float) -> dict:
    items = per_item(rows)
    n = min(v["n"] for v in items.values())
    low = {i: v for i, v in items.items() if v["chance"] < threshold}
    high = {i: v for i, v in items.items() if v["chance"] >= threshold}
    out = {"questions": len(items), "samples": len(rows), "n_per_question": n,
           "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
           "outcomes": {o: round(sum(r["outcome"] == o for r in rows) / len(rows), 4) for o in OUTCOMES}}
    if low:
        out["low_chance"] = {"questions": len(low),
                             **{f"pass@{k}": round(v, 4) for k, v in passk_curve(low, [k for k in ks if k <= n]).items()}}
    if high:
        acc = {i: v["c"] / v["n"] for i, v in high.items()}
        out["high_chance"] = {
            "questions": len(high),
            "accuracy": round(sum(acc.values()) / len(high), 4),
            "chance": round(sum(v["chance"] for v in high.values()) / len(high), 4),
            "chance_corrected": round(sum((acc[i] - v["chance"]) / (1 - v["chance"]) for i, v in high.items()) / len(high), 4),
        }
    tr = sum(r["words_tr"] for r in rows)
    en = sum(r["words_en"] for r in rows)
    out.update({
        "mean_tokens": round(sum(r["n_tokens"] for r in rows) / len(rows), 1),
        "truncated_rate": round(sum(r["finish_reason"] == "length" for r in rows) / len(rows), 4),
        "tr_word_share": round(tr / (tr + en), 4) if tr + en else None,
        "extraction": dict(sorted(Counter(r["method"] for r in rows).items())),
        "correct_by_method": dict(sorted(Counter(r["method"] for r in rows if r["correct"]).items())),
        "stop": dict(sorted(Counter(stop_kind(r) for r in rows).items())),
    })
    return out


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def write_markdown(summary: dict, path: Path) -> None:
    g = summary["groups"]
    s = summary["sampling"]
    lines = [f"# Pilot v2 özeti — `{summary['model_pair']}` (PILOT — makalede kullanılmaz)", "",
             f"Soru başına n = {summary['n']} · temperature {s['temperature']}, top_p {s['top_p']}, "
             f"en çok {s['max_tokens']} token · durdurma dizileri {s['stop']} (her koşulda aynı) · "
             f"pass@k eğrisi yalnızca şans olasılığı < %{100 * summary['chance_threshold']:g} olan sorularda.", "",
             "Koşullar: " + "; ".join(f"`{c}` = {d['question_lang'].upper()} soru + {d['template_lang'].upper()} şablon"
                                     f" ({'\\boxed satırlı' if d.get('variant') == 'boxed' else 'orijinal şablon'})"
                                     for c, d in summary["conditions"].items()), ""]

    chk = summary.get("boxed_line_check")
    if chk:
        verdict = "**UYARI: düşüş 5 puandan fazla**" if chk["flag"] else "sorun yok (eşik 5 puan)"
        lines += [f"**\\boxed satırı kontrolü (RL, EN aritmetik pass@1):** satırsız {pct(chk['plain'])} → satırlı "
                  f"{pct(chk['boxed'])} (fark {chk['diff_points']:+.1f} puan) — {verdict}.", ""]

    lines += ["## A grubu: aritmetik (50 soru; şans 0)", "",
              "| Model | Koşul | pass@1 | pass@4 | pass@16 | Doğru | Yanlış cevap | Cevapsız, kesilmiş | Cevapsız, kesilmemiş | Ort. token | TR kelime payı |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, a in g.items():
        member, cond, set_name = key.split("|")
        if set_name != "arith":
            continue
        lc, o = a["low_chance"], a["outcomes"]
        lines.append(f"| {member} | {cond} | {pct(lc.get('pass@1'))} | {pct(lc.get('pass@4'))} | {pct(lc.get('pass@16'))} | "
                     f"{pct(o['correct'])} | {pct(o['wrong'])} | {pct(o['noans_truncated'])} | {pct(o['noans_complete'])} | "
                     f"{a['mean_tokens']} | {pct(a['tr_word_share'])} |")
    lines += ["", "Doğru / yanlış / cevapsız sütunları örneklerin yüzdesidir ve toplamları 100'dür. pass@1 = doğru oranı.", ""]

    lines += ["## B grubu: Türkçeye bağlı (10 soru, küme cevaplı)", "",
              "Şans: N adaydan boş olmayan bir alt kümenin rastgele seçilmesi, 1 / (2^N − 1). "
              "Şansı < %1 olan sorular (N = 7: k1, k2, e3, e5) pass@k ile, diğerleri ortalama doğruluk ve şansa göre düzeltilmiş puanla raporlanır.", "",
              "| Model | Koşul | Kategori | Şans < %1: soru | pass@1 | pass@16 | Şans ≥ %1: soru | Ort. doğruluk | Ort. şans | Düzeltilmiş | Doğru | Yanlış | Cevapsız, kesilmiş | Cevapsız, kesilmemiş |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, a in g.items():
        member, cond, set_name = key.split("|")
        if not set_name.startswith("b_type"):
            continue
        cat = set_name.split(":")[1] if ":" in set_name else "hepsi"
        lc, hc, o = a.get("low_chance", {}), a.get("high_chance", {}), a["outcomes"]
        lines.append(f"| {member} | {cond} | {cat} | {lc.get('questions', 0)} | {pct(lc.get('pass@1'))} | {pct(lc.get('pass@16'))} | "
                     f"{hc.get('questions', 0)} | {pct(hc.get('accuracy'))} | {pct(hc.get('chance'))} | {pct(hc.get('chance_corrected'))} | "
                     f"{pct(o['correct'])} | {pct(o['wrong'])} | {pct(o['noans_truncated'])} | {pct(o['noans_complete'])} |")

    lines += ["", "## Cevap nereden çıkarıldı, nasıl durdu", "",
              "| Model | Koşul | Set | Çıkarma yöntemi (örnek sayısı) | Doğruların yöntemi | Durma nedeni |", "|---|---|---|---|---|---|"]
    for key, a in g.items():
        member, cond, set_name = key.split("|")
        if ":" in set_name:
            continue
        fmt = lambda d: ", ".join(f"{k.replace(chr(10), '⏎')}: {v}" for k, v in d.items()) or "–"
        lines.append(f"| {member} | {cond} | {set_name} | {fmt(a['extraction'])} | {fmt(a['correct_by_method'])} | {fmt(a['stop'])} |")
    lines += ["", "Durma nedeni: `eos` / `eos(151643)` = model metni kendisi bitirdi (151643 = `<|endoftext|>`); `⏎Question:` / `⏎Soru:` = durdurma dizisi (model yeni bir soru başlattı); `length` = token sınırı.", ""]

    lines += ["## Hız ve bellek", "", "| Model | Yükleme (s) | Koşul | Üretilen token | Süre (s) | token/s |", "|---|---|---|---|---|---|"]
    for member, t in summary["timing"].items():
        for cond, c in t["per_condition"].items():
            lines.append(f"| {member} | {t['load_seconds']} | {cond} | {c['generated_tokens']} | {c['seconds']} | {c['tokens_per_second']} |")
        o = t["overall"]
        lines.append(f"| {member} | | **toplam** | {o['generated_tokens']} | {o['seconds']} | **{o['tokens_per_second']}** |")
    lines += ["", "| Model | GPU tepe (MiB, cihaz) | Yüklemeden önce (MiB) | vLLM: ağırlık+diğer (GiB) | vLLM: tepe aktivasyon (GiB) | vLLM: CUDA graph (GiB) | KV önbelleği (token) |",
              "|---|---|---|---|---|---|---|"]
    for member, t in summary["timing"].items():
        gm, v = t["gpu_memory_mib"], summary["vllm_memory"].get(member) or {}
        lines.append(f"| {member} | {gm['peak_device']} | {gm['baseline_before_load']} | {v.get('weights_plus_non_torch_gib', '–')} | "
                     f"{v.get('peak_activation_gib', '–')} | {v.get('cuda_graph_gib', '–')} | {v.get('kv_cache_tokens', '–')} |")
    lines += ["", "Notlar:",
              "- GPU tepe değeri cihaz düzeyindedir (WSL2 süreç başına bellek vermiyor) ve vLLM'in KV önbelleği için baştan ayırdığı alanı içerir.",
              "- pass@k: Chen vd. (2021) yansız tahmincisi. TR kelime payı: lingua ile kelime düzeyinde, yaklaşık (`src/eval/langid.py`).",
              "- Kesilen bir çıktıda `\\boxed{}` ya da \"Cevap:\" yoksa son sayı cevap sayılmaz (cevapsız, kesilmiş).",
              "- Yanlış cevap: açık bir cevap var (`\\boxed{}`, \"Cevap:\" satırı ya da kesilmemiş çıktının son sayısı) ama yanlış; okunamayan ya da adaylardan birini içermeyen açık cevaplar dahil.",
              "- pass@k eğrileri: `passk_curves.png`."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Reference palette (dataviz skill), categorical slots 1-2, light mode; text in text inks.
COLORS = {"base": "#257de0", "rl": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
MEMBER_LABEL = {"base": "temel (base)", "rl": "RL (SimpleRL-Zoo)"}
COND_TITLE = {"en_q_en_t": "EN soru + EN şablon", "en_q_en_t_plain": "EN soru + EN şablon (\\boxed satırı yok)",
              "tr_q_tr_t": "TR soru + TR şablon", "tr_q_en_t": "TR soru + EN şablon"}


def plot_curves(curves: dict, conditions: list[str], pair: str, n: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(c, "arith") for c in conditions if any(k.endswith(f"|{c}|arith") for k in curves)]
    panels += [(c, "b_type") for c in conditions if any(k.endswith(f"|{c}|b_type") for k in curves)]
    cols = 4
    rows = -(-len(panels) // cols)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False, sharey=True)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (cond, set_name) in zip(axes.flat, panels):
        for member in MEMBERS:
            key = f"{member}|{cond}|{set_name}"
            if key not in curves:
                continue
            ks = sorted(int(k) for k in curves[key]["curve"])
            ys = [100 * curves[key]["curve"][str(k)] for k in ks]
            marks = [ks.index(k) for k in (1, 2, 4, 8, 16, 32, 64) if k in ks]  # avoid crowding on log2 axis
            ax.plot(ks, ys, color=COLORS[member], lw=2, marker="o", ms=5, markevery=marks,
                    markeredgecolor="white", markeredgewidth=1, label=MEMBER_LABEL[member])
            ax.annotate(f"{ys[-1]:.0f}", (ks[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        n_q = next(curves[f"{m}|{cond}|{set_name}"]["questions"] for m in MEMBERS if f"{m}|{cond}|{set_name}" in curves)
        label = "aritmetik" if set_name == "arith" else "B, şans < %1"
        ax.set_title(f"{COND_TITLE.get(cond, cond)}\n{label} ({n_q} soru)", fontsize=9, color=INK, loc="left")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
        ax.set_ylim(0, 105)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("k")
    for ax in axes[:, 0]:
        ax.set_ylabel("pass@k (%)")
    handles, labels = next(ax for ax in axes.flat if ax.get_lines()).get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"Pilot v2 · {pair} · pass@k (n = {n})", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pair", help="model pair (default: model_pair in config)")
    parser.add_argument("--dir", help="run directory (default: out_dir in config)")
    args = parser.parse_args()
    cfg, pair, _, default_dir = load_config(args.config, args.pair)
    run_dir = Path(args.dir) if args.dir else default_dir
    threshold = cfg.get("chance_threshold", 0.01)
    items = {it["id"]: it for path in cfg["data"].values() for it in read_jsonl(ROOT / path)}

    scored, timing, mem = [], {}, {}
    for member in MEMBERS:
        path = run_dir / f"samples_{member}.jsonl"
        if not path.exists():
            continue
        timing[member] = json.loads((run_dir / f"timing_{member}.json").read_text(encoding="utf-8"))
        mem[member] = vllm_memory(run_dir / f"log_{member}.txt")
        for row in read_jsonl(path):
            item = items[row["item_id"]]
            wc = word_counts(row["text"])
            question = item[f"question_{row['question_lang']}"]
            res = check(item, row["text"], question, truncated=row["finish_reason"] == "length")
            scored.append(row | res | {"words_tr": wc["tr"], "words_en": wc["en"],
                                       "category": item.get("category"), "chance": chance(item)})

    groups = defaultdict(list)
    for r in scored:
        groups[f"{r['member']}|{r['condition']}|{r['set']}"].append(r)
        if r.get("category"):
            groups[f"{r['member']}|{r['condition']}|{r['set']}:{r['category']}"].append(r)
    order = {c: i for i, c in enumerate(cfg["conditions"])}
    keys = sorted(groups, key=lambda k: (MEMBERS.index(k.split("|")[0]), order[k.split("|")[1]], k.split("|")[2]))
    ks = cfg["pass_k"]

    curves = {}
    for k in keys:
        if ":" in k:
            continue
        low = {i: v for i, v in per_item(groups[k]).items() if v["chance"] < threshold}
        if low:
            n = min(v["n"] for v in low.values())
            curves[k] = {"questions": len(low), "items": sorted(low),
                         "curve": {str(kk): round(v, 4) for kk, v in passk_curve(low, range(1, n + 1)).items()}}

    any_t = next(iter(timing.values()))
    summary = {
        "experiment": cfg["experiment"], "model_pair": pair, "template": any_t["template"],
        "conditions": cfg["conditions"], "chance_threshold": threshold,
        "n": any_t["n"], "sampling": any_t["sampling"], "engine": any_t["engine"],
        "groups": {k: aggregate(groups[k], ks, threshold) for k in keys},
        "passk_curves": curves, "timing": timing, "vllm_memory": mem,
    }
    chk = cfg.get("boxed_line_check")
    if chk:
        gb = summary["groups"].get(f"{chk['member']}|{chk['boxed']}|{chk['set']}")
        gp = summary["groups"].get(f"{chk['member']}|{chk['plain']}|{chk['set']}")
        if gb and gp:
            b, p = gb["accuracy"], gp["accuracy"]
            summary["boxed_line_check"] = {
                "member": chk["member"], "set": chk["set"], "conditions": [chk["plain"], chk["boxed"]],
                "max_drop_points": chk["max_drop_points"], "plain": p, "boxed": b,
                "diff_points": round(100 * (b - p), 1), "flag": 100 * (p - b) > chk["max_drop_points"]}

    with gzip.open(run_dir / "samples_scored.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(summary, run_dir / "summary.md")
    plot_curves(curves, list(cfg["conditions"]), pair, summary["n"], run_dir / "passk_curves.png")
    print((run_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
