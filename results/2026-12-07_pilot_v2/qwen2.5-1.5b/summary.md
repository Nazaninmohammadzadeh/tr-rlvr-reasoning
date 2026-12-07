# Pilot v2 özeti — `qwen2.5-1.5b` (PILOT — makalede kullanılmaz)

Soru başına n = 16 · temperature 1.0, top_p 0.95, en çok 4096 token · durdurma dizileri ['\nQuestion:', '\nSoru:'] (her koşulda aynı) · pass@k eğrisi yalnızca şans olasılığı < %1 olan sorularda.

Koşullar: `en_q_en_t` = EN soru + EN şablon (\boxed satırlı); `en_q_en_t_plain` = EN soru + EN şablon (orijinal şablon); `tr_q_tr_t` = TR soru + TR şablon (\boxed satırlı); `tr_q_en_t` = TR soru + EN şablon (\boxed satırlı)

**\boxed satırı kontrolü (RL, EN aritmetik pass@1):** satırsız 96.2 → satırlı 96.8 (fark +0.5 puan) — sorun yok (eşik 5 puan).

## A grubu: aritmetik (50 soru; şans 0)

| Model | Koşul | pass@1 | pass@4 | pass@16 | Doğru | Yanlış cevap | Cevapsız, kesilmiş | Cevapsız, kesilmemiş | Ort. token | TR kelime payı |
|---|---|---|---|---|---|---|---|---|---|---|
| base | en_q_en_t | 68.0 | 97.1 | 100.0 | 68.0 | 31.5 | 0.1 | 0.4 | 150.7 | 1.9 |
| base | en_q_en_t_plain | 67.8 | 97.2 | 100.0 | 67.8 | 31.5 | 0.8 | 0.0 | 222.1 | 2.3 |
| base | tr_q_tr_t | 4.4 | 15.9 | 44.0 | 4.4 | 89.5 | 5.9 | 0.2 | 852.5 | 83.2 |
| base | tr_q_en_t | 7.8 | 26.9 | 64.0 | 7.8 | 86.2 | 4.4 | 1.6 | 541.2 | 53.7 |
| rl | en_q_en_t | 96.8 | 99.9 | 100.0 | 96.8 | 3.2 | 0.0 | 0.0 | 230.1 | 1.4 |
| rl | en_q_en_t_plain | 96.2 | 99.5 | 100.0 | 96.2 | 3.8 | 0.0 | 0.0 | 232.3 | 1.5 |
| rl | tr_q_tr_t | 14.1 | 44.5 | 82.0 | 14.1 | 80.6 | 5.1 | 0.1 | 838.0 | 84.7 |
| rl | tr_q_en_t | 48.4 | 82.7 | 96.0 | 48.4 | 50.0 | 1.6 | 0.0 | 331.5 | 9.4 |

Doğru / yanlış / cevapsız sütunları örneklerin yüzdesidir ve toplamları 100'dür. pass@1 = doğru oranı.

## B grubu: Türkçeye bağlı (10 soru, küme cevaplı)

Şans: N adaydan boş olmayan bir alt kümenin rastgele seçilmesi, 1 / (2^N − 1). Şansı < %1 olan sorular (N = 7: k1, k2, e3, e5) pass@k ile, diğerleri ortalama doğruluk ve şansa göre düzeltilmiş puanla raporlanır.

| Model | Koşul | Kategori | Şans < %1: soru | pass@1 | pass@16 | Şans ≥ %1: soru | Ort. doğruluk | Ort. şans | Düzeltilmiş | Doğru | Yanlış | Cevapsız, kesilmiş | Cevapsız, kesilmemiş |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | tr_q_tr_t | hepsi | 4 | 0.0 | 0.0 | 6 | 0.0 | 3.0 | -3.1 | 0.0 | 34.4 | 10.6 | 55.0 |
| base | tr_q_tr_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 40.0 | 7.5 | 52.5 |
| base | tr_q_tr_t | kinship | 2 | 0.0 | 0.0 | 3 | 0.0 | 3.3 | -3.5 | 0.0 | 28.7 | 13.8 | 57.5 |
| base | tr_q_en_t | hepsi | 4 | 0.0 | 0.0 | 6 | 1.0 | 3.0 | -2.0 | 0.6 | 59.4 | 5.0 | 35.0 |
| base | tr_q_en_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 55.0 | 3.8 | 41.2 |
| base | tr_q_en_t | kinship | 2 | 0.0 | 0.0 | 3 | 2.1 | 3.3 | -1.2 | 1.2 | 63.7 | 6.2 | 28.7 |
| rl | tr_q_tr_t | hepsi | 4 | 0.0 | 0.0 | 6 | 0.0 | 3.0 | -3.1 | 0.0 | 61.9 | 5.0 | 33.1 |
| rl | tr_q_tr_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 71.2 | 0.0 | 28.7 |
| rl | tr_q_tr_t | kinship | 2 | 0.0 | 0.0 | 3 | 0.0 | 3.3 | -3.5 | 0.0 | 52.5 | 10.0 | 37.5 |
| rl | tr_q_en_t | hepsi | 4 | 0.0 | 0.0 | 6 | 0.0 | 3.0 | -3.1 | 0.0 | 98.1 | 0.6 | 1.2 |
| rl | tr_q_en_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 98.8 | 0.0 | 1.2 |
| rl | tr_q_en_t | kinship | 2 | 0.0 | 0.0 | 3 | 0.0 | 3.3 | -3.5 | 0.0 | 97.5 | 1.2 | 1.2 |

## Cevap nereden çıkarıldı, nasıl durdu

| Model | Koşul | Set | Çıkarma yöntemi (örnek sayısı) | Doğruların yöntemi | Durma nedeni |
|---|---|---|---|---|---|
| base | en_q_en_t | arith | boxed: 427, last_number: 42, marker: 327, none: 4 | boxed: 280, last_number: 29, marker: 235 | ⏎Question:: 40, eos: 759, length: 1 |
| base | en_q_en_t_plain | arith | boxed: 10, last_number: 183, marker: 601, none: 6 | boxed: 6, last_number: 120, marker: 416 | ⏎Question:: 89, eos: 699, length: 12 |
| base | tr_q_tr_t | arith | boxed: 111, last_number: 385, marker: 255, none: 49 | boxed: 7, last_number: 15, marker: 13 | ⏎Question:: 6, ⏎Soru:: 43, eos: 670, length: 81 |
| base | tr_q_tr_t | b_type | boxed: 36, marker: 19, none: 105 | – | ⏎Question:: 2, ⏎Soru:: 7, eos: 129, length: 22 |
| base | tr_q_en_t | arith | boxed: 322, last_number: 252, marker: 178, none: 48 | boxed: 46, last_number: 7, marker: 9 | ⏎Question:: 34, ⏎Soru:: 4, eos: 710, length: 52 |
| base | tr_q_en_t | b_type | boxed: 68, marker: 28, none: 64 | marker: 1 | ⏎Question:: 5, eos: 143, length: 12 |
| rl | en_q_en_t | arith | boxed: 798, marker: 2 | boxed: 772, marker: 2 | ⏎Question:: 5, eos(151643): 794, length: 1 |
| rl | en_q_en_t_plain | arith | boxed: 775, last_number: 7, marker: 18 | boxed: 745, last_number: 7, marker: 18 | ⏎Question:: 28, eos(151643): 772 |
| rl | tr_q_tr_t | arith | boxed: 300, last_number: 237, marker: 221, none: 42 | boxed: 60, last_number: 27, marker: 26 | ⏎Question:: 4, ⏎Soru:: 36, eos(151643): 684, length: 76 |
| rl | tr_q_tr_t | b_type | boxed: 77, marker: 22, none: 61 | – | ⏎Question:: 2, ⏎Soru:: 8, eos(151643): 136, length: 14 |
| rl | tr_q_en_t | arith | boxed: 681, last_number: 5, marker: 101, none: 13 | boxed: 348, last_number: 1, marker: 38 | ⏎Question:: 4, eos(151643): 779, length: 17 |
| rl | tr_q_en_t | b_type | boxed: 154, marker: 3, none: 3 | – | eos(151643): 157, length: 3 |

Durma nedeni: `eos` / `eos(151643)` = model metni kendisi bitirdi (151643 = `<|endoftext|>`); `⏎Question:` / `⏎Soru:` = durdurma dizisi (model yeni bir soru başlattı); `length` = token sınırı.

## Hız ve bellek

| Model | Yükleme (s) | Koşul | Üretilen token | Süre (s) | token/s |
|---|---|---|---|---|---|
| base | 64.9 | en_q_en_t | 120583 | 77.54 | 1555.0 |
| base | 64.9 | en_q_en_t_plain | 177657 | 98.06 | 1811.6 |
| base | 64.9 | tr_q_tr_t | 839448 | 625.73 | 1341.6 |
| base | 64.9 | tr_q_en_t | 530173 | 392.0 | 1352.5 |
| base | | **toplam** | 1667861 | 1193.33 | **1397.7** |
| rl | 42.9 | en_q_en_t | 184101 | 80.19 | 2295.9 |
| rl | 42.9 | en_q_en_t_plain | 185836 | 37.86 | 4908.6 |
| rl | 42.9 | tr_q_tr_t | 784816 | 532.16 | 1474.8 |
| rl | 42.9 | tr_q_en_t | 334291 | 165.06 | 2025.3 |
| rl | | **toplam** | 1489044 | 815.27 | **1826.4** |

| Model | GPU tepe (MiB, cihaz) | Yüklemeden önce (MiB) | vLLM: ağırlık+diğer (GiB) | vLLM: tepe aktivasyon (GiB) | vLLM: CUDA graph (GiB) | KV önbelleği (token) |
|---|---|---|---|---|---|---|
| base | 6124 | 273 | 3.25 | 0.47 | 0.43 | 45056 |
| rl | 6144 | 273 | 3.21 | 0.46 | 0.43 | 47104 |

Notlar:
- GPU tepe değeri cihaz düzeyindedir (WSL2 süreç başına bellek vermiyor) ve vLLM'in KV önbelleği için baştan ayırdığı alanı içerir.
- pass@k: Chen vd. (2021) yansız tahmincisi. TR kelime payı: lingua ile kelime düzeyinde, yaklaşık (`src/eval/langid.py`).
- Kesilen bir çıktıda `\boxed{}` ya da "Cevap:" yoksa son sayı cevap sayılmaz (cevapsız, kesilmiş).
- Yanlış cevap: açık bir cevap var (`\boxed{}`, "Cevap:" satırı ya da kesilmemiş çıktının son sayısı) ama yanlış; okunamayan ya da adaylardan birini içermeyen açık cevaplar dahil.
- pass@k eğrileri: `passk_curves.png`.
