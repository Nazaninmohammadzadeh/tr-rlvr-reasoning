# Pilot v2 özeti — `qwen2.5-0.5b` (PILOT — makalede kullanılmaz)

Soru başına n = 16 · temperature 1.0, top_p 0.95, en çok 4096 token · durdurma dizileri ['\nQuestion:', '\nSoru:'] (her koşulda aynı) · pass@k eğrisi yalnızca şans olasılığı < %1 olan sorularda.

Koşullar: `en_q_en_t` = EN soru + EN şablon (\boxed satırlı); `en_q_en_t_plain` = EN soru + EN şablon (orijinal şablon); `tr_q_tr_t` = TR soru + TR şablon (\boxed satırlı); `tr_q_en_t` = TR soru + EN şablon (\boxed satırlı)

**\boxed satırı kontrolü (RL, EN aritmetik pass@1):** satırsız 84.0 → satırlı 86.5 (fark +2.5 puan) — sorun yok (eşik 5 puan).

## A grubu: aritmetik (50 soru; şans 0)

| Model | Koşul | pass@1 | pass@4 | pass@16 | Doğru | Yanlış cevap | Cevapsız, kesilmiş | Cevapsız, kesilmemiş | Ort. token | TR kelime payı |
|---|---|---|---|---|---|---|---|---|---|---|
| base | en_q_en_t | 47.9 | 81.5 | 94.0 | 47.9 | 51.4 | 0.5 | 0.2 | 207.1 | 1.1 |
| base | en_q_en_t_plain | 42.9 | 78.9 | 96.0 | 42.9 | 55.8 | 1.4 | 0.0 | 246.5 | 1.0 |
| base | tr_q_tr_t | 0.4 | 1.5 | 6.0 | 0.4 | 89.0 | 9.4 | 1.2 | 895.0 | 69.7 |
| base | tr_q_en_t | 1.5 | 6.0 | 24.0 | 1.5 | 93.6 | 4.0 | 0.9 | 561.7 | 37.7 |
| rl | en_q_en_t | 86.5 | 97.7 | 100.0 | 86.5 | 13.2 | 0.2 | 0.0 | 203.6 | 2.0 |
| rl | en_q_en_t_plain | 84.0 | 97.9 | 100.0 | 84.0 | 15.9 | 0.1 | 0.0 | 192.6 | 2.3 |
| rl | tr_q_tr_t | 2.1 | 8.0 | 26.0 | 2.1 | 89.5 | 7.8 | 0.6 | 814.6 | 77.7 |
| rl | tr_q_en_t | 8.9 | 24.5 | 46.0 | 8.9 | 86.9 | 4.2 | 0.0 | 423.7 | 20.0 |

Doğru / yanlış / cevapsız sütunları örneklerin yüzdesidir ve toplamları 100'dür. pass@1 = doğru oranı.

## B grubu: Türkçeye bağlı (10 soru, küme cevaplı)

Şans: N adaydan boş olmayan bir alt kümenin rastgele seçilmesi, 1 / (2^N − 1). Şansı < %1 olan sorular (N = 7: k1, k2, e3, e5) pass@k ile, diğerleri ortalama doğruluk ve şansa göre düzeltilmiş puanla raporlanır.

| Model | Koşul | Kategori | Şans < %1: soru | pass@1 | pass@16 | Şans ≥ %1: soru | Ort. doğruluk | Ort. şans | Düzeltilmiş | Doğru | Yanlış | Cevapsız, kesilmiş | Cevapsız, kesilmemiş |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | tr_q_tr_t | hepsi | 4 | 0.0 | 0.0 | 6 | 1.0 | 3.0 | -2.0 | 0.6 | 16.2 | 8.1 | 75.0 |
| base | tr_q_tr_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 20.0 | 6.2 | 73.8 |
| base | tr_q_tr_t | kinship | 2 | 0.0 | 0.0 | 3 | 2.1 | 3.3 | -1.2 | 1.2 | 12.5 | 10.0 | 76.2 |
| base | tr_q_en_t | hepsi | 4 | 0.0 | 0.0 | 6 | 0.0 | 3.0 | -3.1 | 0.0 | 68.1 | 6.2 | 25.6 |
| base | tr_q_en_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 81.2 | 2.5 | 16.2 |
| base | tr_q_en_t | kinship | 2 | 0.0 | 0.0 | 3 | 0.0 | 3.3 | -3.5 | 0.0 | 55.0 | 10.0 | 35.0 |
| rl | tr_q_tr_t | hepsi | 4 | 0.0 | 0.0 | 6 | 0.0 | 3.0 | -3.1 | 0.0 | 40.0 | 11.9 | 48.1 |
| rl | tr_q_tr_t | evidential | 2 | 0.0 | 0.0 | 3 | 0.0 | 2.7 | -2.8 | 0.0 | 47.5 | 7.5 | 45.0 |
| rl | tr_q_tr_t | kinship | 2 | 0.0 | 0.0 | 3 | 0.0 | 3.3 | -3.5 | 0.0 | 32.5 | 16.2 | 51.2 |
| rl | tr_q_en_t | hepsi | 4 | 3.1 | 25.0 | 6 | 1.0 | 3.0 | -2.1 | 1.9 | 96.2 | 1.2 | 0.6 |
| rl | tr_q_en_t | evidential | 2 | 0.0 | 0.0 | 3 | 2.1 | 2.7 | -0.6 | 1.2 | 97.5 | 0.0 | 1.2 |
| rl | tr_q_en_t | kinship | 2 | 6.2 | 50.0 | 3 | 0.0 | 3.3 | -3.5 | 2.5 | 95.0 | 2.5 | 0.0 |

## Cevap nereden çıkarıldı, nasıl durdu

| Model | Koşul | Set | Çıkarma yöntemi (örnek sayısı) | Doğruların yöntemi | Durma nedeni |
|---|---|---|---|---|---|
| base | en_q_en_t | arith | boxed: 306, last_number: 119, marker: 369, none: 6 | boxed: 145, last_number: 41, marker: 197 | ⏎Question:: 21, eos: 772, length: 7 |
| base | en_q_en_t_plain | arith | boxed: 12, last_number: 287, marker: 490, none: 11 | boxed: 5, last_number: 116, marker: 222 | ⏎Question:: 208, eos: 577, length: 15 |
| base | tr_q_tr_t | arith | boxed: 97, last_number: 513, marker: 105, none: 85 | last_number: 1, marker: 2 | ⏎Question:: 8, ⏎Soru:: 61, eos: 641, length: 90 |
| base | tr_q_tr_t | b_type | boxed: 7, marker: 20, none: 133 | marker: 1 | ⏎Question:: 2, ⏎Soru:: 9, eos: 134, length: 15 |
| base | tr_q_en_t | arith | boxed: 163, last_number: 316, marker: 282, none: 39 | boxed: 3, last_number: 5, marker: 4 | ⏎Question:: 32, eos: 720, length: 48 |
| base | tr_q_en_t | b_type | boxed: 31, marker: 78, none: 51 | – | ⏎Question:: 11, eos: 136, length: 13 |
| rl | en_q_en_t | arith | boxed: 798, none: 2 | boxed: 692 | eos(151643): 798, length: 2 |
| rl | en_q_en_t_plain | arith | boxed: 795, last_number: 1, marker: 3, none: 1 | boxed: 669, marker: 3 | eos(151643): 799, length: 1 |
| rl | tr_q_tr_t | arith | boxed: 283, last_number: 330, marker: 120, none: 67 | boxed: 12, last_number: 5 | ⏎Question:: 2, ⏎Soru:: 52, eos(151643): 656, length: 90 |
| rl | tr_q_tr_t | b_type | boxed: 39, marker: 25, none: 96 | – | ⏎Question:: 2, ⏎Soru:: 6, eos(151643): 129, length: 23 |
| rl | tr_q_en_t | arith | boxed: 760, last_number: 3, marker: 3, none: 34 | boxed: 71 | eos(151643): 766, length: 34 |
| rl | tr_q_en_t | b_type | boxed: 156, marker: 1, none: 3 | boxed: 3 | eos(151643): 157, length: 3 |

Durma nedeni: `eos` / `eos(151643)` = model metni kendisi bitirdi (151643 = `<|endoftext|>`); `⏎Question:` / `⏎Soru:` = durdurma dizisi (model yeni bir soru başlattı); `length` = token sınırı.

## Hız ve bellek

| Model | Yükleme (s) | Koşul | Üretilen token | Süre (s) | token/s |
|---|---|---|---|---|---|
| base | 50.7 | en_q_en_t | 165661 | 40.68 | 4072.6 |
| base | 50.7 | en_q_en_t_plain | 197197 | 40.22 | 4903.3 |
| base | 50.7 | tr_q_tr_t | 843643 | 146.57 | 5756.0 |
| base | 50.7 | tr_q_en_t | 548645 | 86.85 | 6316.9 |
| base | | **toplam** | 1755146 | 314.32 | **5583.9** |
| rl | 34.6 | en_q_en_t | 162866 | 32.05 | 5081.2 |
| rl | 34.6 | en_q_en_t_plain | 154112 | 31.09 | 4956.4 |
| rl | 34.6 | tr_q_tr_t | 811931 | 138.58 | 5859.1 |
| rl | 34.6 | tr_q_en_t | 385830 | 64.65 | 5967.5 |
| rl | | **toplam** | 1514739 | 266.37 | **5686.6** |

| Model | GPU tepe (MiB, cihaz) | Yüklemeden önce (MiB) | vLLM: ağırlık+diğer (GiB) | vLLM: tepe aktivasyon (GiB) | vLLM: CUDA graph (GiB) | KV önbelleği (token) |
|---|---|---|---|---|---|---|
| base | 6223 | 274 | 1.17 | 0.25 | 0.39 | 311296 |
| rl | 6225 | 274 | 1.16 | 0.24 | 0.39 | 311296 |

Notlar:
- GPU tepe değeri cihaz düzeyindedir (WSL2 süreç başına bellek vermiyor) ve vLLM'in KV önbelleği için baştan ayırdığı alanı içerir.
- pass@k: Chen vd. (2021) yansız tahmincisi. TR kelime payı: lingua ile kelime düzeyinde, yaklaşık (`src/eval/langid.py`).
- Kesilen bir çıktıda `\boxed{}` ya da "Cevap:" yoksa son sayı cevap sayılmaz (cevapsız, kesilmiş).
- Yanlış cevap: açık bir cevap var (`\boxed{}`, "Cevap:" satırı ya da kesilmemiş çıktının son sayısı) ama yanlış; okunamayan ya da adaylardan birini içermeyen açık cevaplar dahil.
- pass@k eğrileri: `passk_curves.png`.
