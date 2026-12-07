# Pilot özeti (PILOT — makalede kullanılmaz)

Model çifti: `qwen2.5-0.5b` · şablon: `abel` · soru başına n = 16 · temperature 1.0, top_p 0.95, en çok 1536 token

## Doğruluk ve cevaplar

| Model | Koşul | Set | Soru | pass@1 (%) | pass@16 (%) | Ort. token | Kesilen (%) | Cevapsız (%) | TR kelime payı (%) |
|---|---|---|---|---|---|---|---|---|---|
| base | en_q_en_t | arith | 50 | 46.6 | 94.0 | 187.0 | 2.2 | 2.5 | 1.2 |
| base | tr_q_tr_t | arith | 50 | 0.5 | 8.0 | 690.0 | 22.5 | 8.2 | 77.9 |
| base | tr_q_tr_t | b_type | 10 | 10.6 | 80.0 | 686.6 | 19.4 | 76.2 | 77.7 |
| base | tr_q_tr_t | b_type:evidential | 5 | 8.8 | 60.0 | 687.1 | 15.0 | 85.0 | 79.6 |
| base | tr_q_tr_t | b_type:kinship | 5 | 12.5 | 100.0 | 686.0 | 23.8 | 67.5 | 75.6 |
| base | tr_q_en_t | arith | 50 | 0.8 | 10.0 | 520.3 | 14.0 | 6.0 | 49.6 |
| base | tr_q_en_t | b_type | 10 | 13.1 | 90.0 | 375.6 | 6.2 | 65.6 | 24.2 |
| base | tr_q_en_t | b_type:evidential | 5 | 12.5 | 80.0 | 346.2 | 3.8 | 71.2 | 17.2 |
| base | tr_q_en_t | b_type:kinship | 5 | 13.8 | 100.0 | 405.0 | 8.8 | 60.0 | 31.5 |
| rl | en_q_en_t | arith | 50 | 81.2 | 98.0 | 192.7 | 0.2 | 0.0 | 2.1 |
| rl | tr_q_tr_t | arith | 50 | 1.1 | 16.0 | 718.9 | 24.5 | 6.2 | 79.9 |
| rl | tr_q_tr_t | b_type | 10 | 18.1 | 100.0 | 656.9 | 17.5 | 66.2 | 84.8 |
| rl | tr_q_tr_t | b_type:evidential | 5 | 8.8 | 100.0 | 730.9 | 17.5 | 85.0 | 87.2 |
| rl | tr_q_tr_t | b_type:kinship | 5 | 27.5 | 100.0 | 582.8 | 17.5 | 47.5 | 81.6 |
| rl | tr_q_en_t | arith | 50 | 10.5 | 48.0 | 367.6 | 5.6 | 0.1 | 25.4 |
| rl | tr_q_en_t | b_type | 10 | 31.9 | 100.0 | 215.7 | 3.8 | 36.9 | 37.6 |
| rl | tr_q_en_t | b_type:evidential | 5 | 38.8 | 100.0 | 184.7 | 1.2 | 32.5 | 34.2 |
| rl | tr_q_en_t | b_type:kinship | 5 | 25.0 | 100.0 | 246.7 | 6.2 | 41.2 | 40.4 |

## Hız ve bellek

| Model | Yükleme (s) | Koşul | Üretilen token | Süre (s) | token/s |
|---|---|---|---|---|---|
| base | 31.6 | en_q_en_t | 149606 | 24.72 | 6051.4 |
| base | 31.6 | tr_q_tr_t | 661880 | 84.82 | 7803.3 |
| base | 31.6 | tr_q_en_t | 476380 | 61.92 | 7693.8 |
| base | | **toplam** | 1287866 | 171.46 | **7511.2** |
| rl | 39.0 | en_q_en_t | 154136 | 20.48 | 7526.0 |
| rl | 39.0 | tr_q_tr_t | 680197 | 84.51 | 8048.4 |
| rl | 39.0 | tr_q_en_t | 328609 | 46.15 | 7120.3 |
| rl | | **toplam** | 1162942 | 151.14 | **7694.5** |

| Model | GPU tepe (MiB, cihaz) | Yüklemeden önce (MiB) | Fark (MiB) | vLLM: ağırlık+diğer (GiB) | vLLM: tepe aktivasyon (GiB) | vLLM: CUDA graph (GiB) | KV önbelleği (token) |
|---|---|---|---|---|---|---|---|
| base | 6959 | 949 | 6010 | 1.16 | 0.24 | 0.39 | 319488 |
| rl | 6970 | 1063 | 5907 | 1.16 | 0.24 | 0.39 | 319488 |

Notlar:
- GPU tepe değeri cihaz düzeyindedir (WSL2 süreç başına bellek vermiyor) ve vLLM'in KV önbelleği için baştan ayırdığı alanı (`gpu_memory_utilization`) içerir. Modelin gerçek ihtiyacı için vLLM sütunlarına bakın.
- pass@k: Chen vd. (2021) yansız tahmincisi. TR kelime payı: lingua ile kelime düzeyinde, yaklaşık (bkz. `src/eval/langid.py`).
- Cevapsız: cevap çıkarılamayan örnekler (yanlış sayılır).
