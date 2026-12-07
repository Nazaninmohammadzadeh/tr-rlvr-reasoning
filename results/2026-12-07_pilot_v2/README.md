# 2026-12-07 — Pilot v2 (PILOT — makalede kullanılmaz)

Bu pilot, ilk pilotun (`results/2026-12-07_pilot/`) yerini alır. 2026-12-07'de planlama sohbetinde alınan kararlarla yapıldı:

- Türkçe sonuçlar ölçüm hatası açısından kontrol edildi.
- Token sınırı 4096'ya çıkarıldı.
- Her soruya `\boxed{}` satırı eklendi.
- Türkçe sorular hem TR hem EN şablonla çalıştırıldı.
- B grubu küme cevaplı.
- Aynı ayarlarla iki model çifti denendi: **Qwen2.5-0.5B** ve **Qwen2.5-1.5B**. Her çiftte temel model ile SimpleRL-Zoo RL sürümü var.

**Ayrıntılar:**

- Veri: `data/pilot/` (v2).
- Ayarlar: `configs/pilot_v2.yaml`.
- Tablolar: `qwen2.5-0.5b/summary.md` ve `qwen2.5-1.5b/summary.md`.
- Grafikler: `*/passk_curves.png`.

## Ana sonuçlar

1. **Ölçüm hatası yok.** İlk pilotun Türkçe çıktıları elle okundu (`../2026-12-07_pilot/ornekler.md`):
   - Çıktılar gerçekten anlamsız.
   - Durdurma dizisi her koşulda aynıydı.
   - Cevap çıkarıcının kaçırdığı bir doğru cevap yok.
   - 4096 token Türkçede kesilmeyi yarıya indirdi (TR şablon %22–25 → %10–11), ama doğruluğu değiştirmedi.
2. **`\boxed{}` satırı RL modelini bozmuyor.** RL modelinin EN aritmetik pass@1 değeri satır eklenince 0.5B'de +2.5, 1.5B'de +0.5 puan değişti. Eşik −5 puandı.
3. **1.5B Türkçede taban üstünde, 0.5B değil.** TR soru + TR şablon, aritmetik, pass@8:

   | Model | pass@8 |
   |---|---|
   | 0.5B temel | %3 |
   | 0.5B RL | %15 |
   | 1.5B temel | %28 |
   | 1.5B RL | %66 |
4. **Şablon dili büyük fark yaratıyor.** 1.5B RL modeli aynı Türkçe sorularda:
   - TR şablonla: pass@1 %14,1. Düşünme metninin %85'i Türkçe.
   - EN şablonla: pass@1 %48,4. Düşünme metninin yalnızca %9'u Türkçe.

   Temel modelde aynı karşılaştırma %4,4 ve %7,8. H2 ile doğrudan ilgili.
5. **B grubunda hiçbir model şansın üstünde değil.** 1.5B RL modeli EN şablonla neredeyse her zaman bir `\boxed{}` cevabı veriyor (%98 "yanlış cevap"), ama bu cevaplar doğru değil:
   - Tüm adları ya da tüm olay numaralarını sıralıyor.
   - Teyze/hala/amca/dayı ayrımını ve -dı/-mış ayrımını yapmıyor.

   Çıkarıcı adları doğru okuyor; model adları Türkçe harflerle yazıyor (Aslı, Pınar). Ayrıntı: aşağıdaki denetim bölümü.

## Aritmetik (50 soru, şans 0)

pass@k yüzde olarak verilmiştir; n = 16, temperature 1.0, top_p 0.95, en çok 4096 token.

| Çift | Koşul | Temel pass@1 | RL pass@1 | Temel pass@8 | RL pass@8 | Temel pass@16 | RL pass@16 | RL TR kelime payı |
|---|---|---|---|---|---|---|---|---|
| 0.5B | EN soru + EN şablon (`\boxed` satırlı) | 47.9 | 86.5 | 89.5 | 99.5 | 94.0 | 100.0 | 2.0 |
| 0.5B | EN soru + EN şablon (satırsız, kontrol) | 42.9 | 84.0 | 88.3 | 99.7 | 96.0 | 100.0 | 2.3 |
| 0.5B | TR soru + TR şablon | 0.4 | 2.1 | 3.0 | 14.9 | 6.0 | 26.0 | 77.7 |
| 0.5B | TR soru + EN şablon | 1.5 | 8.9 | 12.0 | 34.9 | 24.0 | 46.0 | 20.0 |
| 1.5B | EN soru + EN şablon (`\boxed` satırlı) | 68.0 | 96.8 | 99.7 | 100.0 | 100.0 | 100.0 | 1.4 |
| 1.5B | EN soru + EN şablon (satırsız, kontrol) | 67.8 | 96.2 | 99.7 | 100.0 | 100.0 | 100.0 | 1.5 |
| 1.5B | TR soru + TR şablon | 4.4 | 14.1 | 28.1 | 66.4 | 44.0 | 82.0 | 84.7 |
| 1.5B | TR soru + EN şablon | 7.8 | 48.4 | 44.8 | 92.0 | 64.0 | 96.0 | 9.4 |

Dört sonuç grubu (doğru / yanlış cevap / cevapsız-kesilmiş / cevapsız-kesilmemiş) ve cevapların nereden çıkarıldığı `*/summary.md` dosyalarında.

Türkçe şablonda örneklerin yaklaşık %10'u hâlâ 4096 token sınırında kesiliyor. Bunların çoğu döngü ya da anlamsız metin; ilk pilotun örneklerine bakılarak varılan sonuç bu.

## B grubu (10 soru, küme cevaplı)

Şans olasılığı 1 / (2^N − 1), N = aday sayısı. Raporlama:

- Şansı %1'in altında olan 4 soru: pass@k.
- Diğer 6 soru: ortalama doğruluk ve şansa göre düzeltilmiş puan.

| Çift | Koşul | Model | Şans < %1, pass@16 | Şans ≥ %1, ort. doğruluk (ort. şans %3,0) | Düzeltilmiş |
|---|---|---|---|---|---|
| 0.5B | TR şablon | temel / RL | 0 / 0 | 1.0 / 0.0 | −2.0 / −3.1 |
| 0.5B | EN şablon | temel / RL | 0 / 25.0 | 0.0 / 1.0 | −3.1 / −2.1 |
| 1.5B | TR şablon | temel / RL | 0 / 0 | 0.0 / 0.0 | −3.1 / −3.1 |
| 1.5B | EN şablon | temel / RL | 0 / 0 | 1.0 / 0.0 | −2.0 / −3.1 |

Doğru cevaplar 1.920 örneğin içinde birkaç tane: 0.5B RL EN şablon 3 (k2 ve e2), 0.5B temel TR şablon 1, 1.5B temel EN şablon 1. 10 soru ile B grubu hakkında sonuç çıkarılamaz. Bu pilot yalnızca ölçüm hattının çalıştığını gösteriyor.

### Denetim: B grubu cevapları nasıl yanlış?

En sık `\boxed{}` içerikleri (1.5B RL, TR soru + EN şablon):

- **Görülen/duyulan geçmiş:** "1, 2, 3, 4, 5" ya da "1, 2, 3, 4, 5, 6, 7", yani bütün olaylar.
- **Akrabalık:** "Leyla, Ömer, Nur, Elif, Kemal, Sinan, …" ya da "Aylin, Ceren, Esra, Pınar, Mert, Onur, …", yani sorudaki bütün adlar.

Kısacası model soruyu "adları/olayları sırala" diye okuyor. Adlar Türkçe harflerle doğru yazılıyor. Bu yüzden kesin küme eşleşmesi bu cevapları haklı olarak yanlış sayıyor; bir çıkarma hatası yok.

## Durdurma ve "yeni soru uydurma"

Bu pilotta `stop_reason` kaydedildi. Model kendi yeni sorusunu başlattığında (`\nSoru:` / `\nQuestion:`) metin orada kesildiği için cevaba karışmıyor. Bu durumun sıklığı:

| Koşul | 0.5B temel | 0.5B RL | 1.5B temel | 1.5B RL |
|---|---|---|---|---|
| EN, satırsız (orijinal şablon) | %26 | %0 | %11 | %3,5 |
| EN, `\boxed` satırlı | %2,6 | %0 | %5 | %0,6 |
| TR soru + TR şablon | %8,6 | %6,8 | %6,1 | %5 |

Not: `\boxed` satırı, temel modelin cevaptan sonra yeni soru yazmasını da azaltıyor.

## Hız ve bellek (RTX 4070 Laptop, 8 GB, `gpu_memory_utilization=0.7`)

| Çift | Toplam hız (token/s) | 1M token | vLLM: ağırlık+diğer / aktivasyon / CUDA graph (GiB) | KV önbelleği (token) | Süre (iki model, yükleme dahil) |
|---|---|---|---|---|---|
| 0.5B | 5.600–5.700 | ~3 dk | 1,17 / 0,25 / 0,39 | 311.000 | ~11 dk |
| 1.5B | 1.400–1.800 | ~10–12 dk | 3,25 / 0,47 / 0,43 | 45.000–47.000 | ~35 dk |

- 0.5B ilk pilotta 7.600 token/s idi. Bu pilotta 0.5B çalışırken arka planda 1.5B indiriliyor ve SHA-256 hesaplanıyordu; düşüş büyük olasılıkla bundan.
- 1.5B'de KV önbelleği küçük (1,9 GiB), bu yüzden aynı anda daha az örnek çalışıyor. Hız gerekirse `gpu_memory_utilization` 0,8'e çıkarılabilir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `<çift>/summary.md`, `<çift>/summary.json` | Tüm koşullar × setler: pass@k, 4 sonuç grubu, şans ve düzeltilmiş puan, çıkarma yöntemi, durma nedeni, hız, bellek |
| `<çift>/passk_curves.png` | Şansı < %1 olan sorularda pass@k eğrileri (k = 1…16) |
| `<çift>/samples_scored.jsonl.gz` | Tüm örnekler: metin, token, durma nedeni, çıkarılan cevap, sonuç grubu, TR/EN kelime sayısı |
| `<çift>/timing_base.json`, `<çift>/timing_rl.json` | Sürümler, ayarlar, koşul başına hız, GPU belleği |

Yeniden üretmek için:

```bash
for p in qwen2.5-0.5b qwen2.5-1.5b; do for m in base rl; do
  HF_HUB_OFFLINE=1 python -m src.eval.run_pilot --config configs/pilot_v2.yaml --pair $p --member $m \
    > results/2026-12-07_pilot_v2/$p/log_$m.txt 2>&1
done; python -m src.eval.summarize_pilot --config configs/pilot_v2.yaml --pair $p; done
```
