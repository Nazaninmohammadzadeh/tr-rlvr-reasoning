# 2026-12-07 — Pilot (PILOT — makalede kullanılmaz)

Qwen2.5-0.5B temel modeli ile SimpleRL-Zoo RL sürümü, `data/pilot/` soruları üzerinde (50 aritmetik TR + aynı 50 EN, 10 B tipi TR). Soru başına 16 örnek. Ayarlar: `configs/pilot.yaml`. Tam tablolar: [`summary.md`](summary.md).

**Ana sonuç:** 0.5B çifti İngilizcede çalışıyor, Türkçe şablonla Türkçede ise iki model de tabanda. RL modelinin aritmetik pass@1 değeri İngilizcede %81.2, Türkçe soru + Türkçe şablonla %1.1. Aynı Türkçe sorular İngilizce şablonla verildiğinde %10.5'e çıkıyor; model bu koşulda büyük ölçüde İngilizce akıl yürütüyor.

## Aritmetik (50 soru)

| Koşul | Temel pass@1 | RL pass@1 | Temel pass@8 | RL pass@8 | Temel pass@16 | RL pass@16 | RL TR kelime payı |
|---|---|---|---|---|---|---|---|
| EN soru + EN şablon | 46.6 | 81.2 | 88.6 | 96.4 | 94.0 | 98.0 | 2.1 |
| TR soru + TR şablon | 0.5 | 1.1 | 4.0 | 8.5 | 8.0 | 16.0 | 79.9 |
| TR soru + EN şablon (ek koşul) | 0.8 | 10.5 | 5.5 | 37.5 | 10.0 | 48.0 | 25.4 |

Değerler yüzde. pass@8, plan belgesindeki ikinci model ailesi ölçütü ("Türkçede 8 denemeden en az biri doğru") için ayrıca hesaplandı; `summary.json`'da yoktur.

## Hız ve bellek (RTX 4070 Laptop, 8 GB)

- **Hız:** 7.500–7.700 token/s toplam üretim (800–960 eşzamanlı örnek, derlenmiş mod). 1 milyon token ≈ 2,2 dakika. İki modelin tüm pilotu 7,5 dakika sürdü (yükleme dahil).
- **Bellek:** model ağırlıkları + diğer 1,16 GiB, tepe aktivasyon 0,24 GiB, CUDA graph 0,39 GiB. Gerisi KV önbelleği (`gpu_memory_utilization=0.7` ile 319.488 token). Cihaz düzeyinde tepe 6,96 GB; Windows yüklemeden önce ~1 GB kullanıyordu.
- **Cevap uzunluğu (ort. token):** EN ~190; TR şablonla ~690–720; TR soru + EN şablonla temel 520, RL 368. Türkçedeki uzunluk büyük ölçüde anlamsız metinden geliyor: Türkçe şablonda örneklerin %22–25'i 1536 token sınırında kesildi.

## Denetim (sayıların ne kadar güvenilir olduğu)

- **RL, TR soru + EN şablon:** 84 doğrunun 83'ü `\boxed{}` içinden çıkarıldı. Çözümler gerçek: model İngilizce akıl yürütüyor, Türkçe isimleri kendince dönüştürüyor ("elmas", "agaceler", "Bir Çiftçi"yi kişi adı sanıyor).
- **TR şablon:** doğruların bir kısmı gerçek ("Çiftçi toplam 900 kilogram elma toplar"), bir kısmı anlamsız metnin son sayısının şansla tutması (`last_number`). Temel modelin Türkçedeki 4 doğrusunun hepsi `last_number`.
- **Kesilen örnekler** (temel 351, RL 277): çoğu uzun anlamsız metin, tekrar döngüsü olanlar 76 ve 91. Geçerli bir akıl yürütmenin kesilmesi değil.
- **Soru tekrarı:** cevap aranmadan önce sorudan birebir kopyalanan cümleler çıkarılıyor (`src/eval/answer_check.py`).

## Sonradan yapılan ölçüm hatası kontrolü (2026-12-07)

Planlama sohbetinin isteğiyle Türkçe sonuçlar ölçüm hatası açısından incelendi. Ayrıntılar ve 20 rastgele Türkçe çıktı: [`ornekler.md`](ornekler.md).

- **Sonuç:** Türkçedeki düşük puan bir ölçüm hatası değil.
- **Durdurma dizisi:** her koşulda aynıydı.
- **Cevap çıkarıcı:** kaçırdığı bir doğru cevap yok.
- **Uzunluk:** fark anlamsız metin ve döngülerden geliyor.
- **Bulunan iki küçük sorun:**
  - Kesilen çıktının son sayısı cevap sayılıyordu.
  - 4 soruda cevap soruda da geçiyordu.

  İkisi de pilot v2'de düzeltildi. Bu pilot yeni kurallarla yeniden puanlandığında aritmetik pass@1 değerleri 1 puandan az değişiyor:

| Koşul | Temel: eski → yeni | RL: eski → yeni |
|---|---|---|
| EN | 46,6 → 46,6 | 81,2 → 81,2 |
| TR + TR şablon | 0,5 → 0,4 | 1,1 → 1,1 |
| TR + EN şablon | 0,8 → 0,6 | 10,5 → 10,4 |

Bu klasördeki `summary.md` ve `summary.json` eski kurallarla üretildi ve değiştirilmedi. Yeni ölçümler: `results/2026-12-07_pilot_v2/`.

## Dikkat: B tipi sorular

B tipi sorularda pass@16 anlamsız. Her soru 2 seçenekli (evet/hayır veya iki isim; biri 4 isimli), yani rastgele cevapla bile 16 denemede en az bir doğru neredeyse kesin. pass@1 de şans düzeyine (%50) göre okunmalı ve cevapsız oranı yüksek (%37–85). Son veri setinde B grubu için şansa göre düzeltilmiş bir ölçü ya da açık uçlu cevaplar gerekiyor.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `summary.md`, `summary.json` | Tüm koşullar × setler: pass@1, pass@16, ort. token, kesilme, cevapsız, TR kelime payı, hız, bellek |
| `samples_scored.jsonl.gz` | 5.440 örneğin tamamı: metin, token sayısı, çıkarılan cevap, doğru/yanlış, TR/EN kelime sayıları |
| `timing_base.json`, `timing_rl.json` | Sürümler, ayarlar, koşul başına hız, GPU belleği |

Yeniden üretmek için:

```bash
HF_HUB_OFFLINE=1 python -m src.eval.run_pilot --config configs/pilot.yaml --member base
HF_HUB_OFFLINE=1 python -m src.eval.run_pilot --config configs/pilot.yaml --member rl
python -m src.eval.summarize_pilot --config configs/pilot.yaml
```
