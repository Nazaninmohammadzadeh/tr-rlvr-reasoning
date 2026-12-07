# PILOT — makalede kullanılmaz

Bu klasördeki sorular **yalnızca Aşama 1 pilotu** içindir: hız, bellek ve ölçüm hattını denemek için. Makaledeki hiçbir sonuçta kullanılmaz ve son veri setine (Aşama 2, `data/releases/`) karıştırılmaz.

Karar (CLAUDE.md, 2026-12-06): pilot geçici bir üreticiyle yapılır; Aşama 2 beklenmez.

## İçerik

| Dosya | Ne | Sayı | Kullanan |
|---|---|---|---|
| `arith.jsonl` | **v2.** 2–4 adımlı aritmetik kelime problemleri (GSM8K zorluğunda), Türkçe ve aynı sorunun İngilizcesi. Cevap hiçbir soruda soru metnindeki bir sayıyla aynı değil. | 50 | `configs/pilot_v2.yaml` |
| `b_type_tr.jsonl` | **v2.** Elle yazılmış Türkçe B tipi sorular, **küme cevaplı**: 5 akrabalık, 5 görülen/duyulan geçmiş zaman. | 10 | `configs/pilot_v2.yaml` |
| `arith_v1.jsonl` | v1, ilk pilotun verisi. 4 soruda cevap soruda da geçiyor (010, 026, 033, 035). | 50 | `configs/pilot.yaml` |
| `b_type_tr_v1.jsonl` | v1, 2 seçenekli B tipi sorular (pass@16 anlamsızdı). | 10 | `configs/pilot.yaml` |
| `generate.py` | Aritmetik üreticisi (v1 ve v2). | — | — |

## Tohum

`generate.py` tohumu: **20261207** (`PILOT_SEED`). Son veri seti **farklı** bir tohum kullanmalıdır.

```bash
python data/pilot/generate.py               # arith.jsonl (v2) yeniden yazar
python data/pilot/generate.py --check       # dosya üreticiyle birebir aynı mı
python data/pilot/generate.py --v1 --check  # arith_v1.jsonl için aynı kontrol
```

## Tasarım notları

- **Aritmetik (A tipi):**
  - 10 kalıp × 5 örnek. Adım sayısına göre: 2 adım 15, 3 adım 20, 4 adım 15 soru.
  - Cevaplar pozitif tam sayıdır. v2'de 9 cevap 1000 veya üzeri; bunlar cevap kontrolcüsünün "1.250" / "1,250" biçimlerini okumasını da sınar.
  - v2'de, cevabı soruda geçen bir sayıya eşit çıkan çekilişler reddedilir. Böylece yalnızca soruyu tekrar eden ya da soruda geçen sayıları karıştıran bir çıktı şansla doğru sayılamaz.
- **Türkçe dil bilgisi:**
  - Sayılardan sonra ek gelmez ("12 kalem").
  - İsimlerin ekli hâlleri elle yazılmıştır (Ayşe'nin, Can'ın).
  - İngilizcede aynı Türkçe isimler kullanılır ve "he/she" yerine isim tekrar edilir, böylece İngilizce sürüme cinsiyet eklenmez.
- **B tipi v2, küme cevaplı** (karar 2026-12-07). Kontrol kesin küme eşleşmesiyle yapılır, sıra önemsizdir.
  - **Akrabalık.** Soru: "X'in teyzelerinin / halalarının / amcalarının / dayılarının adlarını alfabetik sırayla yaz."
    - Adaylar (`candidates`) anne ve babanın kardeşleridir. Anne, baba ve sorulan kişi aday değildir. Böylece "Leyla'nın kız kardeşleri Nur ve Elif" gibi bir cevap satırı, Leyla geçtiği için yanlış sayılmaz.
    - k5'te kardeşler doğrudan "annesinin kız kardeşi" diye tarif edilir; diğerlerinde ebeveyn adı üzerinden iki adımda bulunur.
  - **Görülen/duyulan geçmiş zaman.** Konuşmacı 5–7 olayı numaralı bir liste hâlinde anlatır; olayların bir kısmı **-dı**, bir kısmı **-mış** ile anlatılır. Soru: "X'in kendi gözüyle gördüğü olayların numaralarını yaz." Cevap -dı ile anlatılan olaylardır.
- **Şans olasılığı:** rastgele tahmin, N adaydan boş olmayan bir alt kümenin eşit olasılıkla seçilmesi, yani 1 / (2^N − 1).
  - N = 7: %0,79 → pass@k eğrisi çizilir (k1, k2, e3, e5).
  - N = 4–6: %1,6–6,7 → ortalama doğruluk ve şansa göre düzeltilmiş puan, yani (doğruluk − şans) / (1 − şans).
  - Aritmetikte şans 0'dır.
- **Cevap kontrolü:** `src/eval/answer_check.py`.
  - Küme cevabı yalnızca `\boxed{}` içinden ya da "Cevap:" satırından okunur; yedek bir yol yoktur.
  - Sayılarda Türkçe biçimler okunur: "15'tir", "15 TL", "3,5", "1.000".

## Kontrol

- [ ] `b_type_tr.jsonl` ve `arith.jsonl`'deki Türkçe sorular anadili Türkçe biri tarafından okundu.
