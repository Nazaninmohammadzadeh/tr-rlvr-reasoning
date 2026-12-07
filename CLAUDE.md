# Proje: RL ve Türkçe Akıl Yürütme

## Tek cümlede

Pekiştirmeli öğrenmenin (RLVR/GRPO) dil modellerine Türkçede gerçekten yeni akıl yürütme becerisi mi kazandırdığını, yoksa onları içeride İngilizce üzerinden düşünmeye mi yönlendirdiğini ve bu İngilizce kestirmesinin hangi sorularda işe yarayıp hangilerinde hata yaptırdığını araştırıyoruz.

Çalışma başlığı: *Teaching Reasoning or Routing It Through English? What Reinforcement Learning Changes in Turkish*

Hedef: SCI-E Q1 dergi (bulgu çok güçlüyse Nature Machine Intelligence; değilse IEEE TNNLS veya Neural Networks).

## Araştırma soruları ve hipotezler

- **S1:** RL, modelin Türkçede çözebildiği soruların sınırını genişletiyor mu? Ölçüm: temel model ile RL modelinin pass@k eğrileri (k ≤ 64).
  - H1a: Genişletmiyor (İngilizcedeki Yue vd. 2025 bulgusu genelleşir).
  - H1b: Genişletiyor (RL, İngilizce becerisini Türkçeye aktarır).
- **S2:** RL, modeli İngilizce üzerinden düşünmeye mi itiyor? Ölçüm: düşünme metninin dili + ara katmanlardaki "gizli dil".
  - H2: RL sonrası ara katmanlarda İngilizce payı artar ve doğruluk artışıyla birlikte gider.
- **S3:** İngilizce yolu hangi sorularda işe yarıyor, hangilerinde zarar veriyor? Ölçüm: A grubu (dilden bağımsız) ile B grubu (Türkçeye bağlı) karşılaştırması.
  - H3: İngilizce yolu A grubunda kazandırır, B grubunda kaybettirir.
- **K (kontrol):** Kazanç gerçek mi? Rastgele ödülle eğitim + eğitimde hiç görülmemiş (prosedürel) sorular.
  - H4: Rastgele ödülle görülen kazanç, görülmemiş Türkçe sorularda kaybolur.

## Kısıtlar

- Bütçe sıfır.
- **Dizüstü:** Windows + WSL2 (Ubuntu), RTX 4070 Laptop GPU, 8 GB bellek. Kullanım: pilot, veri üretimi, 0.5B–1.5B modellerin değerlendirmesi, 0.5B ile GRPO.
- **Kaggle:** 2 × T4 (16 GB), haftada yaklaşık 30 GPU saati, oturum başına en fazla 12 saat. Kullanım: 7–8B modellerin değerlendirmesi ve iç analizi, 1.5B ile GRPO.
- **TRUBA:** başvuru sonra yapılacak (şimdilik ertelendi); kabul edilirse bu bölüm güncellenecek.
- 7–8B modeller tam hassasiyette dizüstüne sığmaz; dizüstünde denenmez.
- Her uzun iş kayıt noktası (checkpoint) alır ve kaldığı yerden devam edebilir.

## Modeller

- **Hazır temel/RL çiftleri (SimpleRL-Zoo):** Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B. Hugging Face'teki tam depo adlarını kullanmadan önce doğrula; tahmin etme.
- **Kendi GRPO eğitimimiz:** Qwen2.5-0.5B (dizüstü); Qwen2.5-1.5B ve pilotta seçilecek ikinci bir aile (Kaggle). İkinci aile, Türkçe sorularda 8 denemeden en az birini doğru bulabilmeli.
- **Eğitim koşulları:** Türkçe + doğru ödül, Türkçe + rastgele ödül, İngilizce + doğru ödül. Her koşul 3 tohum.

## Veri seti

- Tüm sorular programla üretilir (prosedürel), cevabı otomatik kontrol edilebilir ve tohumla tekrar üretilebilir.
- **A grubu (dilden bağımsız):** aritmetik kelime problemleri, sıralama mantığı, sayı dizisi / EBOB-EKOK. 150 Türkçe + aynı 150 sorunun İngilizcesi.
- **B grubu (Türkçeye bağlı):** 4 kategori × 25 soru:
  1. Akrabalık adları (hala/teyze, amca/dayı, abla/ağabey…)
  2. Duyulan geçmiş zaman (-mış) ile görülen geçmiş zaman (-dı) farkı
  3. Cinsiyetsiz "o" zamiri
  4. Türkçe sayı biçimi (3,5 ve 1.000)
- Cevap kontrolcüsü Türkçe sayı biçimlerini normalleştirir ve bunun için birim testleri vardır.
- Örnekler anadili Türkçe olan iki kişi tarafından kontrol edilir; anlaşmazlık olan sorular çıkarılır.
- Değerlendirme verisi ile eğitim verisi asla karışmaz; ayrım kodla kontrol edilir.

## Ölçümler

- **pass@k:** yansız tahminci (Chen vd. 2021), soru başına n = 64 örnek, k ∈ {1, 2, 4, 8, 16, 32, 64}.
- **Düşünme metninin dili:** dil tanıma aracıyla kelime/cümle bazında Türkçe–İngilizce oranı.
- **Gizli dil:** logit lens + tuned lens + GMM. Üçü birlikte raporlanır; tek bir araçla sonuç çıkarılmaz (Bayazit vd. 2026).
- **S3 için üç koşul:** (1) doğrudan Türkçe çözüm, (2) önce İngilizceye çevir sonra çöz, (3) RL modeli.

## Klasör yapısı

```
data/generators/    # soru üreticileri (A ve B grupları)
data/releases/      # dondurulmuş veri sürümleri
data/pilot/         # PILOT soruları (geçici üretici; makalede kullanılmaz)
src/eval/           # örnekleme (vLLM), pass@k, cevap kontrolcüsü
src/probes/         # logit lens, tuned lens, GMM
src/train/          # GRPO (Unsloth / TRL)
notebooks/kaggle/   # Kaggle'da çalışan ince not defterleri; kodu bu depodan çeker
configs/            # her deneyin ayar dosyası
results/            # deney çıktıları + results/README.md
docs/               # setup.md ve diğer belgeler
scripts/            # yardımcı betikler (ör. check_env.py: ortam kontrolü)
tests/              # birim testleri (python -m pytest tests)
NOTES.md            # haftalık günlük
```

## Kurallar

- Kod, değişken adları ve kod yorumları İngilizce; belgeler Türkçe olabilir.
- Her deneyin bir ayar dosyası (`configs/`), sabit tohumu ve kayıtlı kütüphane sürümleri vardır.
- Çıktılar `results/<YYYY-MM-DD>_<deney-adı>/` altına yazılır.
- Her deney bitince `results/README.md`'ye bir satır eklenir: tarih, deney, model, ana sayı, dosya yolu.
- Büyük bir işe başlamadan önce küçük bir denemeyle bellek ve süre ölçülür.
- Model adı, kütüphane API'si gibi kesin olmayan bir şey tahmin edilmez; doğrulanır.
- Her adımın sonunda yapılanlar `NOTES.md`'ye kısa bir notla yazılır.

## Çalışma düzeni

- Kararlar, analiz ve makale metni ayrı bir Claude sohbetinde yapılıyor; Claude Code o sohbeti göremez.
- O sohbette alınan kararlar aşağıdaki "Kararlar" bölümüne tarihle eklenir. Bu bölüm her zaman önceliklidir.
- Ayrıntılı proje planı ve adım listesi: https://claude.ai/artifact/2yhCZxgm6BojSqb5vJXTBx

## Şu anki aşama

**Aşama 0 — Hazırlık (7–20 Aralık 2026):** WSL2 + Ubuntu + GPU'lu Python ortamının kurulumu, depo yapısı.

Sonraki: Aşama 1 — Pilot (21 Aralık 2026 – 3 Ocak 2027): Qwen2.5-0.5B temel/RL çiftiyle 50 Türkçe + 50 İngilizce soru, soru başına 16 deneme; hız (token/saniye) ve bellek ölçümü.

## Kararlar

- 2026-12-06: Bütçe sıfır. Hesaplama dizüstü (8 GB) + Kaggle; TRUBA'ya başvurulacak.
- 2026-12-06: Kendi GRPO eğitimimiz 0.5B–1.5B ile sınırlı; 7–8B modeller yalnızca hazır temel/RL çiftleri üzerinden değerlendirilir.
- 2026-12-06: Veri seti iki grup: A (dilden bağımsız, TR+EN paralel) ve B (Türkçeye bağlı, 4 kategori).
- 2026-12-06: TRUBA başvurusu şimdilik ertelendi; plan dizüstü (8 GB) + Kaggle ile yürür.
- 2026-12-06: İstem şablonu sorunun dilinde olacak (TR soru → TR şablon); her modelin eğitim şablonu doğrulanıp çevrilecek; \boxed{} korunacak. TR soru + EN şablon bir ek analiz olarak denenecek.
- 2026-12-06: Pilot, geçici bir üreticiyle (data/pilot/, makalede kullanılmaz) yapılacak; Aşama 2 beklenmeyecek.
- 2026-12-07: Pilot (0.5B, abel): İngilizce aritmetik pass@1 temel %46,6 → RL %81,2; Türkçe şablonla %0,5 → %1,1. Türkçe sonuçlar ölçüm hatası açısından kontrol edilecek (durdurma dizisi, cevap çıkarıcı, 4096 token).
- 2026-12-07: Şablon dili bir deney faktörü: Türkçe sorular hem TR hem EN şablonla çalıştırılacak.
- 2026-12-07: Tüm şablonlara "son cevabı \boxed{} içine yaz" satırı eklenecek (RL modelini bozmadığı kontrol edilerek); B grubu küme cevaplı olacak.
- 2026-12-07: 1.5B, Türkçede taban üstündeyse ana GRPO modeli olacak.
