# Notlar (haftalık günlük)

## Hafta 1 — Aşama 0: Hazırlık

### 2026-12-06 — GPU'lu Python ortamı kuruldu ve doğrulandı

- **Sistem kontrolü:** Ubuntu 26.04.1 LTS (WSL2, çekirdek 6.18.58.1). `nvidia-smi` RTX 4070 Laptop GPU'yu görüyor: 8188 MiB, Windows sürücüsü 581.80 (CUDA 13.0'a kadar). Windows boştayken ~0.7 GB GPU belleği kullanıyor.
- **Eksikler giderildi:** sistem Python'u 3.14.4 ve `pip` yoktu; gcc yoktu. Kullanıcı `build-essential` (gcc 15.2.0) ve uv 0.13.13'ü kendi terminalinden kurdu (sudo ve izin denetleyicisi nedeniyle).
- **Doğrulandı (PyPI / Hugging Face):** vLLM 0.34.0 → Python `>=3.11,<3.15`, `torch==2.14.0`. `Qwen/Qwen2.5-0.5B` mevcut, kapalı (gated) değil.
- **Kurulum:** uv ile Python 3.12.16 + depo içinde `.venv`; `uv pip install vllm --torch-backend=auto` → vLLM 0.34.0, torch 2.14.0+cu132, triton 3.8.0, transformers 5.22.2 (~6 dk, `.venv` 8.7 GB). Sürümler `requirements-laptop.txt`'de.
- **Doğrulama (`scripts/check_env.py`):** PyTorch GPU'yu görüyor (CC 8.9, bf16, 6.89 GiB boş). vLLM, Qwen2.5-0.5B ile kısa metin üretti: eager 156.5 tok/s, derlenmiş (torch.compile + CUDA graph) 268.9 tok/s (2 istem × 40 token; duman testi, ölçüm değil). `gpu_memory_utilization=0.6` ile KV önbelleği 3.23 GiB.
- **Gözlem 1 (tekrarlanabilirlik):** aynı greedy istem eager ve derlenmiş modda farklı çıktı verdi → deney ayarlarına `enforce_eager` yazılmalı.
- **Gözlem 2 (anekdot, bulgu değil):** temel 0.5B, `"The capital of Turkey is"` → "Ankara" derken `"Türkiye'nin başkenti"` → eager'da "巴黎" (Çince, Paris), derlenmişte "İstanbul". Pilotta Türkçe başarının çok düşük çıkabileceğine işaret.
- **Eklendi:** `.gitignore`, `scripts/check_env.py`, `requirements-laptop.txt`, `docs/setup.md`.
- **CLAUDE.md:** "Kararlar"a TRUBA erteleme kararı eklendi; "Kısıtlar"daki TRUBA satırı da "başvuru sonra yapılacak" olarak güncellendi.
- **Sonraki:** Aşama 1 pilotu için GPU belleği ve hız ölçümü (soru başına 16 deneme).

### 2026-12-06 — Depo yapısı + Qwen2.5-0.5B temel/RL çifti

- **Depo yapısı:** CLAUDE.md'deki klasörler oluşturuldu (`data/`, `src/eval|probes|train/`, `notebooks/kaggle/`, `configs/`, `results/README.md`). CLAUDE.md'deki listeye `scripts/` eklendi.
- **RL modeli doğrulandı:** `hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo` (SimpleRL-Zoo yazarlarının resmî HF hesabı ve GitHub README'si). Mimari temel modelle aynı (Qwen2, 24 katman, sözlük 151.936). Model kartı boş; bilgiler makaleden (arXiv 2503.18892) ve koddan alındı.
- **İstem biçimi doğrulandı:** 0.5B "simple" istemle eğitilmiş (makale §2.1, Ek B.3) ve aynı istemle değerlendirilmiş (B.5). Metin, eğitim verisinden (`simplelr_abel_level1to4`) birebir okundu: `"Question:\n{soru}\nAnswer:\nLet's think step by step.\n"`. Eğitim verisi "Medium" (MATH 1–4, 8.139 soru); 1.5B ise "Hard" ile eğitilmiş.
- **İndirildi ve sabitlendi:** iki model tam HF commit'iyle indirildi, SHA-256 doğrulandı. Temel 988 MB (bf16), RL 2.52 GB (float32). Kimlikler ve istem `configs/models.yaml`'da. İkisi de `dtype=bfloat16` ile çalıştırılacak.
- **Yükleme testi (anekdot, bulgu değil; greedy, 1 soru, EN + TR):** temel model İngilizcede doğru (29) ama durmuyor, kendine yeni "Question:" yazıyor; Türkçede tekrar döngüsüne giriyor. RL modeli İngilizcede doğru (`\boxed{29}`); Türkçe soruyu **İngilizce akıl yürüterek** çözmeye çalışıyor ve yanlış (5) buluyor.
- **Pilot için teknik not:** temel model için durma dizisi gerekli (ör. `"\nQuestion:"`).
- **Açık sorular (Burada kararlaştırılacak):**
  1. Türkçe sorularda istem şablonu İngilizce mi kalsın ("Question/Answer/Let's think step by step"), yoksa Türkçeye mi çevrilsin? H2'yi doğrudan etkiler. → 2026-12-06 kararıyla kapandı (aşağıda).
  2. SimpleRL-Zoo eğitimde bu istemin üstüne sohbet şablonu uyguladı mı? Değerlendirme kodu ham metin kullanıyor; eğitim tarafı doğrulanmadı. → 2026-12-07'de kapandı: uygulamadı (aşağıda).

### 2026-12-07 — Şablon doğrulaması + Türkçe şablonlar + pilot (0.5B)

- **Kararlar** (planlama sohbetinden, CLAUDE.md'ye eklendi): şablon sorunun dilinde; TR soru + EN şablon ek koşul; pilot geçici üreticiyle (`data/pilot/`).
- **Eğitim şablonları kaynaktan doğrulandı** (`configs/prompt_templates.yaml`):
  - Eğitim kodu sohbet şablonu **uygulamıyor**: `verl/utils/dataset/rl_dataset.py` L143–144 (`apply_chat_template` satırı yorum, yerine `chat[0]['content']`). Metin modele olduğu gibi gidiyor.
  - SimpleRL-Zoo-Data'nın 6 klasörünün hepsinde tüm satırlar iki şablondan birini birebir kullanıyor: `abel` = `"Question:\n{question}\nAnswer:\nLet's think step by step.\n"`; `qwen` = `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{question}\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n`.
  - Model → şablon: `abel` → Qwen-2.5-0.5B, Qwen-2.5-1.5B, Llama-3.1-8B, Mistral-v0.1-7B (makale Ek B.3, adları açıkça geçiyor; LaTeX kaynağı ve "Prompt_Case" şekli de okundu). `qwen-boxed` → Qwen-2.5-7B, **adı açıkça geçmiyor**: B.3 "zayıf" modellerin tam listesini veriyor, 7B listede değil. Model kartlarının beşi de boş.
  - **Tutarsızlık:** `qwen` eğitim verisinde 8.523 satırın hepsinde `\boxed{{}}` (çift parantez) var; değerlendirme kodu `\boxed{}` kullanıyor. 0.5B'yi etkilemez; 7B'den önce karar gerekli.
- **Türkçe şablonlar** (`configs/prompt_templates_tr.yaml`, TASLAK, anadili Türkçe kontrolü bekliyor): `abel` → "Soru: / Cevap: / Adım adım düşünelim."; `qwen-boxed` → "Sen yardımsever bir asistansın." + "Lütfen adım adım akıl yürüt ve nihai cevabını \boxed{} içine yaz." Sohbet işaretleri ve `\boxed{}` aynen kaldı. Alternatifler dosyada listeli.
- **Pilot verisi** (`data/pilot/`, tohum 20261207, makalede kullanılmaz): 50 aritmetik TR+EN (10 kalıp × 5; 2–4 adım), 10 elle yazılmış B tipi TR (5 akrabalık; 5 görülen/duyulan geçmiş: 3 "-mış" + 2 "-dı", hepsi "-mış" olsa "hep hayır" diyen model %100 alırdı).
- **Ölçüm kodu** (`src/eval/`): şablon yükleme, pilot cevap kontrolcüsü, pass@k (Chen vd.), TR/EN kelime payı (lingua). 26 birim testi (`tests/`). Denetimde bulunan yanlılık düzeltildi: soruyu tekrar eden çıktı, doğru cevap sorudaki son isim/kelime olduğunda doğru sayılıyordu → sorudan birebir kopyalanan cümleler cevap aranmadan önce çıkarılıyor.
- **Pilot sonuçları** (`results/2026-12-07_pilot/`, n=16, temperature 1.0, top_p 0.95, en çok 1536 token):
  - Aritmetik pass@1 temel→RL: EN 46.6→81.2; TR+TR şablon 0.5→1.1; TR+EN şablon 0.8→10.5 (%). pass@8 TR+TR şablon: temel 4.0, RL 8.5.
  - Düşünme metni TR kelime payı (RL): TR şablon %80, TR soru + EN şablon %25, EN %2.
  - Hız ~7.600 token/s (1M token ≈ 2,2 dk); 0.5B gerçek bellek ihtiyacı ~1,8 GiB + KV önbelleği. Pilotun tamamı 7,5 dk.
  - Türkçe şablonla örneklerin %22–25'i token sınırında kesildi; çoğu anlamsız uzun metin.
- **Planlama için çıkarımlar (Burada):**
  1. **0.5B Türkçede tabanda** (TR şablonla pass@16 %8–16; pass@8 ölçütünü karşılamıyor). S1'in Türkçe pass@k eğrileri 0.5B ile bilgi vermeyebilir. 1.5B çiftiyle aynı pilot dizüstünde denenebilir (bf16 ağırlık ~3 GB).
  2. **Şablon dili büyük fark yaratıyor:** RL'de TR soru + EN şablon, TR şablona göre pass@1'i ~10 kat artırıyor (1.1→10.5) ve düşünmeyi İngilizceye kaydırıyor (TR payı %80→%25). H2 için doğrudan ilgili.
  3. **B tipi sorular 2 seçenekli** → pass@16 anlamsız (şansla ~%100), pass@1 şansa (%50) göre okunmalı. Son veri setinde şansa göre düzeltilmiş ölçü ya da açık uçlu cevap gerekli.
  4. 7B için `\boxed{{}}` (eğitim verisi) mi `\boxed{}` (değerlendirme kodu) mu kullanılacak?
- **Bekleyen (Sen):** Türkçe şablonların ve pilot sorularının anadili Türkçe biri tarafından kontrolü.

### 2026-12-07 — Pilot v2: ölçüm kontrolleri, \boxed satırı, küme cevaplı B, 1.5B

- **Kararlar** (planlama sohbetinden, CLAUDE.md'ye birebir eklendi): Türkçe sonuçlar ölçüm hatası açısından kontrol edilecek; şablon dili deney faktörü; tüm şablonlara \boxed satırı + küme cevaplı B; 1.5B Türkçede taban üstündeyse ana GRPO modeli.
- **Ölçüm hatası kontrolü (ilk pilot):** sonuç → Türkçedeki düşük puan ölçüm hatası değil. Ayrıntılar `results/2026-12-07_pilot/ornekler.md`.
  - Durdurma dizisi her koşulda aynıydı (`\nQuestion:` + `\nSoru:`).
  - 20 rastgele Türkçe çıktı elle okundu: 20'si de anlamsız (dil karışımı, kod parçaları, döngüler). Çıkarıcının kaçırdığı doğru cevap yok. "Cevap verip yeni soru uydurma" kalıbı görülmedi; model başka biçimlerde konudan kopuyor (yeni görev yazma, "Related questions").
  - İstemlerde TR/EN token oranı 1,24: 3,7 katlık uzunluk farkının küçük bir kısmı.
  - Bulunan iki ölçüm sorunu düzeltildi: (1) kesilen çıktının son sayısı cevap sayılıyordu; (2) 4 soruda cevap soruda da geçiyordu (veri hatası). İlk pilot yeni kurallarla yeniden puanlandı: sayılar < 1 puan değişti (ör. TR+TR şablon RL 1,1 → 1,1; TR+EN şablon RL 10,5 → 10,4).
- **Cevap kontrolcüsü:** dört ayrık sonuç grubu (doğru / yanlış cevap / cevapsız-kesilmiş / cevapsız-kesilmemiş); kesilen çıktıda son-sayı yedeği yok; boş `\boxed{}` atlanıyor (talimat satırını tekrar eden model gerçek cevabını kaybetmesin); küme cevabı (isim / olay numarası, kesin eşleşme); şans olasılığı. Testler: "15'tir", "15 TL", "3,5", "1.000", "Cevap: 15" dahil 45 test geçiyor.
- **Şablonlar:** `abel-boxed` (EN: "Put your final answer within \boxed{}.", TR: "Son cevabını \boxed{} içine yaz.", soru ile "Answer:/Cevap:" arasında). `qwen-boxed` zaten bu talimatı içerdiği için ikinci bir satır eklenmedi.
- **Veri v2** (`data/pilot/`): aritmetik üreticisi cevabı soruda geçen çekilişleri reddediyor (v1 dosyaları `_v1` adıyla duruyor, `configs/pilot.yaml` onları kullanıyor). B tipi küme cevaplı yeniden yazıldı: 5 akrabalık (adaylar ebeveynlerin kardeşleri), 5 görülen/duyulan geçmiş zaman (5–7 numaralı olay). Şans 1/(2^N−1): N = 7 olan 4 soru (%0,79) pass@k ile, diğerleri düzeltilmiş puanla.
- **\boxed{{}} incelemesi** (Kısım 3):
  - Eğitim verisinde (`simplelr_qwen_level3to5`, 8.523 satırın hepsi) soru doldurulmuş ama `\boxed{{}}` olduğu gibi kalmış. Eğitim kodu metni olduğu gibi kullanıyor (`rl_dataset.py` L144) → model eğitimde `{{}}` gördü.
  - Değerlendirme kodu aynı şablonu `\\boxed{{}}` ile yazıp `.format` ile dolduruyor → değerlendirmede `\boxed{}`.
  - Token düzeyinde farklılar (Qwen2.5-7B ve RL tokenizer'ı aynı): eğitim `{{` `}}` `.` (2979, 3417, 13), değerlendirme `{}.` (46391).
  - Yazarların sonucu (makale ana tablo): Qwen-2.5-7B-SimpleRL-Zoo MATH500 78,2, GSM8K 91,7 (temperature 1.0, top_p 0.95, tek örnek, 16K token). Değerlendirme kodu `{}` kullandığı için bu sayılar `{}` ile üretilmiş olmalı; yine de karar gereği 100 soruluk alt kümede ikisi denenecek.
  - 7B dizüstüne sığmıyor → Kaggle. Hazır: `src/eval/boxed_template_check.py` + `notebooks/kaggle/boxed_template_check.ipynb` (2 × T4, fp16, 100 soru × 4 örnek × 2 şablon, math-verify ile puanlama, bootstrap güven aralığı). **Kaggle kotası kullanılmadan önce onay bekleniyor.**
- **1.5B çifti doğrulandı ve indirildi:** `Qwen/Qwen2.5-1.5B` @8faed761, `hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo` @c014edac (SHA-256'lar Hub ile aynı). Makale: `abel` şablonu, "Hard" veri (MATH 3–5). `configs/models.yaml`'a eklendi.
- **Pilot v2 sonuçları** (`results/2026-12-07_pilot_v2/`, n=16, temperature 1.0, top_p 0.95, en çok 4096 token; iki çift aynı ayarlarla):
  - Aritmetik pass@1 temel→RL (%): 0.5B: EN 47,9→86,5; TR+TR şablon 0,4→2,1; TR+EN şablon 1,5→8,9. 1.5B: EN 68,0→96,8; TR+TR şablon 4,4→14,1; TR+EN şablon 7,8→48,4.
  - TR+TR şablon pass@8: 0.5B 3,0→14,9; 1.5B 28,1→66,4.
  - `\boxed` satırı kontrolü (RL, EN pass@1, satırsız → satırlı): 0.5B 84,0→86,5; 1.5B 96,2→96,8. Bozmuyor (eşik −5 puan).
  - Düşünme metninin TR payı (RL, TR soru): TR şablonla %78 (0.5B) / %85 (1.5B); EN şablonla %20 / %9.
  - B grubu: hiçbir model şansın üstünde değil. 1.5B RL, EN şablonla neredeyse her zaman `\boxed{}` cevabı veriyor ama tüm adları / tüm olayları sıralıyor (çıkarma hatası değil; elle denetlendi).
  - 4096 token, TR şablonda kesilmeyi %22–25'ten %10–11'e indirdi; doğruluk değişmedi.
  - Hız: 0.5B ~5.600 token/s, 1.5B ~1.400–1.800 token/s (KV önbelleği 45 bin token). 1.5B'nin tüm pilotu ~35 dk.
- **Planlama için çıkarımlar (Burada):**
  1. **1.5B Türkçede taban üstünde** (TR+TR şablon pass@8: temel %28, RL %66). 2026-12-07 kararındaki koşul sağlanıyor gibi görünüyor → ana GRPO modeli 1.5B olabilir. 0.5B tabanda kalıyor (temel pass@8 %3).
  2. **Şablon dili etkisi 1.5B'de daha büyük:** RL, TR şablonla 14,1, EN şablonla 48,4 (temelde 4,4 ve 7,8). EN şablon düşünmeyi İngilizceye kaydırıyor (TR payı %85 → %9). H2 için doğrudan ilgili.
  3. **B grubu:** pilotun 10 sorusu yalnızca ölçüm hattını sınıyor. Modeller görevi "hepsini sırala" diye okuyor; son veri setinde soru metninin daha açık olması (ör. bir örnek gösterme) düşünülebilir.
  4. **\boxed{{}}:** 7B için karar Kaggle'daki 100 soruluk denemeyi bekliyor (kota onayı gerekli).
- **Bekleyen (Sen):** Türkçe şablonların ve pilot sorularının (v2 B soruları dahil) anadili Türkçe biri tarafından kontrolü; Kaggle kotasının \boxed{{}} denemesi için kullanılmasına onay.
