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
  1. Türkçe sorularda istem şablonu İngilizce mi kalsın ("Question/Answer/Let's think step by step"), yoksa Türkçeye mi çevrilsin? H2'yi doğrudan etkiler.
  2. SimpleRL-Zoo eğitimde bu istemin üstüne sohbet şablonu uyguladı mı? Değerlendirme kodu ham metin kullanıyor; eğitim tarafı doğrulanmadı.
