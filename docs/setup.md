# Kurulum: Dizüstü (Windows + WSL2) GPU'lu Python ortamı

Bu belge, dizüstünde (RTX 4070 Laptop, 8 GB) vLLM + PyTorch ortamının nasıl kurulduğunu ve nasıl doğrulandığını anlatır. Kaggle ortamı ayrı belgelenecek.

Son doğrulama: **2026-12-06**.

## Doğrulanmış ortam

| Bileşen | Sürüm |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop, 8 GB, compute capability 8.9 (bf16 destekli) |
| Windows NVIDIA sürücüsü | 581.80 (`nvidia-smi`: CUDA 13.0'a kadar) |
| WSL2 çekirdeği | 6.18.58.1-microsoft-standard-WSL2 |
| Ubuntu | 26.04.1 LTS |
| gcc | 15.2.0 (`build-essential`) |
| uv | 0.13.13 |
| Python | 3.12.16 (uv ile kuruldu; sistem Python'u 3.14 kullanılmıyor) |
| PyTorch | 2.14.0+cu132 |
| vLLM | 0.34.0 |
| Triton | 3.8.0 |
| transformers | 5.22.2 |
| flashinfer-python | 0.7.3 |

Tam paket listesi: [`requirements-laptop.txt`](../requirements-laptop.txt).

## 0. Ön koşullar

- **NVIDIA sürücüsü yalnızca Windows tarafında kurulu olmalı.** WSL2 sürücüyü `/usr/lib/wsl/lib/libcuda.so` üzerinden Linux'a taşır. WSL içine Linux NVIDIA sürücüsü ya da `apt` ile `cuda`/`nvidia-*` paketleri **kurmayın**; bu, Windows'tan gelen `libcuda.so`'yu bozar.
- **CUDA Toolkit gerekmez.** CUDA çalışma zamanı kütüphaneleri PyTorch ile birlikte pip paketleri (`nvidia-*`) olarak gelir.
- Depo WSL dosya sisteminde durmalı (`~/tr-rlvr-reasoning`), `/mnt/c/...` altında değil. Windows diskine WSL'den erişim çok yavaştır.
- Disk: `.venv` ~8.7 GB, Hugging Face önbelleği (`~/.cache/huggingface`) Qwen2.5-0.5B için ~1 GB.

## 1. GPU'nun WSL2'de göründüğünü kontrol et

```bash
nvidia-smi
```

GPU adı, 8188 MiB bellek ve sürücü sürümü görünmelidir. Windows boştayken bile GPU belleğinin ~0.7 GB'ını kullanır, bu yüzden bize ~7.3 GB kalır.

## 2. C derleyicisi (`build-essential`)

```bash
sudo apt update && sudo apt install -y build-essential
```

**Neden:** vLLM'in kullandığı Triton, ilk çalıştırmada küçük bir C modülünü (`triton/backends/nvidia/driver.c`) gcc ile derler. torch.compile da gcc'ye ihtiyaç duyar. Ubuntu 26.04 WSL imajında gcc kurulu gelmiyordu.

## 3. uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

uv, `~/.local/bin` içine kurulur ve kurulum betiği PATH ayarını `~/.bashrc` ile `~/.profile` dosyalarına ekler. Kurulumdan sonra **yeni bir terminal açın** ve `uv --version` ile kontrol edin.

**Neden uv:** sudo gerektirmez, sistem Python'una dokunmadan istenen Python sürümünü indirir, pip'ten çok daha hızlıdır ve `--torch-backend` seçeneğiyle doğru CUDA derlemesindeki PyTorch'u seçer. vLLM belgeleri de uv'yi önerir.

## 4. Python 3.12 ve sanal ortam

```bash
cd ~/tr-rlvr-reasoning
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
```

**Neden 3.12:** Ubuntu 26.04 Python 3.14 ile geliyor ve `pip` içermiyor. vLLM 0.34.0 Python `>=3.11,<3.15` istiyor (PyPI'da doğrulandı). Bu aralıkta ekosistemde en yaygın desteklenen sürüm 3.12; ileride kurulacak eğitim kütüphaneleriyle (TRL, Unsloth) uyumsuzluk riskini azaltır. uv'nin Python'u ayrıca Triton'un derlemede kullandığı `Python.h` başlık dosyasını da içerir.

`.venv` git'e girmez (`.gitignore`). Her yeni terminalde `source .venv/bin/activate` ile ortamı açın ya da komutları `.venv/bin/python ...` diye çalıştırın.

## 5. PyTorch + vLLM

```bash
uv pip install vllm --torch-backend=auto
```

- Süre: ~6 dakika, ~199 paket.
- vLLM 0.34.0, `torch==2.14.0`'a sabitlenmiş; `--torch-backend=auto` sürücüye uygun PyTorch derlemesini seçer. Burada **cu132** (CUDA 13.2) seçildi. `nvidia-smi` sürücünün CUDA 13.0'a kadar desteklediğini söylese de aynı ana sürüm (13.x) içindeki uyumluluk sayesinde sorunsuz çalıştığı doğrulandı (bkz. adım 6).
- `torchaudio` CPU derlemesi olarak gelir (`2.11.0+cpu`); vLLM onu yalnızca ses modelleri için istiyor, bizim için önemsiz.

**Aynı sürümleri yeniden kurmak için** (henüz denenmedi):

```bash
uv pip install -r requirements-laptop.txt --torch-backend=cu132
```

## 6. Doğrulama

```bash
python scripts/check_env.py              # PyTorch GPU testi + vLLM (eager mod)
python scripts/check_env.py --no-eager   # vLLM, torch.compile + CUDA graph ile
python scripts/check_env.py --skip-vllm  # yalnızca PyTorch
```

[`scripts/check_env.py`](../scripts/check_env.py) önce PyTorch'un GPU'yu gördüğünü ve GPU'da matris çarpımı yapabildiğini kontrol eder. Sonra vLLM ile `Qwen/Qwen2.5-0.5B` (temel model; HF'te var, kapalı değil) yükler ve iki istemi (`"The capital of Turkey is"`, `"Türkiye'nin başkenti"`) greedy olarak 40 token tamamlar. Başarılıysa son satır `ALL CHECKS PASSED` olur.

### 2026-12-06 sonuçları

PyTorch:

```
torch        : 2.14.0+cu132 (built for CUDA 13.2)
gpu          : NVIDIA GeForce RTX 4070 Laptop GPU (compute capability 8.9)
gpu memory   : 6.89 GiB free / 8.00 GiB total
bf16 support : True
matmul test  : ok
```

vLLM (`gpu_memory_utilization=0.6`, `max_model_len=2048`):

| Mod | Başlatma | Üretim (2 istem × 40 token) | Not |
|---|---|---|---|
| eager | 136 s | 156.5 tok/s | İlk çalıştırma; model indirme dahil |
| derlenmiş (`--no-eager`) | 55 s (9.3 s'si derleme) | 268.9 tok/s | CUDA graph ek 0.39 GiB |

Bellek: ağırlıklar + diğer 1.16 GiB, KV önbelleği 3.23 GiB (282.624 token; 2048 token'lık 138 eşzamanlı istek). Bunlar duman testi sayılarıdır, ölçüm (benchmark) değildir; Aşama 1'de düzgün ölçülecek.

Örnek çıktı (eager): `The capital of Turkey is Ankara. It is the capital of the Republic of Turkey. ...`

## Notlar ve sorun giderme

- **`gpu_memory_utilization`:** vLLM varsayılanı 0.9 (8 GB'ın 7.2 GiB'ı), ama Windows yüzünden boş bellek ~6.8 GiB. Bu yüzden 0.6 kullanılıyor. 0.9 ile vLLM'in başlamayı reddetmesi beklenir (denenmedi). Daha yüksek bir değer gerekirse önce `nvidia-smi` ile boş belleğe bakın.
- **Eager ve derlenmiş mod aynı greedy çıktıyı vermeyebilir.** 2026-12-06'da `"Türkiye'nin başkenti"` istemi eager modda `", 巴黎, 19. yüzyılın..."`, derlenmiş modda `", İstanbul'de yer almaktadır..."` ile tamamlandı. Derlenmiş çekirdekler bf16'da sayısal olarak az farklıdır ve olasılıkları birbirine çok yakın tokenlerde argmax değişebilir. **Her deneyin ayar dosyasına `enforce_eager` değeri yazılmalı** ve bir deney içinde değiştirilmemeli.
- **Zararsız uyarılar:**
  - `warning: '_POSIX_C_SOURCE' redefined`: Triton'un C derlemesi sırasında; zararsız.
  - `NVIDIA Confidential Computing not detected: NVML failed: NVMLError_NotSupported`: WSL2'de NVML'in bazı özellikleri yok; zararsız.
  - `FlashInfer top-p/top-k sampling unavailable ... falling back`: örnekleme yedek uygulamaya düşüyor; doğruluk etkilenmez.
  - `You are sending unauthenticated requests to the HF Hub`: isteğe bağlı olarak `hf auth login` ile token tanımlanabilir (daha yüksek indirme sınırı).
- **WSL RAM'i 7.6 GiB.** 0.5B–1.5B modeller için yeterli olmalı; yetmezse Windows'ta `%UserProfile%\.wslconfig` içinde `[wsl2]` altında `memory=` artırılabilir (yapılmadı).
- **Hugging Face önbelleği:** `~/.cache/huggingface`. Başka bir yere taşımak için `HF_HOME` ortam değişkeni.
