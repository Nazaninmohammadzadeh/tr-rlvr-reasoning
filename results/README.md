# Sonuçlar

Her deneyin çıktısı `results/<YYYY-MM-DD>_<deney-adı>/` altına yazılır. Deney bitince aşağıdaki tabloya bir satır eklenir (eskiden yeniye).

| Tarih | Deney | Model | Ana sayı | Dosya yolu |
|---|---|---|---|---|
| 2026-12-07 | Pilot (PILOT, makalede kullanılmaz): 50 aritmetik TR+EN, 10 B tipi TR, n=16 | Qwen2.5-0.5B temel / SimpleRL-Zoo | Aritmetik pass@1 temel→RL: EN 46.6→81.2, TR+TR şablon 0.5→1.1, TR+EN şablon 0.8→10.5 (%); ~7.600 token/s | `results/2026-12-07_pilot/` |
| 2026-12-07 | Pilot v2 (PILOT): ölçüm düzeltmeleri, \boxed satırı, 4096 token, B küme cevaplı; TR sorular TR ve EN şablonla | Qwen2.5-0.5B temel / SimpleRL-Zoo | Aritmetik pass@1 temel→RL: EN 47.9→86.5, TR+TR şablon 0.4→2.1, TR+EN şablon 1.5→8.9 (%); TR+TR pass@8 3.0→14.9; B şans altında; ~5.600 token/s | `results/2026-12-07_pilot_v2/qwen2.5-0.5b/` |
| 2026-12-07 | Pilot v2 (PILOT), aynı ayarlar | Qwen2.5-1.5B temel / SimpleRL-Zoo | Aritmetik pass@1 temel→RL: EN 68.0→96.8, TR+TR şablon 4.4→14.1, TR+EN şablon 7.8→48.4 (%); TR+TR pass@8 28.1→66.4; B şans altında; ~1.400–1.800 token/s | `results/2026-12-07_pilot_v2/qwen2.5-1.5b/` |
