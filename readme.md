# Dynamic Sparse Bandit-Attention (DSBA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25490871.svg)](https://doi.org/10.5281/zenodo.25490871)

Bu proje, Transformer mimarisindeki self-attention mekanizmasını Online Bandit algoritmalarıyla optimize etmeyi amaçlayan DSBA framework'ünün PyTorch implementasyonudur.

## Kurulum
```bash
pip install -r requirements.txt
```
Komutlar proje kök dizininden çalıştırılır (ör. `python scripts/train_lra.py`).

## Veri
Veri setleri depoya dahil değildir (boyut ve üçüncü taraf lisansları nedeniyle). Long Range Arena, WikiText-103 ve GLUE verilerini indirmek için:
```bash
python veri_indir.py --listele
python veri_indir.py --hedef ./dsba_veri
```
LRA dosyaları `data/raw/lra_release/` altına yerleştirilir.

## Yapı
| Klasör | İçerik |
|---|---|
| `src/` | model, bandit (LinUCB), attention katmanları, trainer |
| `scripts/` | eğitim, benchmark, ablasyon ve şekil betikleri |
| `configs/` | Hydra yapılandırmaları |
| `slurm/`, `queues/` | HPC (TRUBA) iş betikleri ve deney kuyrukları |
| `analysis/` | sonuç not defterleri ve `runs.zip` (225 koşunun config/metrik/sonuç dosyaları; kullanmadan önce `unzip analysis/runs.zip -d analysis/`) |
| `tests/` | birim testleri (`pytest tests/`) |
| `legacy_v1/` | eski sürüm (arşiv) |

## Atıf
Bu yazılımı kullanırsanız lütfen `CITATION.cff` dosyasındaki bilgiyle veya Zenodo DOI'si ile atıf yapın.

## Lisans
MIT, bkz. `LICENSE`.
