"""DSBA eğitimi.

Örnek:
    python scripts/train.py --config configs/listops.yaml
    python scripts/train.py --config configs/listops.yaml train.max_steps=200 run_name=deneme
Aynı run_name ile tekrar çalıştırınca son checkpoint'ten devam eder.
"""
import argparse
import os
import sys

from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.trainer import train  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs="*", help="anahtar=değer (OmegaConf dotlist)")
    a = p.parse_args()

    base = OmegaConf.load(os.path.join(os.path.dirname(a.config), "base.yaml"))
    cfg = OmegaConf.merge(base, OmegaConf.load(a.config), OmegaConf.from_dotlist(a.overrides))
    if not cfg.get("run_name"):
        cfg.run_name = f"{cfg.data.task}_s{cfg.train.seed}"
    cfg.run_dir = os.path.join(cfg.get("out_root", "runs"), cfg.run_name)
    train(OmegaConf.to_container(cfg, resolve=True))


if __name__ == "__main__":
    main()
