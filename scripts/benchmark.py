"""Verimlilik ölçümü (makale C1, C2 / Şekil 2): dizi uzunluğuna göre süre ve bellek.

Her yöntem aynı model gövdesiyle (katman, boyut, baş sayısı aynı) ölçülür:
    full        : yoğun attention, PyTorch SDPA (optimize çekirdek)
    full_naive  : yoğun attention, açık T×T softmax (karesel bellek referansı)
    local       : kayan pencere (k blok)
    strided     : köşegen + adımlı bloklar (k blok)
    dsba        : bandit seçimi (k blok), ısınma sonrası
    random      : rastgele k blok
    reformer    : LSH attention (reformer_pytorch)
    routing     : k-means routing (routing_transformer)

Örnek:
    python scripts/benchmark.py --out /arf/scratch/<kullanici>/dsba_runs/bench/v100.jsonl
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.models.transformer import DSBAModel  # noqa: E402

METHODS = {
    "full": dict(pattern="full"),
    "full_naive": dict(pattern="local", topk_blocks=10 ** 6),
    "local": dict(pattern="local"),
    "strided": dict(pattern="strided"),
    "dsba": dict(pattern="bandit"),
    "random": dict(pattern="random"),
    "reformer": dict(pattern="reformer"),
    "routing": dict(pattern="routing"),
}


def measure(method, T, a):
    torch.cuda.empty_cache()
    kw = dict(block_size=a.block, topk_blocks=a.k, warmup_steps=0)
    kw.update(METHODS[method])
    m = DSBAModel(257, 2, T, embed_dim=a.dim, num_heads=a.heads, num_layers=a.layers,
                  dropout=0.0, **kw).cuda()
    x = torch.randint(1, 257, (a.batch, T), device="cuda")
    y = torch.zeros(a.batch, dtype=torch.long, device="cuda")
    res = {"method": method, "T": T, "batch": a.batch, "layers": a.layers, "dim": a.dim,
           "heads": a.heads, "k": a.k, "block": a.block, "gpu": torch.cuda.get_device_name(0)}

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            out = m(x)
            loss = m.loss(out, y)
        loss.backward()
        m.bandit_update()
        m.zero_grad(set_to_none=True)

    try:
        m.train()
        for _ in range(a.warmup):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for _ in range(a.iters):
            step()
        torch.cuda.synchronize()
        res["train_ms"] = 1000 * (time.time() - t) / a.iters
        res["train_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9

        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(a.warmup):
                m(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            for _ in range(a.iters):
                m(x)
            torch.cuda.synchronize()
        res["infer_ms"] = 1000 * (time.time() - t) / a.iters
        res["infer_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        res["infer_tokens_per_s"] = a.batch * T / (res["infer_ms"] / 1000)
    except torch.OutOfMemoryError:
        res["oom"] = True
    except Exception as e:  # baseline paketleri bazı uzunlukları desteklemeyebilir
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    del m
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.manual_seed(0)
    with open(a.out, "a") as f:
        for T in a.lengths:
            for meth in a.methods:
                r = measure(meth, T, a)
                print(json.dumps(r), flush=True)
                f.write(json.dumps(r) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
