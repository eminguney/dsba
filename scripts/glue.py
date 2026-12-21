"""GLUE ince ayarı (makale C14 / Tablo 3): önceden eğitilmiş bert-base-uncased'in her
self-attention katmanı, aynı Q/K/V ağırlıklarını kullanan blok-seyrek attention ile değiştirilir.

    pattern=full    : orijinal BERT (yoğun attention, SDPA)
    pattern=bandit  : DSBA (blok 16, k blok, disjoint LinUCB)
    pattern=local   : aynı k ile kayan pencere (seyrekliğin kendi etkisi için kontrol)

GLUE dizileri kısa (max 128) olduğundan blok boyu 16 kullanılır: 8 blok, k=4 -> %50 seyreklik.

Örnek:
    python scripts/glue.py --task mrpc --pattern bandit --seed 42 --out /arf/scratch/<kullanici>/dsba_runs/glue
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.layers.attention import BlockBanditAttention  # noqa: E402
from src.trainer import set_seed  # noqa: E402

DATA = os.environ.get("DSBA_DATA", "/arf/scratch/<kullanici>/dsba_veri")
TASKS = {  # (metin alanları, sınıf sayısı, doğrulama bölmesi, epoch)
    "mnli": (("premise", "hypothesis"), 3, "validation_matched", 3),
    "qqp": (("question1", "question2"), 2, "validation", 3),
    "sst2": (("sentence", None), 2, "validation", 3),
    "mrpc": (("sentence1", "sentence2"), 2, "validation", 5),
}


class SparseBertSelfAttention(nn.Module):
    """BertSelfAttention yerine geçer; query/key/value ağırlıkları önceden eğitilmiş olandır."""

    def __init__(self, orig, mask_ref, **attn_kw):
        super().__init__()
        self.query, self.key, self.value = orig.query, orig.key, orig.value
        self.h = orig.num_attention_heads
        self.d = orig.attention_head_size
        self.mask_ref = mask_ref
        self.core = BlockBanditAttention(self.h * self.d, self.h, dropout=orig.dropout.p, **attn_kw)
        del self.core.qkv, self.core.out_proj   # kullanılmıyor: projeksiyonlar BERT'inki

    def forward(self, hidden_states, attention_mask=None, *args, **kwargs):
        B, T, _ = hidden_states.shape
        sh = lambda t: t.view(B, T, self.h, self.d).transpose(1, 2)  # noqa: E731
        q, k, v = sh(self.query(hidden_states)), sh(self.key(hidden_states)), sh(self.value(hidden_states))
        out = self.core.attend(q, k, v, self.mask_ref[0])
        return out.transpose(1, 2).reshape(B, T, self.h * self.d), None


def build(task, pattern, block, k, warmup, features="positional", local_window=1):
    from transformers import AutoModelForSequenceClassification
    path = os.path.join(DATA, "models", "bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=TASKS[task][1],
                                                               attn_implementation="eager")
    mask_ref = [None]
    cores = []
    for layer in model.bert.encoder.layer:
        sp = SparseBertSelfAttention(layer.attention.self, mask_ref, block_size=block, topk_blocks=k,
                                     pattern=pattern, warmup_steps=warmup, features=features,
                                     local_window=local_window if pattern == "bandit" else 0)
        layer.attention.self = sp
        cores.append(sp.core)
    return model, mask_ref, cores


def loaders(task, bsz, seed):
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(DATA, "models", "bert-base-uncased"))
    (f1, f2), _, val_split, _ = TASKS[task]
    d = load_from_disk(os.path.join(DATA, "glue", task))

    def enc(split):
        """Parça parça tokenize eder, küçük tamsayı tensörlerinde tutar (MNLI/QQP ~400 bin çift;
        tek seferde tokenize etmek 1 çekirdeklik işin ~8,5 GB RAM sınırını aşıyordu)."""
        ds = d[split]
        n, CH = len(ds), 20000
        ids = torch.zeros(n, 128, dtype=torch.int16)
        tts = torch.zeros(n, 128, dtype=torch.int8)
        for i in range(0, n, CH):
            part = ds[i:i + CH]                  # dict[str, list]
            e = tok(list(part[f1]), list(part[f2]) if f2 else None, truncation=True, max_length=128,
                    padding="max_length", return_tensors="pt")
            ids[i:i + CH] = e["input_ids"].to(torch.int16)
            tts[i:i + CH] = e["token_type_ids"].to(torch.int8)
        y = torch.tensor(list(ds["label"]), dtype=torch.long)
        return torch.utils.data.TensorDataset(ids, tts, y)

    col = lambda batch: tuple(torch.stack(x).long() for x in zip(*batch))  # noqa: E731
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(enc("train"), batch_size=bsz, shuffle=True, generator=g, collate_fn=col, drop_last=True),
            DataLoader(enc(val_split), batch_size=128, shuffle=False, collate_fn=col))


@torch.no_grad()
def evaluate(model, mask_ref, loader, device):
    model.eval()
    preds, labels = [], []
    for ids, tt, y in loader:
        ids, tt = ids.to(device), tt.to(device)
        mask_ref[0] = ids != 0
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, token_type_ids=tt, attention_mask=mask_ref[0].long()).logits
        preds.append(logits.argmax(-1).cpu())
        labels.append(y)
    model.train()
    p, y = torch.cat(preds), torch.cat(labels)
    acc = 100.0 * (p == y).float().mean().item()
    tp = ((p == 1) & (y == 1)).sum().item()
    f1 = 100.0 * 2 * tp / max(1, (p == 1).sum().item() + (y == 1).sum().item())
    return {"acc": acc, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--pattern", default="bandit")
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--features", default="positional")
    ap.add_argument("--local_window", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--out_root", default="/arf/scratch/<kullanici>/dsba_runs")
    a = ap.parse_args()
    set_seed(a.seed, deterministic=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = a.run_name or f"glue_{a.task}_{a.pattern}_b{a.block}_k{a.k}_s{a.seed}"
    out = os.path.join(a.out_root, name)
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "results.json")
    if os.path.exists(res_path):
        print("zaten var:", res_path)
        return

    model, mask_ref, cores = build(a.task, a.pattern, a.block, a.k, a.warmup, a.features, a.local_window)
    model.to(dev)
    tr, va = loaders(a.task, a.bsz, a.seed)
    epochs = a.epochs or TASKS[a.task][3]
    total = epochs * len(tr)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.06 * total)) * max(0.0, (total - s) / total))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    log = open(os.path.join(out, "train.log"), "a")
    best, step, t0 = None, 0, time.time()
    for ep in range(epochs):
        for ids, tt, y in tr:
            ids, tt, y = ids.to(dev), tt.to(dev), y.to(dev)
            mask_ref[0] = ids != 0
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = model(input_ids=ids, token_type_ids=tt, attention_mask=mask_ref[0].long(),
                             labels=y).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            for c in cores:
                c.bandit_update()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 200 == 0:
                log.write(json.dumps({"step": step, "loss": loss.item(), "s": time.time() - t0}) + "\n")
                log.flush()
        ev = evaluate(model, mask_ref, va, dev)
        ev["epoch"] = ep + 1
        log.write(json.dumps(ev) + "\n")
        log.flush()
        print(name, ev, flush=True)
        key = "f1" if a.task in ("mrpc", "qqp") else "acc"
        if best is None or ev[key] > best[key]:
            best = ev
    res = {"task": a.task, "pattern": a.pattern, "block": a.block, "k": a.k, "seed": a.seed,
           "best": best, "train_h": (time.time() - t0) / 3600,
           "sparsity": 1 - a.k / math.ceil(128 / a.block) if a.pattern != "full" else 0.0}
    with open(res_path, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
