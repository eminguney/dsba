"""DSBA eğitim döngüsü: seed sabitleme, checkpoint + kaldığı yerden devam, loglama,
pişmanlık (regret) ölçümü ve test değerlendirmesi.

- Seed: python/numpy/torch/cuda seed'leri, cudnn deterministik, veri sırası (epoch başına
  seed+epoch permütasyonu) sabit. DataLoader kendi generator'ını kullanır.
- Checkpoint: model (bandit A/b/A_inv/theta, ısınma sayaçları dahil), optimizer, scheduler,
  GradScaler, RNG durumları, epoch/adım, en iyi skor, kümülatif pişmanlık. Atomik yazılır.
- Devam: aynı run klasörüyle tekrar çalıştırınca `ckpt/last.pt` yüklenir, epoch içindeki
  kaldığı batch'ten devam edilir. Slurm SIGUSR1/SIGTERM -> checkpoint + temiz çıkış.
- Log: train.log, metrics.jsonl, TensorBoard; bitişte results.json (tablolar buradan dolar).
"""
import json
import logging
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .data.lra import TASK_INFO, SyntheticDataset, build_dataset, collate
from .models.transformer import DSBALM, DSBAModel


# ----------------------------------------------------------------------------- seed
def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if torch.cuda.is_available() and s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


class ResumableSampler(Sampler):
    def __init__(self, n, seed, shuffle=True):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = list(range(self.n))
        return iter(order[self.start:])

    def __len__(self):
        return self.n - self.start


# -------------------------------------------------------------------------- yardımcı
def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log = logging.getLogger("dsba")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def attn_kwargs(m):
    b = m.get("bandit", {})
    kw = dict(
        block_size=m["block_size"], topk_blocks=m["topk_blocks"],
        pattern=m.get("pattern", "bandit"), features=m.get("features", "full"),
        always_local=m.get("always_local", True), stride=m.get("stride"),
        local_window=m.get("local_window", 0), reward=b.get("reward", "saliency"),
        bandit_alpha=b.get("alpha", 1.0), alpha_decay=b.get("alpha_decay", 0.999),
        alpha_min=b.get("alpha_min", 0.05), bandit_gamma=b.get("gamma", 0.99),
        gamma_mode=b.get("gamma_mode", "fixed"), gamma_eta=b.get("eta", 1.0),
        gamma_min=b.get("gamma_min", 0.9), bandit_lambda=b.get("lambda", 1.0),
        warmup_steps=b.get("warmup_steps", 50))
    if m.get("ablation_mode") not in (None, "none"):
        kw["ablation_mode"] = m["ablation_mode"]
    return kw


def build_model(cfg, vocab, ncls, max_len):
    m = cfg["model"]
    common = dict(embed_dim=m["embed_dim"], num_heads=m["num_heads"], num_layers=m["num_layers"],
                  ff_mult=m.get("ff_mult", 4), dropout=m.get("dropout", 0.1), **attn_kwargs(m))
    if cfg["data"]["task"] == "wikitext":
        return DSBALM(vocab, max_len, **common)
    return DSBAModel(vocab, ncls, max_len, retrieval=cfg["data"]["task"] == "retrieval", **common)


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * p))
    return f


def _metric(model, out, y):
    """(doğru sayısı, örnek/token sayısı)"""
    if isinstance(model, DSBALM):
        tgt = y[:, 1:]
        m = tgt != model.pad_id
        return ((out.argmax(-1) == tgt) & m).sum().item(), m.sum().item()
    return (out.argmax(-1) == y).sum().item(), y.numel()


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, max_batches=None):
    model.eval()
    loss_sum = correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        c, n = _metric(model, out, y)
        loss_sum += model.loss(out, y).item() * n
        correct += c
        total += n
    model.train()
    loss = loss_sum / max(1, total)
    res = {"loss": loss, "acc": 100.0 * correct / max(1, total)}
    if isinstance(model, DSBALM):
        res["ppl"] = math.exp(min(loss, 50))
    return res


# ---------------------------------------------------------------- pişmanlık ölçümü
def _topk_sum(R, k, valid):
    return R.masked_fill(~valid, 0).topk(k, dim=-1).values.sum(-1)


def selection_for(attn, pattern, B, H, n, k, block_valid, device):
    """Aynı katman için başka bir desenin seçeceği bloklar (statik karşılaştırma)."""
    old = attn.pattern
    attn.pattern = pattern
    try:
        dummy = torch.zeros(B, H, n, 1, device=device)
        return attn._select(dummy, dummy, block_valid, n, k)
    finally:
        attn.pattern = old


@torch.no_grad()
def _regret_from(R, sel, block_valid, causal, k):
    """R: (B,H,n,n) oracle blok ödülü; sel: (B,H,n,k). Dönüş: normalize pişmanlık (0 = oracle)."""
    B, H, n, _ = R.shape
    valid = block_valid[:, None, None, :].expand(B, H, n, n)
    if causal:
        valid = valid & torch.ones(n, n, dtype=torch.bool, device=R.device).tril()
    oracle = _topk_sum(R, k, valid)
    got = R.masked_fill(~valid, 0).gather(-1, sel).sum(-1)
    qvalid = block_valid[:, None, :].expand(B, H, n)
    num = (oracle - got)[qvalid].sum()
    den = oracle[qvalid].sum().clamp_min(1e-12)
    return float(num / den)


def regret_probe(model, x, y, scaler, amp_dtype, device, k):
    """Yoğun ileri/geri geçişle tüm blok çiftlerinin ödülünü (oracle) hesaplar ve
    bandit + statik desenlerin seçimlerinin pişmanlığını döndürür. Parametreleri değiştirmez."""
    layers = [a for a in model.attention_layers() if hasattr(a, "probe")]
    if not layers:
        return {}
    for a in layers:
        a.probe, a.probe_result = True, None
    try:
        # fp32 ile (autocast/GradScaler yok): fp16'da ölçeklenmiş gradyan taşıp oracle ödülünü
        # inf/NaN yapıyordu. Ölçüm 2 örnek üzerinde olduğu için fp32 maliyeti küçük.
        with torch.autocast(device.type, enabled=False):
            out = model(x)
            loss = model.loss(out, y)
        loss.backward()
    finally:
        for a in layers:
            a.probe = False
    model.zero_grad(set_to_none=True)
    res = {}
    for li, a in enumerate(layers):
        if a.probe_result is None:
            continue
        R, sel, bv = a.probe_result
        a.probe_result = None
        if not bool(torch.isfinite(R).all()):
            continue
        B, H, n, _ = R.shape
        kk = sel.shape[-1]
        if a.pattern != "full":
            res.setdefault(a.pattern, []).append(_regret_from(R, sel, bv, a.causal, kk))
            # Seçilen blokların köşegene ortalama uzaklığı (C11: göreve göre seyreklik/menzil)
            ii = torch.arange(n, device=sel.device)[None, None, :, None]
            res.setdefault("dist", []).append(float((sel - ii).abs().float().mean()))
        for p in ("random", "local", "strided"):
            if p != a.pattern:
                s = selection_for(a, p, B, H, n, kk, bv, R.device)
                res.setdefault(p, []).append(_regret_from(R, s, bv, a.causal, kk))
    out = {f"regret_{p}": sum(v) / len(v) for p, v in res.items() if p != "dist"}
    if "dist" in res:
        out["sel_block_dist"] = sum(res["dist"]) / len(res["dist"])
    return out


# ---------------------------------------------------------------------------- eğitim
def _datasets(d_cfg):
    task = d_cfg["task"]
    if task == "synthetic":
        L = d_cfg.get("max_len", 256)
        vocab, ncls = 17, 10
        return (SyntheticDataset(d_cfg.get("n_train", 64), L, vocab, ncls, seed=1),
                SyntheticDataset(d_cfg.get("n_val", 32), L, vocab, ncls, seed=2),
                SyntheticDataset(d_cfg.get("n_val", 32), L, vocab, ncls, seed=3), vocab, ncls, L)
    vocab, ncls, L = TASK_INFO[task]
    L = d_cfg.get("max_len") or L
    return (build_dataset(task, "train", L), build_dataset(task, "val", L),
            build_dataset(task, "test", L), vocab, ncls, L)


def train(cfg):
    t_cfg, d_cfg = cfg["train"], cfg["data"]
    run_dir = cfg["run_dir"]
    log = setup_logging(run_dir)
    # Başlatma sayacı: checkpoint yazılmadan art arda çöken koşuları kuyruk atlar (runqueue.py)
    att = os.path.join(run_dir, ".attempts")
    n_att = int(open(att).read() or 0) + 1 if os.path.exists(att) else 1
    open(att, "w").write(str(n_att))
    set_seed(t_cfg["seed"], t_cfg.get("deterministic", True))

    device = torch.device("cuda" if torch.cuda.is_available() and t_cfg.get("device", "cuda") == "cuda" else "cpu")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(t_cfg.get("amp", "none"))
    if device.type == "cpu":
        amp_dtype = None

    train_ds, val_ds, test_ds, vocab, ncls, L = _datasets(d_cfg)
    bsz = t_cfg["batch_size"]
    sampler = ResumableSampler(len(train_ds), t_cfg["seed"], shuffle=True)
    loader_kw = dict(batch_size=bsz, collate_fn=collate, num_workers=d_cfg.get("num_workers", 4),
                     pin_memory=device.type == "cuda")
    gen = lambda: torch.Generator().manual_seed(t_cfg["seed"])  # noqa: E731
    train_loader = DataLoader(train_ds, sampler=sampler, drop_last=True, generator=gen(), **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, generator=gen(), **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, generator=gen(), **loader_kw)
    steps_per_epoch = len(train_ds) // bsz
    total_steps = t_cfg.get("max_steps") or steps_per_epoch * t_cfg["epochs"]

    model = build_model(cfg, vocab, ncls, L).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(t_cfg.get("warmup_steps", 0), total_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    ckpt_dir = os.path.join(run_dir, "ckpt")
    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")
    st = {"step": 0, "epoch": 0, "step_in_epoch": 0, "best": -1e9, "cum_regret": {}, "n_probe": 0,
          "train_time_s": 0.0}
    if t_cfg.get("resume", True) and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)   # RNG durumları CPU ByteTensor kalmalı
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        st.update(ck["state"])
        log.info(f"Devam ediliyor: adım {st['step']}, epoch {st['epoch']}, epoch içi {st['step_in_epoch']}")
    else:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

    is_lm = isinstance(model, DSBALM)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Görev={d_cfg['task']} L={L} vocab={vocab} sınıf={ncls} param={n_params:,} cihaz={device} "
             f"amp={amp_dtype} desen={cfg['model'].get('pattern', 'bandit')} "
             f"özellik={cfg['model'].get('features', 'full')} adım/epoch={steps_per_epoch} toplam={total_steps}")

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(run_dir, "tb"))
    except Exception:
        pass
    mf = open(os.path.join(run_dir, "metrics.jsonl"), "a")

    def log_metrics(d):
        mf.write(json.dumps(d) + "\n")
        mf.flush()
        if tb:
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "step":
                    tb.add_scalar(f"{d.get('split', 'train')}/{k}", v, d["step"])

    def save(path):
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                     "rng": rng_state(), "state": st, "config": cfg}, path)
        open(att, "w").write("0")   # ilerleme var: sayaç sıfırlanır

    stop = {"flag": False}

    def on_signal(signum, frame):
        log.warning(f"Sinyal {signum}: checkpoint alınıp çıkılacak.")
        stop["flag"] = True
    for name in ("SIGUSR1", "SIGTERM"):
        s = getattr(signal, name, None)
        if s is not None:
            try:
                signal.signal(s, on_signal)
            except (ValueError, AttributeError):
                pass

    log_every, eval_every = t_cfg.get("log_every", 50), t_cfg.get("eval_every", 500)
    ckpt_every, probe_every = t_cfg.get("ckpt_every", 500), t_cfg.get("probe_every", 0)
    probe_n = t_cfg.get("probe_batch", 2)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    model.train()
    sync()
    t0, seen, run = time.time(), 0, {"loss": 0.0, "c": 0, "n": 0, "k": 0}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    while st["step"] < total_steps and not stop["flag"]:
        sampler.set_epoch(st["epoch"], start=st["step_in_epoch"] * bsz)
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            if probe_every and st["step"] % probe_every == 0:
                pr = regret_probe(model, x[:probe_n], y[:probe_n], scaler, amp_dtype, device,
                                  cfg["model"]["topk_blocks"])
                if pr:
                    st["n_probe"] += 1
                    for k, v in pr.items():
                        st["cum_regret"][k] = st["cum_regret"].get(k, 0.0) + v
                    log_metrics({"step": st["step"], "split": "probe", **pr,
                                 **{f"cum_{k}": v for k, v in st["cum_regret"].items()},
                                 "n_probe": st["n_probe"]})

            # Gradyan biriktirme: büyük modeller (ör. Reformer, 4K) aynı etkin batch ile belleğe sığsın
            acc = t_cfg.get("grad_accum", 1)
            opt.zero_grad(set_to_none=True)
            outs, losses, rewards = [], [], []
            for xc, yc in zip(x.chunk(acc), y.chunk(acc)):
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    oc = model(xc)
                    lc = model.loss(oc, yc)
                scaler.scale(lc / acc).backward()
                rw = model.bandit_update()
                if rw is not None:
                    rewards.append(rw)
                outs.append(oc.detach())
                losses.append(lc.detach())
            out = torch.cat(outs)
            loss = torch.stack(losses).mean()
            reward = sum(rewards) / len(rewards) if rewards else None
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            st["step"] += 1
            st["step_in_epoch"] += 1

            c, n = _metric(model, out, y)
            run["loss"] += loss.item()
            run["c"] += c
            run["n"] += n
            run["k"] += 1
            seen += x.numel()

            if st["step"] % log_every == 0 or st["step"] == 1:
                sync()
                dt = time.time() - t0
                st["train_time_s"] += dt
                a0 = model.attention_layers()[0]
                slv = getattr(a0, "solver", None)
                m = {"step": st["step"], "epoch": st["epoch"], "split": "train",
                     "loss": run["loss"] / run["k"], "acc": 100.0 * run["c"] / max(1, run["n"]),
                     "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm),
                     "ms_per_step": 1000 * dt / run["k"], "tokens_per_s": seen / max(dt, 1e-9),
                     "bandit_reward": reward}
                if slv is not None and a0.pattern == "bandit":
                    m.update({"bandit_steps": int(a0.bandit_steps), "bandit_alpha": slv.alpha,
                              "bandit_gamma": float(slv.last_gamma), "theta_norm": float(slv.theta.norm())})
                if is_lm:
                    m["ppl"] = math.exp(min(m["loss"], 50))
                if device.type == "cuda":
                    m["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
                log_metrics(m)
                run = {"loss": 0.0, "c": 0, "n": 0, "k": 0}
                seen = 0
                t0 = time.time()

            if st["step"] % eval_every == 0 or st["step"] == total_steps:
                ev = evaluate(model, val_loader, device, amp_dtype, t_cfg.get("eval_batches"))
                score = -ev["loss"] if is_lm else ev["acc"]
                log.info(f"[val] step={st['step']} " + " ".join(f"{k}={v:.4f}" for k, v in ev.items()))
                log_metrics({"step": st["step"], "epoch": st["epoch"], "split": "val", **ev})
                if score > st["best"]:
                    st["best"] = score
                    save(best_path)
                sync()
                t0 = time.time()   # değerlendirme süresi eğitim hızına sayılmasın

            if t_cfg.get("stop_after") and st["step"] >= t_cfg["stop_after"]:
                stop["flag"] = True
            if st["step"] % ckpt_every == 0 or stop["flag"] or st["step"] >= total_steps:
                save(last_path)
            if stop["flag"] or st["step"] >= total_steps:
                break
        else:
            st["epoch"] += 1
            st["step_in_epoch"] = 0
            save(last_path)

    save(last_path)
    results = None
    if st["step"] >= total_steps and t_cfg.get("final_test", True):
        results = final_report(cfg, model, best_path, test_loader, val_loader, device, amp_dtype,
                               st, n_params, log)
    log.info(f"Bitti: adım={st['step']}")
    mf.close()
    if tb:
        tb.close()
    return {"step": st["step"], "best": st["best"], "model": model, "results": results}


def final_report(cfg, model, best_path, test_loader, val_loader, device, amp_dtype, st, n_params, log):
    """En iyi checkpoint'le test kümesini değerlendirir, results.json yazar."""
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    val = evaluate(model, val_loader, device, amp_dtype)
    test = evaluate(model, test_loader, device, amp_dtype)
    mets = [json.loads(l) for l in open(os.path.join(cfg["run_dir"], "metrics.jsonl"))]
    tr = [m for m in mets if m.get("split") == "train" and m["step"] > 1]
    res = {
        "task": cfg["data"]["task"], "pattern": cfg["model"].get("pattern", "bandit"),
        "features": cfg["model"].get("features", "full"), "seed": cfg["train"]["seed"],
        "topk_blocks": cfg["model"]["topk_blocks"], "block_size": cfg["model"]["block_size"],
        "params": n_params, "steps": st["step"], "val": val, "test": test,
        "ms_per_step_median": float(np.median([m["ms_per_step"] for m in tr])) if tr else None,
        "peak_gpu_mem_gb": max([m.get("gpu_mem_gb", 0) for m in tr], default=None),
        "train_time_h": st["train_time_s"] / 3600,
        "mean_regret": {k: v / max(1, st["n_probe"]) for k, v in st["cum_regret"].items()},
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    with open(os.path.join(cfg["run_dir"], "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    log.info(f"[test] " + " ".join(f"{k}={v:.4f}" for k, v in test.items()))
    return res
