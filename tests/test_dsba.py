"""DSBA birim testleri. GPU varsa GPU'da, yoksa CPU'da çalışır.

    pytest -q tests/test_dsba.py
"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.bandit.solver import LinUCBSolver  # noqa: E402
from src.layers.attention import N_POS, BlockBanditAttention, block_reward, positional_features  # noqa: E402
from src.models.transformer import DSBALM, DSBAModel  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = dict(device=DEV, dtype=torch.double)


# ----------------------------------------------------------------------- çözücü
def test_score_pairs_matches_bruteforce():
    torch.manual_seed(0)
    d, H = 9, 3
    s = LinUCBSolver(d, heads=H, alpha=0.3).to(DEV).double()
    s.update(torch.randn(2, H, 50, d, **DT), torch.rand(2, H, 50, **DT))
    qb, kb = torch.randn(2, H, 5, d, **DT), torch.randn(2, H, 7, d, **DT)
    fast = s.score_pairs(qb, kb)
    slow = s.estimate_reward(qb[:, :, :, None, :] * kb[:, :, None, :, :])
    assert fast.shape == (2, H, 5, 7)
    assert torch.allclose(fast, slow, atol=1e-9)


def test_solver_ridge_inverse_and_disjoint_heads():
    torch.manual_seed(1)
    d, H = 6, 2
    s = LinUCBSolver(d, heads=H, lambda_reg=1.0, gamma=1.0, alpha_decay=1.0).to(DEV).double()
    X = torch.randn(1, H, 200, d, **DT)
    w = torch.randn(H, d, **DT)
    r = torch.einsum("bhnd,hd->bhn", X, w)
    s.update(X[:, :, :100], r[:, :, :100])
    s.update(X[:, :, 100:], r[:, :, 100:])
    for h in range(H):   # her baş yalnız kendi verisinden öğrenir
        A = torch.eye(d, **DT) + X[0, h].T @ X[0, h]
        assert torch.allclose(s.theta[h], torch.linalg.solve(A, X[0, h].T @ r[0, h]), atol=1e-8)
        assert torch.allclose(s.A_inv[h] @ A, torch.eye(d, **DT), atol=1e-8)
    assert s.A.device.type == DEV.type


def test_weights_mask_rows():
    s1 = LinUCBSolver(4, heads=1, gamma=1.0).double()
    s2 = LinUCBSolver(4, heads=1, gamma=1.0).double()
    X, r = torch.randn(1, 1, 10, 4).double(), torch.rand(1, 1, 10).double()
    w = torch.zeros(1, 1, 10).double()
    w[..., :6] = 1
    s1.update(X, r, w)
    s2.update(X[..., :6, :], r[..., :6])
    assert torch.allclose(s1.theta, s2.theta)


def test_adaptive_gamma_and_alpha_decay():
    s = LinUCBSolver(3, heads=1, alpha=1.0, gamma_mode="adaptive", eta=5.0, gamma_min=0.5,
                     alpha_decay=0.5, alpha_min=0.1)
    s.update(torch.ones(1, 1, 4, 3), torch.ones(1, 1, 4))
    s.update(torch.ones(1, 1, 4, 3), torch.ones(1, 1, 4))      # bağlam değişmedi -> gamma = 1
    assert abs(float(s.last_gamma) - 1.0) < 1e-6
    s.update(-torch.ones(1, 1, 4, 3), torch.ones(1, 1, 4))     # büyük kayma -> gamma_min
    assert abs(float(s.last_gamma) - 0.5) < 1e-6
    assert abs(s.alpha - 0.125) < 1e-9 or s.alpha == 0.1


# --------------------------------------------------------------------- attention
def dense_reference(attn, x, mask, causal=False):
    B, T, C = x.shape
    H, D = attn.num_heads, attn.head_dim
    q, k, v = attn.qkv(x).view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
    s = q @ k.transpose(-1, -2) / math.sqrt(D)
    m = mask[:, None, None, :]
    if causal:
        m = m & torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    s = s.masked_fill(~m, float("-inf"))
    return attn.out_proj((torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, T, C))


@pytest.mark.parametrize("T", [256, 200])
@pytest.mark.parametrize("causal", [False, True])
def test_all_blocks_equals_dense(T, causal):
    torch.manual_seed(2)
    attn = BlockBanditAttention(32, 4, block_size=64, topk_blocks=99, causal=causal).to(DEV).double().eval()
    x = torch.randn(2, T, 32, **DT)
    mask = torch.ones(2, T, dtype=torch.bool, device=DEV)
    mask[1, T - 37:] = False
    out, ref = attn(x, mask), dense_reference(attn, x, mask, causal)
    assert torch.allclose(out[0], ref[0], atol=1e-6)
    assert torch.allclose(out[1, :T - 37], ref[1, :T - 37], atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
def test_full_pattern_sdpa_equals_dense(causal):
    torch.manual_seed(3)
    attn = BlockBanditAttention(32, 4, pattern="full", causal=causal).to(DEV).double().eval()
    x = torch.randn(2, 130, 32, **DT)
    mask = torch.ones(2, 130, dtype=torch.bool, device=DEV)
    mask[0, 100:] = False
    out, ref = attn(x, mask), dense_reference(attn, x, mask, causal)
    assert torch.allclose(out[1], ref[1], atol=1e-8)
    assert torch.allclose(out[0, :100], ref[0, :100], atol=1e-8)


@pytest.mark.parametrize("pattern", ["bandit", "random", "local", "strided", "greedy"])
@pytest.mark.parametrize("features", ["full", "semantic", "positional", "rich"])
def test_patterns_select_k_blocks_with_local(pattern, features):
    torch.manual_seed(4)
    attn = BlockBanditAttention(32, 2, block_size=64, topk_blocks=3, warmup_steps=0,
                                pattern=pattern, features=features).to(DEV).eval()
    attn(torch.randn(2, 640, 32, device=DEV))
    idx = attn.last_selected
    assert idx.shape == (2, 2, 10, 3)
    n = torch.arange(10, device=DEV)[None, None, :, None]
    assert (idx == n).any(-1).all()
    if pattern == "local":
        assert ((idx - n).abs() <= 2).all()


def test_causal_never_selects_future():
    attn = BlockBanditAttention(32, 2, block_size=64, topk_blocks=3, warmup_steps=0, causal=True).to(DEV).eval()
    attn(torch.randn(2, 640, 32, device=DEV))
    idx = attn.last_selected
    n = torch.arange(10, device=DEV)[None, None, :, None]
    # gelecekteki bloklar ya seçilmez ya da (erken i'lerde k > i+1 iken) tamamen maskelenir
    assert ((idx <= n) | (n < 2)).all()


def test_positional_features():
    i = torch.tensor([5, 5, 5, 5])
    j = torch.tensor([5, 4, 7, 100])
    p = positional_features(i, j)
    assert p.shape == (4, N_POS)
    assert p.norm(dim=-1).max() <= 1.0 + 1e-6


def test_block_reward_matches_loop():
    torch.manual_seed(5)
    B, H, n, bs, k = 1, 2, 3, 4, 2
    p, g = torch.rand(B, H, n, bs, k * bs), torch.randn(B, H, n, bs, k * bs)
    r = block_reward(p, g, bs, k)
    for j in range(k):
        manual = (p[..., j * bs:(j + 1) * bs] * g[..., j * bs:(j + 1) * bs]).abs().sum((-1, -2))
        assert torch.allclose(r[..., j], manual, atol=1e-6)


@pytest.mark.parametrize("features", ["full", "semantic", "positional", "rich"])
def test_hook_and_update_on_device(features):
    torch.manual_seed(6)
    m = DSBAModel(17, 10, 512, embed_dim=32, num_heads=2, num_layers=2, block_size=64,
                  topk_blocks=2, warmup_steps=1, features=features).to(DEV)
    x = torch.randint(1, 17, (4, 512), device=DEV)
    x[0, 300:] = 0
    A0 = m.layers[0].attn.solver.A.clone()
    for _ in range(3):
        F.cross_entropy(m(x), torch.randint(0, 10, (4,), device=DEV)).backward()
        r = m.bandit_update()
        assert r is not None and math.isfinite(r) and r > 0
    a = m.layers[0].attn
    assert int(a.bandit_steps) == 3 and not a.in_warmup
    assert not torch.allclose(a.solver.A, A0)
    for buf in (a.solver.A, a.solver.A_inv, a.solver.b, a.solver.theta):
        assert buf.device.type == DEV.type and torch.isfinite(buf).all()
    assert a._pending is None


def test_lm_and_retrieval_models():
    torch.manual_seed(7)
    lm = DSBALM(100, 256, embed_dim=32, num_heads=2, num_layers=1, block_size=64, topk_blocks=2,
                warmup_steps=0).to(DEV)
    x = torch.randint(1, 100, (2, 257), device=DEV)
    out = lm(x)
    assert out.shape == (2, 256, 100)
    lm.loss(out, x).backward()
    assert lm.bandit_update() is not None
    # nedensellik: gelecekteki token değişince önceki çıktılar değişmemeli
    lm.eval()
    x2 = x.clone()
    x2[:, 200:] = 5
    assert torch.allclose(lm(x)[:, :190], lm(x2)[:, :190], atol=1e-5)

    m = DSBAModel(257, 2, 512, embed_dim=32, num_heads=2, num_layers=1, block_size=64,
                  topk_blocks=2, warmup_steps=0, retrieval=True).to(DEV)
    xr = torch.randint(1, 257, (3, 2, 512), device=DEV)
    assert m(xr).shape == (3, 2)


def test_regret_probe_zero_for_oracle_selection():
    from src.trainer import _regret_from
    R = torch.rand(1, 2, 6, 6)
    bv = torch.ones(1, 6, dtype=torch.bool)
    oracle_sel = R.topk(2, -1).indices
    assert abs(_regret_from(R, oracle_sel, bv, False, 2)) < 1e-6
    worst = (-R).topk(2, -1).indices
    assert _regret_from(R, worst, bv, False, 2) > 0


def test_regret_probe_runs_and_leaves_params():
    from src.trainer import regret_probe
    torch.manual_seed(8)
    m = DSBAModel(17, 10, 512, embed_dim=32, num_heads=2, num_layers=2, block_size=64,
                  topk_blocks=2, warmup_steps=0).to(DEV).train()
    before = [p.detach().clone() for p in m.parameters()]
    x, y = torch.randint(1, 17, (2, 512), device=DEV), torch.randint(0, 10, (2,), device=DEV)
    res = regret_probe(m, x, y, torch.amp.GradScaler(DEV.type, enabled=False), None, DEV, 2)
    assert set(res) == {"regret_bandit", "regret_random", "regret_local", "regret_strided", "sel_block_dist"}
    assert all(0 <= v <= 1 + 1e-6 for k, v in res.items() if k.startswith("regret"))
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))
    assert all(p.grad is None for p in m.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU gerekli")
def test_memory_is_near_linear():
    def peak(T):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = DSBAModel(257, 2, T, embed_dim=64, num_heads=2, num_layers=1,
                      block_size=64, topk_blocks=4, warmup_steps=0).cuda()
        x = torch.randint(1, 257, (2, T), device="cuda")
        base = torch.cuda.memory_allocated()
        F.cross_entropy(m(x), torch.zeros(2, dtype=torch.long, device="cuda")).backward()
        m.bandit_update()
        return torch.cuda.max_memory_allocated() - base
    p1, p4 = peak(2048), peak(8192)
    assert p4 / p1 < 6, f"bellek oranı {p4 / p1:.1f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU gerekli")
def test_no_memory_leak_across_steps():
    import gc
    gc.disable()
    try:
        m = DSBAModel(17, 10, 1024, embed_dim=32, num_heads=2, num_layers=2,
                      block_size=64, topk_blocks=4, warmup_steps=0).cuda()
        opt = torch.optim.AdamW(m.parameters())
        x = torch.randint(1, 17, (8, 1024), device="cuda")
        y = torch.randint(0, 10, (8,), device="cuda")
        mem = []
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(x), y).backward()
            m.bandit_update()
            opt.step()
            torch.cuda.synchronize()
            mem.append(torch.cuda.memory_allocated())
        assert mem[-1] - mem[3] < 1e6, f"bellek artıyor: {mem}"
    finally:
        gc.enable()


# ------------------------------------------------------- seed / checkpoint / devam
def _cfg(run_dir, max_steps, stop_after=None, probe_every=0):
    return {
        "run_dir": str(run_dir),
        "data": {"task": "synthetic", "max_len": 256, "n_train": 64, "n_val": 16, "num_workers": 0},
        "model": {"embed_dim": 32, "num_heads": 2, "num_layers": 1, "dropout": 0.1,
                  "block_size": 64, "topk_blocks": 2, "bandit": {"warmup_steps": 2}},
        "train": {"seed": 7, "device": "cpu", "amp": "none", "batch_size": 8, "lr": 1e-3,
                  "epochs": 3, "max_steps": max_steps, "warmup_steps": 2, "log_every": 100,
                  "eval_every": 1000, "ckpt_every": 1000, "resume": True, "stop_after": stop_after,
                  "probe_every": probe_every},
    }


def test_seed_reproducible(tmp_path):
    from src.trainer import train
    a = train(_cfg(tmp_path / "a", 5))["model"].state_dict()
    b = train(_cfg(tmp_path / "b", 5))["model"].state_dict()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_resume_matches_continuous(tmp_path):
    from src.trainer import train
    full = train(_cfg(tmp_path / "full", 12, probe_every=3))
    train(_cfg(tmp_path / "part", 12, stop_after=5, probe_every=3))
    resumed = train(_cfg(tmp_path / "part", 12, probe_every=3))
    for k, v in full["model"].state_dict().items():
        assert torch.allclose(v.float(), resumed["model"].state_dict()[k].float(), atol=1e-6), k
    assert resumed["results"] is not None and "test" in resumed["results"]
    assert resumed["results"]["mean_regret"]


def test_nonfinite_reward_is_skipped():
    """fp16 taşmasında gelen inf/NaN gradyan çözücüyü bozmamalı (TRUBA'da görülen hata)."""
    torch.manual_seed(9)
    m = DSBAModel(17, 10, 256, embed_dim=32, num_heads=2, num_layers=1, block_size=64,
                  topk_blocks=2, warmup_steps=0).to(DEV)
    x = torch.randint(1, 17, (2, 256), device=DEV)
    F.cross_entropy(m(x), torch.zeros(2, dtype=torch.long, device=DEV)).backward()
    a = m.layers[0].attn
    qs, ks, idx, r, bv = a._pending
    a._pending = (qs, ks, idx, r * float("inf"), bv)
    A0 = a.solver.A.clone()
    assert m.bandit_update() is None
    assert torch.equal(a.solver.A, A0) and a.skipped_updates == 1
    assert torch.isfinite(a.solver.theta).all()
    s = LinUCBSolver(3, heads=1)
    s.update(torch.full((1, 1, 2, 3), float("nan")), torch.ones(1, 1, 2))
    assert torch.isfinite(s.theta).all() and int(s.num_updates) == 0


def test_local_window_forces_neighbors():
    attn = BlockBanditAttention(32, 2, block_size=64, topk_blocks=5, warmup_steps=0, local_window=1).to(DEV).eval()
    attn(torch.randn(1, 640, 32, device=DEV))
    idx = attn.last_selected
    for i in range(10):
        for j in (i - 1, i, i + 1):
            if 0 <= j < 10:
                assert (idx[0, :, i] == j).any(-1).all()


def test_greedy_picks_most_similar_block():
    torch.manual_seed(10)
    attn = BlockBanditAttention(16, 1, block_size=64, topk_blocks=2, pattern="greedy", always_local=False).to(DEV).eval()
    qs = torch.randn(1, 1, 5, 16, device=DEV)
    ks = torch.randn(1, 1, 5, 16, device=DEV)
    idx = attn._select(qs, ks, torch.ones(1, 5, dtype=torch.bool, device=DEV), 5, 2)
    ref = (qs[0, 0] @ ks[0, 0].T).topk(2, -1).indices.sort(-1).values
    assert torch.equal(idx[0, 0], ref)


@pytest.mark.parametrize("kind", ["saliency", "grad", "mass"])
def test_reward_kinds(kind):
    torch.manual_seed(11)
    p, g = torch.rand(1, 1, 2, 4, 8), torch.randn(1, 1, 2, 4, 8)
    r = block_reward(p, g, 4, 2, kind)
    ref = {"saliency": (p * g).abs(), "grad": g.abs(), "mass": p}[kind]
    assert torch.allclose(r[..., 0], ref[..., :4].sum((-1, -2)), atol=1e-6)
    m = DSBAModel(17, 10, 256, embed_dim=32, num_heads=2, num_layers=1, block_size=64,
                  topk_blocks=2, warmup_steps=0, reward=kind).to(DEV)
    F.cross_entropy(m(torch.randint(1, 17, (2, 256), device=DEV)), torch.zeros(2, dtype=torch.long, device=DEV)).backward()
    assert m.bandit_update() is not None
