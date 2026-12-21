"""Blok-seyrek bandit attention (DSBA) ve aynı çekirdeği kullanan baseline desenleri.

Dizi `block_size` (varsayılan 64) uzunluğunda bloklara bölünür. Her sorgu bloğu i için
`topk_blocks` anahtar bloğu seçilir ve attention yalnız bu bloklarda hesaplanır.
Seçim kuralı `pattern` ile belirlenir:
    bandit   : disjoint LinUCB (baş başına) UCB skoruyla top-k        -> DSBA
    random   : rastgele top-k (makaledeki "w/o Bandit" ablasyonu)
    local    : en yakın k blok (kayan pencere, Local Attention baseline)
    strided  : köşegen + sabit adımlı bloklar (Strided Attention baseline)
    full     : tüm bloklar; PyTorch SDPA ile yoğun attention (Full Attention baseline)
    greedy   : açgözlü içerik seçimi, skor = q̄_i · k̄_j (blok ortalamaları), keşif/öğrenme yok.
               MoBA (Lu vd., 2025) ve NSA'nın seçim dalının aynı çekirdekteki karşılığı.

Bandit bağlamı x_ij (features):
    semantic   : [ q̄_i ⊙ k̄_j ]                    (blok özetlerinin eleman çarpımı)
    positional : [ φ(j - i) ]                       (göreceli blok mesafesi kovaları + yön)
    full       : [ q̄_i ⊙ k̄_j ; φ(j - i) ]          (makale Denk. 5)
    rich       : full + tanh(max_{a,b} q̃_ia·k̃_jb / √D / 4)   (alt-blok merkezleri arası en büyük
                 benzerlik; blok ortalamasının kaçırdığı keskin eşleşmeleri yakalar)
Her birine sabit 1 eklenir. ||x|| ≤ ~1 olacak şekilde ölçeklenir (Teorem 1 varsayımı).

Ödül: r_ij = Σ_{s∈i,t∈j} |p_st · ∂L/∂p_st|  (Bölüm 4.3, ağırlıkla ölçeklenmiş gradyan).
Hook yalnız (B,H,n,k) ödülünü saklar; çözücü güncellemesi backward sonrası açıkça yapılır.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bandit.solver import LinUCBSolver

PATTERNS = ("bandit", "random", "local", "strided", "full", "greedy")
FEATURES = ("full", "semantic", "positional", "rich")
# Göreceli blok mesafesi kovaları (|j-i|): 0,1,2,3-4,5-8,9-16,17-32,33-64,65+
_DIST_EDGES = torch.tensor([0, 1, 2, 3, 5, 9, 17, 33, 65])
N_POS = len(_DIST_EDGES) + 2   # kovalar + yön (önce/sonra)


def block_reward(probs, grad, block_size, topk, kind="saliency"):
    """Blok çifti ödülü. (B,H,n,b,k*b) -> (B,H,n,k)
    saliency : sum |p * dL/dp|   (makaledeki varsayılan; mevcut dikkati ödüllendirir)
    grad     : sum |dL/dp|       (kaybın o bloğa duyarlılığı; mevcut ağırlıktan bağımsız)
    mass     : sum p             (bloğa giden dikkat kütlesi; gradyansız)"""
    B, H, n, b, _ = probs.shape
    if kind == "saliency":
        val = (probs.float() * grad.float()).abs()
    elif kind == "grad":
        val = grad.float().abs()
    elif kind == "mass":
        val = probs.float()
    else:
        raise ValueError(kind)
    return val.view(B, H, n, b, topk, block_size).sum(dim=(3, 5))


def positional_features(i_idx, j_idx):
    """i_idx, j_idx: aynı şekilde blok indeksleri -> (..., N_POS) one-hot özellik."""
    d = j_idx - i_idx
    bucket = torch.bucketize(d.abs(), _DIST_EDGES.to(d.device), right=True) - 1
    oh = F.one_hot(bucket, len(_DIST_EDGES)).float()
    direction = torch.stack([(d < 0).float(), (d > 0).float()], -1)
    return torch.cat([oh, direction], -1) / math.sqrt(2.0)


class BlockBanditAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size=64, topk_blocks=4,
                 pattern="bandit", features="full", causal=False,
                 bandit_alpha=1.0, alpha_decay=0.999, alpha_min=0.05,
                 bandit_gamma=0.99, gamma_mode="fixed", gamma_eta=1.0, gamma_min=0.9,
                 bandit_lambda=1.0, warmup_steps=50, always_local=True, local_window=0, reward="saliency",
                 stride=None, dropout=0.0, ablation_mode=None):
        super().__init__()
        # Geriye uyumluluk: eski ablation_mode adları
        if ablation_mode is not None:
            pattern, bandit_gamma = {
                "none": ("bandit", bandit_gamma), "random": ("random", bandit_gamma),
                "no_dynamic": ("bandit", 1.0), "dense": ("full", bandit_gamma),
                "local": ("local", bandit_gamma), "strided": ("strided", bandit_gamma),
            }[ablation_mode]
            if ablation_mode == "no_dynamic":
                gamma_mode = "fixed"
        assert pattern in PATTERNS and features in FEATURES
        assert embed_dim % num_heads == 0
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.block_size, self.topk_blocks = block_size, topk_blocks
        self.pattern, self.features, self.causal = pattern, features, causal
        self.warmup_steps, self.always_local, self.stride = warmup_steps, always_local, stride
        # local_window = w: |i-j| <= w olan bloklar her zaman seçilir (yerel öncül); kalan bütçeyi
        # desen (bandit) doldurur. Hibrit 'yerel + uyarlanır uzak' tasarım (BigBird benzeri, ama uzak
        # bloklar sabit/rastgele değil bandit ile seçilir).
        self.local_window = local_window
        self.reward_kind = reward

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = dropout
        self.attn_drop = nn.Dropout(dropout)

        d = 1 + (self.head_dim if features in ("full", "semantic", "rich") else 0) \
              + (N_POS if features in ("full", "positional", "rich") else 0) \
              + (1 if features == "rich" else 0)
        self.sub_blocks = 4
        self._maxsim = None
        self.ctx_dim = d
        self.solver = LinUCBSolver(d, heads=num_heads, alpha=bandit_alpha, lambda_reg=bandit_lambda,
                                   gamma=bandit_gamma, gamma_mode=gamma_mode, eta=gamma_eta,
                                   gamma_min=gamma_min, alpha_decay=alpha_decay, alpha_min=alpha_min)
        self.register_buffer("bandit_steps", torch.zeros((), dtype=torch.long))

        self._pending = None
        self.probe = False            # True: yoğun ileri geçiş + tüm blok çiftleri için ödül (pişmanlık ölçümü)
        self.probe_result = None
        self.last_selected = None
        self.last_reward_mean = None
        self.skipped_updates = 0

    # ----------------------------------------------------------------- yardımcılar
    @property
    def in_warmup(self):
        return int(self.bandit_steps) < self.warmup_steps

    @property
    def uses_bandit(self):
        return self.pattern == "bandit"

    def _summary(self, x, vmask):
        """(B,H,n,b,D) -> normalize blok özeti (B,H,n,D), ||·|| = D^{1/4}."""
        s = (x.float() * vmask).sum(3) / vmask.sum(3).clamp_min(1.0)
        return F.normalize(s, dim=-1) * (self.head_dim ** 0.25)

    def _context(self, qs, ks, idx):
        """Seçili (i, idx[..., i, k]) çiftleri için bağlam: (B,H,n,kk,d)."""
        B, H, n, kk = idx.shape
        bi = torch.arange(B, device=idx.device)[:, None, None, None]
        hi = torch.arange(H, device=idx.device)[None, :, None, None]
        parts = []
        ii = torch.arange(n, device=idx.device)[None, None, :, None].expand_as(idx)
        if self.features in ("full", "semantic", "rich"):
            parts.append(qs[:, :, :, None, :] * ks[bi, hi, idx] / math.sqrt(self.head_dim))
        if self.features in ("full", "positional", "rich"):
            parts.append(positional_features(ii, idx))
        if self.features == "rich":
            parts.append(self._maxsim[bi, hi, ii, idx].unsqueeze(-1))
        parts.append(torch.ones(B, H, n, kk, 1, device=idx.device))
        return torch.cat(parts, -1)

    def _sub_block_maxsim(self, qb, kb, valid_b):
        """Alt-blok merkezleri arası en büyük ölçekli benzerlik: (B,H,n,n), tanh ile [-1, 1]."""
        B, H, n, bs, D = qb.shape
        S = self.sub_blocks
        m = valid_b.view(B, 1, n, S, bs // S, 1).float()
        qc = (qb.float().view(B, H, n, S, bs // S, D) * m).sum(4) / m.sum(4).clamp_min(1.0)
        kc = (kb.float().view(B, H, n, S, bs // S, D) * m).sum(4) / m.sum(4).clamp_min(1.0)
        sim = torch.einsum("bhiad,bhjcd->bhijac", qc, kc) / math.sqrt(D)
        return torch.tanh(sim.flatten(-2).amax(-1) / 4.0)

    def _all_pairs_scores(self, qs, ks, n):
        """Tüm (i, j) blok çiftleri için UCB skoru (B,H,n,n)."""
        if self.features == "semantic":
            one = torch.ones_like(qs[..., :1])
            return self.solver.score_pairs(torch.cat([qs / self.head_dim ** 0.5, one], -1),
                                           torch.cat([ks, one], -1))
        B, H = qs.shape[:2]
        idx = torch.arange(n, device=qs.device).expand(B, H, n, n)
        return self.solver.estimate_reward(self._context(qs, ks, idx))

    def _static_scores(self, n, device):
        """local / strided desenleri için sabit öncelik skoru (n,n): büyük = önce seçilir."""
        i = torch.arange(n, device=device)[:, None]
        j = torch.arange(n, device=device)[None, :]
        dist = (i - j).abs().float()
        if self.pattern == "local":
            return -dist
        s = self.stride or max(1, n // max(1, self.topk_blocks))
        on_stride = ((i - j) % s == 0).float()
        return on_stride * 1e4 - dist        # önce adım üzerindeki bloklar, sonra yakınlık

    @torch.no_grad()
    def _select(self, qs, ks, block_valid, n, kk):
        B, H = qs.shape[:2]
        dev = qs.device
        if self.pattern == "bandit" and not (self.training and self.in_warmup):
            scores = self._all_pairs_scores(qs, ks, n).float()
        elif self.pattern in ("local", "strided"):
            scores = self._static_scores(n, dev).expand(B, H, n, n).clone()
        elif self.pattern == "greedy":
            scores = torch.einsum("bhid,bhjd->bhij", qs, ks)
        else:   # random, ya da bandit ısınması (rastgele keşif)
            scores = torch.rand(B, H, n, n, device=dev)
        lo = torch.finfo(scores.dtype).min
        hi = torch.finfo(scores.dtype).max
        scores = scores.masked_fill(~block_valid[:, None, None, :], lo)
        if self.causal:
            fut = torch.ones(n, n, dtype=torch.bool, device=dev).triu(1)
            scores = scores.masked_fill(fut, lo)
        if self.always_local or self.local_window > 0:
            ii = torch.arange(n, device=dev)
            near = (ii[:, None] - ii[None, :]).abs() <= self.local_window
            if self.causal:
                near = near & (ii[None, :] <= ii[:, None])
            scores = scores.masked_fill(near, hi)
        return scores.topk(kk, dim=-1).indices.sort(dim=-1).values

    # --------------------------------------------------------------------- ileri
    def forward(self, x, key_padding_mask=None):
        B, T, C = x.shape
        H, D = self.num_heads, self.head_dim
        if key_padding_mask is None:
            key_padding_mask = torch.ones(B, T, dtype=torch.bool, device=x.device)
        q, k, v = self.qkv(x).view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)    # (B,H,T,D)
        out = self.attend(q, k, v, key_padding_mask)                        # (B,H,T,D)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, C))

    def attend(self, q, k, v, key_padding_mask):
        """Hazır q, k, v (B,H,T,D) üzerinde seçili desenle attention; (B,H,T,D) döndürür.
        Önceden eğitilmiş modellere (ör. BERT) takmak için ayrı tutulur."""
        B, H, T, D = q.shape
        bs = self.block_size
        x = q
        if self.pattern == "full" and not self.probe:
            return self._dense_sdpa(q, k, v, key_padding_mask)

        pad = (-T) % bs
        valid = key_padding_mask
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
            valid = F.pad(valid, (0, pad), value=False)
        Tp = T + pad
        n = Tp // bs
        qb, kb, vb = (t.view(B, H, n, bs, D) for t in (q, k, v))
        valid_b = valid.view(B, n, bs)
        block_valid = valid_b.any(-1)

        with torch.no_grad():
            vm = valid_b[:, None, :, :, None].float()
            qs, ks = self._summary(qb.detach(), vm), self._summary(kb.detach(), vm)
            if self.features == "rich":
                self._maxsim = self._sub_block_maxsim(qb.detach(), kb.detach(), valid_b)
            kk = n if (self.pattern == "full" or self.probe) else min(self.topk_blocks, n)
            if self.probe:
                idx = torch.arange(n, device=x.device).expand(B, H, n, n)
                kk_sel = min(self.topk_blocks, n)
                sel = self._select(qs, ks, block_valid, n, kk_sel)          # bandit'in seçeceği
            else:
                idx = self._select(qs, ks, block_valid, n, kk)
        self.last_selected = (sel if self.probe else idx).detach()

        bi = torch.arange(B, device=x.device)[:, None, None, None]
        hi = torch.arange(H, device=x.device)[None, :, None, None]
        k_sel, v_sel = kb[bi, hi, idx], vb[bi, hi, idx]                     # (B,H,n,kk,bs,D)
        m_sel = valid_b[bi, idx]                                            # (B,H,n,kk,bs)
        m_sel = m_sel.reshape(B, H, n, 1, kk * bs)
        if self.causal:
            qpos = (torch.arange(n, device=x.device)[:, None] * bs
                    + torch.arange(bs, device=x.device)[None, :])           # (n,bs)
            kpos = (idx[..., None] * bs + torch.arange(bs, device=x.device)).reshape(B, H, n, 1, kk * bs)
            m_sel = m_sel & (kpos <= qpos[None, None, :, :, None])

        scores = torch.einsum("bhisd,bhiktd->bhiskt", qb, k_sel) / math.sqrt(D)
        scores = scores.reshape(B, H, n, bs, kk * bs)
        scores = scores.masked_fill(~m_sel, torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)

        if self.training and probs.requires_grad and (self.uses_bandit or self.probe):
            self._register_reward_hook(probs, qs, ks, idx, block_valid, kk,
                                       sel if self.probe else None)

        probs = self.attn_drop(probs)
        out = torch.einsum("bhiskt,bhiktd->bhisd", probs.view(B, H, n, bs, kk, bs), v_sel)
        return out.reshape(B, H, Tp, D)[:, :, :T]

    def _dense_sdpa(self, q, k, v, mask):
        T = q.shape[2]
        attn_mask = mask[:, None, None, :]
        if self.causal:
            attn_mask = attn_mask & torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                              dropout_p=self.dropout if self.training else 0.0)

    # -------------------------------------------------------------------- bandit
    def _register_reward_hook(self, probs, qs, ks, idx, block_valid, kk, sel):
        bs = self.block_size
        p_det = probs.detach()   # döngüsel referans (bellek sızıntısı) olmasın diye

        def hook(grad):
            with torch.no_grad():
                r = block_reward(p_det, grad, bs, kk, self.reward_kind)       # (B,H,n,kk)
                if sel is not None:          # pişmanlık ölçümü: r = tüm çiftlerin oracle ödülü
                    self.probe_result = (r, sel, block_valid)
                else:
                    self._pending = (qs, ks, idx, r, block_valid)
            return None

        probs.register_hook(hook)

    @torch.no_grad()
    def bandit_update(self):
        if self._pending is None:
            return None
        qs, ks, idx, r, block_valid = self._pending
        self._pending = None
        B, H, n, kk = idx.shape
        bi = torch.arange(B, device=idx.device)[:, None, None, None]
        keep = (block_valid[:, None, :, None] & block_valid[bi, idx]).float()
        if self.causal:
            keep = keep * (idx <= torch.arange(n, device=idx.device)[None, None, :, None]).float()
        if float(keep.sum()) == 0:
            return None
        # fp16 + GradScaler: taşma olan adımlarda gradyan inf/NaN olur (GradScaler o adımı atlar).
        # Bu adımın ödülü de geçersizdir; çözücüye yazılırsa A/b kalıcı olarak NaN olur.
        if not bool(torch.isfinite(r).all()):
            self.skipped_updates += 1
            return None
        raw_mean = (r * keep).sum() / keep.sum()
        # Ödül ölçeği gradyan büyüklüğüyle değişir; ortalamaya bölüp durağanlaştırıyoruz.
        rn = r / raw_mean.clamp_min(1e-12)
        self.solver.update(self._context(qs, ks, idx), rn, keep)
        self.bandit_steps.add_(1)
        self.last_reward_mean = float(raw_mean)
        return self.last_reward_mean
