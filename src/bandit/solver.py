"""GPU üzerinde çalışan, unutma faktörlü (non-stationary) disjoint LinUCB çözücüsü.

Makale Bölüm 4.5 ve 5.1:
    Her attention başı (h) kendi istatistiklerini tutar (disjoint LinUCB):
    A_h <- gamma_t * A_h + sum x x^T ,  b_h <- gamma_t * b_h + sum r x
    theta_h = A_h^{-1} b_h
    UCB_h(x) = x^T theta_h + beta_t * sqrt(x^T A_h^{-1} x)

Uyarlanır unutma (Denk. 4.5): gamma_t = exp(-eta * ||c̄_t - c̄_{t-1}||), [gamma_min, 1] aralığında.
Keşif azalması: beta_t = max(beta_min, beta_0 * decay^t).

d küçük olduğundan (≈ head_dim + konumsal özellikler + 1) A^{-1} her güncellemede toplu
Cholesky ile yeniden hesaplanır; Sherman–Morrison ile aynı sonucu daha kararlı verir.
Tüm durum buffer'dır: GPU'da yaşar, state_dict ile checkpoint'e girer.
"""
import math

import torch
import torch.nn as nn


class LinUCBSolver(nn.Module):
    def __init__(self, dim, heads=1, alpha=0.1, lambda_reg=1.0, gamma=0.99,
                 gamma_mode="fixed", eta=1.0, gamma_min=0.9,
                 alpha_decay=1.0, alpha_min=0.0):
        super().__init__()
        assert gamma_mode in ("fixed", "adaptive")
        self.dim, self.heads = dim, heads
        self.alpha0, self.alpha_decay, self.alpha_min = alpha, alpha_decay, alpha_min
        self.gamma, self.gamma_mode, self.eta, self.gamma_min = gamma, gamma_mode, eta, gamma_min
        self.lambda_reg = lambda_reg
        eye = torch.eye(dim).expand(heads, dim, dim).clone()
        self.register_buffer("A", eye * lambda_reg)
        self.register_buffer("b", torch.zeros(heads, dim))
        self.register_buffer("A_inv", eye / lambda_reg)
        self.register_buffer("theta", torch.zeros(heads, dim))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("prev_mean_ctx", torch.zeros(heads, dim))
        self.register_buffer("last_gamma", torch.tensor(float(gamma)))

    @property
    def alpha(self):
        return max(self.alpha_min, self.alpha0 * self.alpha_decay ** int(self.num_updates))

    # ------------------------------------------------------------------ skorlama
    @torch.no_grad()
    def estimate_reward(self, context):
        """context: (B, H, ..., d) -> (B, H, ...). Her baş kendi theta/A_inv'i ile."""
        x = context.to(self.A.dtype)
        shp = x.shape
        x = x.reshape(shp[0], shp[1], -1, self.dim)
        mu = torch.einsum("bhnd,hd->bhn", x, self.theta)
        sig = torch.einsum("bhnd,hde,bhne->bhn", x, self.A_inv, x)
        return (mu + self.alpha * sig.clamp_min(1e-12).sqrt()).reshape(shp[:-1])

    @torch.no_grad()
    def score_pairs(self, qb, kb):
        """Yalnız eleman-çarpım bağlamı (x_ij = qb_i ⊙ kb_j) için N×N×d tensörsüz hızlı yol.
        qb: (B,H,Nq,d), kb: (B,H,Nk,d) -> (B,H,Nq,Nk)."""
        qb, kb = qb.to(self.A.dtype), kb.to(self.A.dtype)
        mu = torch.einsum("bhid,hd,bhjd->bhij", qb, self.theta, kb)
        M = torch.einsum("bhid,hde,bhie->bhide", qb, self.A_inv, qb)
        sig = torch.einsum("bhjd,bhide,bhje->bhij", kb, M, kb)
        return mu + self.alpha * sig.clamp_min(1e-12).sqrt()

    # ------------------------------------------------------------- güncelleme
    @torch.no_grad()
    def update(self, context, reward, weight=None):
        """context: (B, H, ..., d), reward ve weight: (B, H, ...). weight 0 olan satırlar yok sayılır."""
        x = context.to(self.A.dtype)
        B, H = x.shape[:2]
        x = x.reshape(B, H, -1, self.dim)
        r = reward.to(self.A.dtype).reshape(B, H, -1)
        w = torch.ones_like(r) if weight is None else weight.to(self.A.dtype).reshape(B, H, -1)
        cnt = w.sum((0, 2))                                                   # (H,)
        if float(cnt.sum()) == 0:
            return
        XtX = torch.einsum("bhnd,bhne,bhn->hde", x, x, w)
        Xtr = torch.einsum("bhnd,bhn->hd", x, r * w)
        if not (torch.isfinite(XtX).all() and torch.isfinite(Xtr).all()):
            return   # geçersiz veri: istatistikleri bozmamak için atla

        mean_ctx = torch.einsum("bhnd,bhn->hd", x, w) / cnt.clamp_min(1)[:, None]
        if self.gamma_mode == "adaptive" and int(self.num_updates) > 0:
            drift = (mean_ctx - self.prev_mean_ctx).norm(dim=-1)              # (H,)
            g = torch.exp(-self.eta * drift).clamp(self.gamma_min, 1.0)
        else:
            g = torch.full((H,), float(self.gamma), device=x.device, dtype=x.dtype)
        self.prev_mean_ctx.copy_(mean_ctx)
        self.last_gamma.fill_(float(g.mean()))

        self.A.mul_(g[:, None, None]).add_(XtX)
        self.b.mul_(g[:, None]).add_(Xtr)
        eye = torch.eye(self.dim, device=x.device, dtype=x.dtype)
        # Unutma A'yı lambda*I'nın altına düşürmesin
        A_reg = self.A + ((1 - g) * self.lambda_reg)[:, None, None] * eye
        L, info = torch.linalg.cholesky_ex(A_reg)
        if bool((info == 0).all()):
            self.A_inv.copy_(torch.cholesky_inverse(L))
        else:
            self.A_inv.copy_(torch.linalg.pinv(A_reg))
        self.theta.copy_(torch.einsum("hde,he->hd", self.A_inv, self.b))
        self.num_updates.add_(1)
