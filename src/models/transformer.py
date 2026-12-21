import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers.attention import BlockBanditAttention
from ..layers.external import ExternalAttention

EXTERNAL = ("reformer", "routing")


class Block(nn.Module):
    """Pre-LN Transformer bloğu (uzun dizilerde post-LN'e göre daha kararlı)."""

    def __init__(self, embed_dim, num_heads, ff_mult, dropout, attn_kwargs, max_len=4096):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        if attn_kwargs.get("pattern") in EXTERNAL:
            self.attn = ExternalAttention(embed_dim, num_heads, max_len=max_len, dropout=dropout, **attn_kwargs)
        else:
            self.attn = BlockBanditAttention(embed_dim, num_heads, dropout=dropout, **attn_kwargs)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_mult * embed_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_mult * embed_dim, embed_dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.norm1(x), mask))
        return x + self.drop(self.ff(self.norm2(x)))


class _Backbone(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim, num_heads, num_layers, ff_mult, dropout,
                 pad_id, attn_kwargs):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.layers = nn.ModuleList(
            [Block(embed_dim, num_heads, ff_mult, dropout, attn_kwargs, max_len) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

    def hidden(self, tokens):
        B, T = tokens.shape
        mask = tokens != self.pad_id
        x = self.embedding(tokens) + self.pos_embedding(torch.arange(T, device=tokens.device))[None]
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x), mask

    def attention_layers(self):
        return [layer.attn for layer in self.layers]

    def aux_loss(self):
        """Routing Transformer'ın k-means commitment kaybı (diğer desenlerde 0)."""
        aux = [a.aux_loss for a in self.attention_layers() if getattr(a, "aux_loss", None) is not None]
        return sum(aux) if aux else 0.0

    @torch.no_grad()
    def bandit_update(self):
        vals = [a.bandit_update() for a in self.attention_layers()]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None


class DSBAModel(_Backbone):
    """LRA sınıflandırması: pad'siz ortalama havuzlama + doğrusal başlık.
    retrieval=True: (B, 2, T) girdi, ortak kodlayıcı, [u, v, u*v, u-v] -> MLP (LRA AAN kurulumu)."""

    def __init__(self, vocab_size, num_classes, max_len, embed_dim=64, num_heads=2,
                 num_layers=2, ff_mult=4, dropout=0.1, pad_id=0, retrieval=False, **attn_kwargs):
        super().__init__(vocab_size, max_len, embed_dim, num_heads, num_layers, ff_mult, dropout,
                         pad_id, attn_kwargs)
        self.retrieval = retrieval
        if retrieval:
            self.pair_head = nn.Sequential(
                nn.Linear(4 * embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, num_classes))
        else:
            self.head = nn.Linear(embed_dim, num_classes)

    def encode(self, tokens):
        x, mask = self.hidden(tokens)
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(1) / m.sum(1).clamp_min(1.0)

    def forward(self, tokens):
        if tokens.dim() == 3:
            B = tokens.shape[0]
            z = self.encode(tokens.flatten(0, 1)).view(B, 2, -1)
            u, v = z[:, 0], z[:, 1]
            return self.pair_head(torch.cat([u, v, u * v, u - v], dim=-1))
        return self.head(self.encode(tokens))

    def loss(self, out, y):
        return F.cross_entropy(out.float(), y) + self.aux_loss()


class DSBALM(_Backbone):
    """Nedensel dil modeli (WikiText-103). Girdi (B, T+1) token; ilk T'den sonrakini tahmin eder."""

    def __init__(self, vocab_size, max_len, embed_dim=512, num_heads=8, num_layers=6,
                 ff_mult=4, dropout=0.1, pad_id=0, **attn_kwargs):
        attn_kwargs["causal"] = True
        super().__init__(vocab_size, max_len, embed_dim, num_heads, num_layers, ff_mult, dropout,
                         pad_id, attn_kwargs)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight   # ağırlık paylaşımı
        # Paylaşılan gömme N(0,1) ile başlarsa başlangıç logitleri çok büyük olur (ilk kayıp ~266,
        # ln|V| ≈ 10,3 olmalı) ve eğitim bozulur. Standart dil modeli başlatması: N(0, 0.02).
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()

    def forward(self, tokens):
        x, _ = self.hidden(tokens[:, :-1])
        return self.lm_head(x)

    def loss(self, out, tokens):
        tgt = tokens[:, 1:]
        return F.cross_entropy(out.float().reshape(-1, out.shape[-1]), tgt.reshape(-1),
                               ignore_index=self.pad_id) + self.aux_loss()
