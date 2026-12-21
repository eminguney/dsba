"""Açık kaynak öğrenilen-seyrek baseline'lar için ortak arayüz.

    reformer : reformer_pytorch.LSHSelfAttention (Kitaev vd., 2020), bucket_size = block_size
    routing  : routing_transformer SelfAttention (Roy vd., 2021), k-means pencere = block_size

Her ikisi de BlockBanditAttention ile aynı (x, key_padding_mask) imzasını alır. Bandit
güncellemesi yoktur; Routing'in k-means commitment kaybı `aux_loss` olarak tutulur.
"""
import torch.nn as nn


class ExternalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, pattern, block_size=64, max_len=4096,
                 causal=False, dropout=0.0, n_hashes=4, **_ignored):
        super().__init__()
        self.pattern, self.causal = pattern, causal
        self.aux_loss = None
        if pattern == "reformer":
            from reformer_pytorch import LSHSelfAttention
            self.inner = LSHSelfAttention(dim=embed_dim, heads=num_heads, bucket_size=block_size,
                                          n_hashes=n_hashes, causal=causal, dropout=dropout)
        elif pattern == "routing":
            from routing_transformer.routing_transformer import SelfAttention
            # Başların yarısı yerel pencere, yarısı k-means yönlendirme (paketin önerdiği kurulum)
            self.inner = SelfAttention(dim=embed_dim, depth=1, max_seq_len=max_len, heads=num_heads,
                                       local_attn_heads=num_heads // 2, window_size=block_size,
                                       causal=causal, attn_dropout=dropout, rel_pos_emb=False)
        else:
            raise ValueError(pattern)

    def forward(self, x, key_padding_mask=None):
        if self.pattern == "reformer":
            return self.inner(x, input_mask=key_padding_mask)
        out, aux = self.inner(x, input_mask=key_padding_mask)
        self.aux_loss = aux
        return out

    def bandit_update(self):
        return None
