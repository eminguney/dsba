import torch
import torch.nn as nn
from ..layers.attention import BanditAttention

class DSBAModel(nn.Module):
    """
    A simple Transformer Encoder using BanditAttention.
    Includes Learnable Positional Embeddings.
    """
    def __init__(self, vocab_size, embed_dim, seq_len, num_heads, num_layers, sparsity_k, warmup_steps, ablation_mode="none"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(seq_len, embed_dim)
        
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': BanditAttention(embed_dim, num_heads, sparsity_k, warmup_steps=warmup_steps, ablation_mode=ablation_mode),
                'norm1': nn.LayerNorm(embed_dim),
                'ff': nn.Sequential(
                    nn.Linear(embed_dim, 4 * embed_dim),
                    nn.ReLU(),
                    nn.Linear(4 * embed_dim, embed_dim)
                ),
                'norm2': nn.LayerNorm(embed_dim)
            })
            for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.seq_len = seq_len

    def forward(self, x):
        B, T = x.shape
        # Positional Encoding
        positions = torch.arange(0, T, device=x.device).unsqueeze(0)
        x = self.embedding(x) + self.pos_embedding(positions)
        
        # Transformer Blocks
        for layer in self.layers:
            # Attention Block
            attn_out = layer['attn'](x)
            x = layer['norm1'](x + attn_out)
            # Feed Forward Block
            ff_out = layer['ff'](x)
            x = layer['norm2'](x + ff_out)
            
        # Prediction (Last Token for Copy Task, or Mean Pool)
        return self.fc_out(x[:, -1, :])