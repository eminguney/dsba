from src.models.transformer import DSBAModel

model = DSBAModel(
    vocab_size=20, 
    embed_dim=32, 
    seq_len=15, 
    num_heads=2, 
    num_layers=1, 
    sparsity_k=3,
    warmup_steps=50
)
# ... training loop ...