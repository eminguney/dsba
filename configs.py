import os

# Klasörleri garantile
os.makedirs("configs/model", exist_ok=True)
os.makedirs("configs/task", exist_ok=True)

# 1. Model Config (dsba_lra.yaml)
with open("configs/model/dsba_lra.yaml", "w") as f:
    f.write("""name: dsba
embed_dim: 32
num_heads: 2
num_layers: 1
sparsity_k: 3
bandit:
  warmup_steps: 50
  exploration_beta: 0.1
  forgetting_gamma: 0.99
""")

# 2. Task Config (lra_listops.yaml)
with open("configs/task/lra_listops.yaml", "w") as f:
    f.write("""name: listops
max_length: 1000
num_classes: 10
""")

print("✅ Eksik config dosyaları oluşturuldu.")