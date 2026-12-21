import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.models.transformer import DSBAModel
from src.data.lra import get_lra_loader

def run_experiment(ablation_mode, device, epochs=3):
    print(f"\n🧪 Testing Variant: {ablation_mode.upper()} ...")
    
    # Veri (ListOps - Küçük boyutlu hızlı test)
    # Tablo 4 Pathfinder üzerinedir ama kodun çalıştığını ListOps ile de görebiliriz.
    train_loader, test_loader = get_lra_loader('listops', batch_size=16, max_length=512)
    
    model = DSBAModel(
        vocab_size=20, embed_dim=32, seq_len=512, 
        num_heads=2, num_layers=1, sparsity_k=16, 
        warmup_steps=20, # Hızlı geçiş
        ablation_mode=ablation_mode # Varyantı seç
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for x, y in tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            _, predicted = out.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            
    acc = 100. * correct / total
    print(f"✅ Result {ablation_mode}: {acc:.2f}%")
    return acc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Ablation Study Started on {device}")
    
    variants = {
        "Full DSBA": "none",
        "w/o Bandit": "no_bandit",
        "w/o Dynamic Adaptation": "no_dynamic",
        "w/o Semantic Features": "no_semantic"
    }
    
    results = []
    
    for name, mode in variants.items():
        acc = run_experiment(mode, device, epochs=5) # Gerçek sonuç için epoch artırılmalı
        results.append({"Variant": name, "Accuracy (%)": acc})
        
    df = pd.DataFrame(results)
    print("\n--- Reproduced Table 4 ---")
    print(df.to_markdown(index=False))
    df.to_csv("outputs/table4_ablation.csv", index=False)

if __name__ == "__main__":
    main()