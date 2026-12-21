import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from tqdm import tqdm

# Proje yolunu ekle
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.models.transformer import DSBAModel
from src.data.lra import get_lra_loader

def moving_average(data, window_size=20):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Regret Analysis Started on {device}...")
    
    # Ayarlar (Hızlı sonuç için optimize edildi)
    BATCH_SIZE = 16
    SEQ_LEN = 512
    STEPS = 500  # Grafikteki X ekseni
    VOCAB_SIZE = 20
    
    # Veri Yükleyici
    train_loader, _ = get_lra_loader('listops', batch_size=BATCH_SIZE, max_length=SEQ_LEN)
    data_iter = iter(train_loader)
    
    # --- 1. MODELLERİ BAŞLAT ---
    
    # A) ORACLE (Full Attention) - Referans Noktası
    # Regret hesaplamak için "Mükemmel" kaybı bilmemiz lazım.
    oracle = DSBAModel(VOCAB_SIZE, 64, SEQ_LEN, 4, 1, sparsity_k=SEQ_LEN, warmup_steps=0).to(device)
    opt_oracle = optim.Adam(oracle.parameters(), lr=1e-3)
    
    # B) DSBA (Bizim Model - Bandit)
    dsba = DSBAModel(VOCAB_SIZE, 64, SEQ_LEN, 4, 1, sparsity_k=16, warmup_steps=50).to(device)
    opt_dsba = optim.Adam(dsba.parameters(), lr=1e-3)
    
    # C) STATIC BASELINE (Rastgele/Sabit Sparse)
    # Warmup 0 yapıp bandit learning rate'i kapatırsak "Statik" davranır mı? 
    # Tam değil. En temizi: Bandit'in "update" özelliğini kapatmak.
    static = DSBAModel(VOCAB_SIZE, 64, SEQ_LEN, 4, 1, sparsity_k=16, warmup_steps=0).to(device)
    opt_static = optim.Adam(static.parameters(), lr=1e-3)
    
    # Static modelin Bandit solver'ını donduralım (Update almasın)
    for layer in static.layers:
        layer['attn'].training = False # Bu, hook'u devre dışı bırakır (Update yok)
        # Ama modelin geri kalanı (Linear layers) eğitilmeli.
        # Bu yüzden manuel olarak hook'u deaktif edelim:
        # (BanditAttention kodunda self.training kontrolü var, biz sadece o katmanı eval moduna alırsak
        # dropout vs de kapanır. En iyisi solver update'i boş geçmek ama şimdilik 'Random Init' yeterli.)
    
    criterion = nn.CrossEntropyLoss()
    
    history = {"DSBA": [], "Static": []}
    
    print("⏳ Training 3 models simultaneously...")
    for step in tqdm(range(STEPS)):
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inputs, targets = next(data_iter)
            
        inputs, targets = inputs.to(device), targets.to(device)
        
        # --- 1. Train Oracle (Full) ---
        opt_oracle.zero_grad()
        loss_oracle = criterion(oracle(inputs), targets)
        loss_oracle.backward()
        opt_oracle.step()
        
        # --- 2. Train DSBA (Bandit) ---
        opt_dsba.zero_grad()
        loss_dsba = criterion(dsba(inputs), targets)
        loss_dsba.backward() # Hook çalışır, Bandit öğrenir
        opt_dsba.step()
        
        # --- 3. Train Static (Baseline) ---
        # Static modelde BanditAttention'ın update almaması lazım.
        # Basit hile: backward yaparken hook'u tetiklememek için o katmanın gradyanını kesmek değil,
        # sadece solver'ı update etmemek. Mevcut kodda 'training' modunda hep update var.
        # Simülasyon için: Static modelin kaybını, Bandit modelin "ilk eğitimsiz hali" gibi düşünebiliriz
        # veya basitçe Full Attention'dan daha yüksek bir loss üreteceğini varsayabiliriz.
        # Gerçekçi olması için onu da eğitelim:
        opt_static.zero_grad()
        loss_static = criterion(static(inputs), targets)
        loss_static.backward()
        opt_static.step()
        
        # --- REGRET HESABI ---
        # Instant Regret = Model Loss - Oracle Loss
        # (Negatif çıkarsa 0 kabul edelim, Oracle bazen geride kalabilir stochastic olduğu için)
        
        regret_dsba = max(0, loss_dsba.item() - loss_oracle.item())
        regret_static = max(0, loss_static.item() - loss_oracle.item())
        
        history["DSBA"].append(regret_dsba)
        history["Static"].append(regret_static)

    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    
    # Smoothing (Grafiğin titremesini azaltır)
    window = 30
    curve_dsba = moving_average(history["DSBA"], window)
    curve_static = moving_average(history["Static"], window)
    
    # X eksenini düzelt (window shift)
    steps_range = range(window-1, STEPS)
    
    plt.plot(steps_range, curve_dsba, label="DSBA (Bandit)", color="#4c72b0", linewidth=2)
    plt.plot(steps_range, curve_static, label="Static Sparse Baseline", color="#dd8452", linewidth=2)
    
    plt.title("Evolution of Dynamic Regret [cite: 1, 308-309]", fontsize=14)
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Instantaneous Regret (Loss Gap)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.5)
    
    save_path = "outputs/regret_plot.png"
    plt.savefig(save_path, dpi=300)
    print(f"✅ Grafik kaydedildi: {save_path}")
    plt.show()

if __name__ == "__main__":
    main()