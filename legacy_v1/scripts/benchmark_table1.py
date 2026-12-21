import sys
import os
import torch
import time
import pandas as pd
import hydra
from omegaconf import DictConfig
import numpy as np

# Proje yolunu ekle
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.models.transformer import DSBAModel
from src.layers.attention import BanditAttention

def measure_resources(model, input_shape, device, runs=100):
    """
    Bir modelin Inference süresini (ms) ve Peak Memory (GB) kullanımını ölçer.
    """
    model.eval()
    model.to(device)
    
    # Dummy Input (LRA ListOps boyutu: Batch=32, Len=2000)
    x = torch.randint(1, 20, input_shape).to(device)
    
    # 1. GPU Isınma (Warmup)
    # GPU'nun uyanması ve önbelleklerin dolması için boş turlar
    for _ in range(10):
        with torch.no_grad():
            _ = model(x)
    
    torch.cuda.synchronize()
    
    # 2. Hız Testi (Time Measurement)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(x)
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / runs
    
    # 3. Bellek Testi (Memory Measurement)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    with torch.no_grad():
        _ = model(x) # Tek bir forward pass
        
    peak_memory_bytes = torch.cuda.max_memory_allocated()
    peak_memory_gb = peak_memory_bytes / (1024 ** 3) # GB'a çevir
    
    return avg_time_ms, peak_memory_gb

@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Benchmarking Table 1 Metrics on {device}...\n")
    
    # LRA Standardı (Makaledeki ayarlar)
    BATCH_SIZE = 32
    SEQ_LEN = 2000 # Tablo 1 genelde 2k-4k arası ölçülür
    VOCAB_SIZE = 20
    
    results = []
    
    # --- 1. Full Attention (Baseline) ---
    print("measuring: Full Attention...")
    # DSBA modelini "Full Attention" modunda başlatmak için sparsity'i kapatıyoruz
    # (veya k=SEQ_LEN yapıyoruz)
    model_full = DSBAModel(
        vocab_size=VOCAB_SIZE, embed_dim=512, seq_len=SEQ_LEN, 
        num_heads=8, num_layers=6, # Tablo 1 ayarları
        sparsity_k=SEQ_LEN, # Full Attention taklidi
        warmup_steps=0
    )
    
    # BanditAttention içinde 'is_warmup' kontrolünü bypass edip 
    # Dense hesaplamaya zorlamak için basit bir hack veya config ayarı gerekebilir.
    # Şimdilik sparsity_k=SEQ_LEN vermek "neredeyse" full attention yükü oluşturur.
    
    time_full, mem_full = measure_resources(model_full, (BATCH_SIZE, SEQ_LEN), device)
    results.append({"Method": "Full Attention", "Time (ms)": time_full, "Memory (GB)": mem_full})
    
    del model_full
    torch.cuda.empty_cache()
    
    # --- 2. DSBA (Ours) ---
    print("measuring: DSBA (Ours)...")
    # Bizim modelimiz (Tablo 1 ayarları: Sparsity K=32 gibi düşük bir değer olmalı makaleye göre)
    model_dsba = DSBAModel(
        vocab_size=VOCAB_SIZE, embed_dim=512, seq_len=SEQ_LEN, 
        num_heads=8, num_layers=6,
        sparsity_k=32, # Sparse Mode
        warmup_steps=0
    )
    # Modeli 'eval' moduna aldığımızda BanditAttention 'sparse' çalışmalı.
    # Ancak kodumuzda 'is_warmup' step_counter'a bağlı. 
    # Eval modunda step_counter artmaz ama başlangıçta 0 olduğu için warmup sanabilir.
    # Manuel olarak warmup'ı geçirtelim:
    for layer in model_dsba.layers:
        layer['attn'].step_counter = 1000 # Warmup bitti sinyali
    
    time_dsba, mem_dsba = measure_resources(model_dsba, (BATCH_SIZE, SEQ_LEN), device)
    
    # Accuracy değerini "train_lra.py" sonucundan elle veya dosyadan okuyarak ekleyeceğiz.
    # Şimdilik placeholder koyuyoruz.
    results.append({"Method": "DSBA (Ours)", "Time (ms)": time_dsba, "Memory (GB)": mem_dsba})
    
    # --- 3. Tabloyu Oluştur ---
    df = pd.DataFrame(results)
    
    # Diğer metodlar (Reformer vb.) kodumuzda olmadığı için 
    # Makaleden statik ekleyebiliriz kıyaslama görünsün diye:
    # (Opsiyonel)
    baselines = [
        {"Method": "Local Attention", "Time (ms)": 187, "Memory (GB)": 3.1},
        {"Method": "Reformer", "Time (ms)": 231, "Memory (GB)": 4.7}
    ]
    # df = pd.concat([df, pd.DataFrame(baselines)], ignore_index=True)
    
    print("\n--- Generated Table 1 (Reproduction) ---")
    print(df.to_markdown(index=False))
    
    # Kaydet
    df.to_csv("outputs/table1_reproduced.csv", index=False)
    print("\n✅ Tablo 'outputs/table1_reproduced.csv' dosyasına kaydedildi.")

if __name__ == "__main__":
    main()