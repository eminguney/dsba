import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import hydra
from omegaconf import DictConfig
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Proje kök dizinini path'e ekle (Modülleri bulabilmesi için)
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.models.transformer import DSBAModel
from src.data.lra import get_lra_loader

def save_checkpoint(model, optimizer, epoch, acc, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': acc
    }, path)

def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Evaluating", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    acc = 100. * correct / total
    avg_loss = total_loss / len(loader)
    return avg_loss, acc

def visualize_attention(model, loader, device, epoch, save_dir):
    """
    İlk batch'in ilk örneğinin attention haritasını çizer ve kaydeder.
    """
    model.eval()
    inputs, _ = next(iter(loader))
    inputs = inputs[0:1].to(device) # Single sample
    
    with torch.no_grad():
        model(inputs)
        # Modelin ilk katmanının attention probs'larını al
        # (DSBAModel yapısına göre erişim: layers[0].attn.last_attn_probs)
        # last_attn_probs shape: (B, H, T, T)
        attn_map = model.layers[0]['attn'].last_attn_probs[0, 0].cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(attn_map, cmap="viridis")
    plt.title(f"Attention Heatmap - Epoch {epoch}")
    plt.xlabel("Key")
    plt.ylabel("Query")
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"attn_epoch_{epoch}.png"))
    plt.close()

@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(f"🚀 Training Started for Task: {cfg.task.name}")
    print(f"⚙️  Config: Batch={cfg.training.batch_size}, LR={cfg.training.lr}, Sparsity={cfg.model.sparsity_k}")
    
    # 1. Setup
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    
    # 2. Data
    # Task'e göre vocab size belirle (Sentetik/Gerçek duruma göre)
    if cfg.task.name == 'listops':
        vocab_size = 20 # Sentetik veya ListOps standardı
        num_classes = 10
    else:
        vocab_size = 256 # Byte-level text
        num_classes = 2

    train_loader, test_loader = get_lra_loader(
        task_name=cfg.task.name,
        batch_size=cfg.training.batch_size,
        max_length=cfg.task.max_length
    )
    
    # 3. Model
    model = DSBAModel(
        vocab_size=vocab_size,
        embed_dim=cfg.model.embed_dim,
        seq_len=cfg.task.max_length,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        sparsity_k=cfg.model.sparsity_k,
        warmup_steps=cfg.model.bandit.warmup_steps
    ).to(device)
    
    # 4. Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.lr)
    criterion = nn.CrossEntropyLoss()
    
    # 5. Training Loop
    best_acc = 0.0
    
    for epoch in range(cfg.training.epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        MAX_STEPS = 1000  # <<< EKLE (epoch başına kaç iterasyon çalışsın)

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.training.epochs}")
        
        # DEĞİŞİKLİK 1: 'step' sayacını almak için enumerate ekledik
        for step, (inputs, targets) in enumerate(loop):
            if step >= MAX_STEPS:   # <<< EKLE
              break               # <<< EKLE
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward() # Bandit Hook burada tetiklenir!
            
            # Gradient Clipping (Stabilite için önemli)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            # Stats (ÖNCE)
            loss_value = loss.item()
            train_loss += loss_value

            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            loop.set_postfix(loss=loss_value)

            # Sonra bellek temizliği (SONRA)
            if torch.cuda.is_available() and (step % 50 == 0):
                # CUDA varsa anlamlı
                torch.cuda.empty_cache()
        
        # Epoch Sonu Değerlendirme
        train_acc = 100. * correct / total
        val_loss, val_acc = evaluate(model, test_loader, device, criterion)
        
        print(f"Done Epoch {epoch+1}: Train Loss={train_loss/len(train_loader):.4f}, Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
        
        # Görselleştirme (Her 5 epochta bir)
        if epoch % 5 == 0:
            visualize_attention(model, test_loader, device, epoch, "outputs")
        
        # Checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_acc, f"checkpoints/best_model_{cfg.task.name}.pth")
            print(f"🌟 New Best Model Saved! ({val_acc:.2f}%)")

    print("✅ Training Completed.")

if __name__ == "__main__":
    main()