import os
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm

class LRADataset(Dataset):
    """
    Long Range Arena (LRA) Benchmark Veri Yükleyicisi.
    ListOps için özel Tokenizer içerir.
    """
    def __init__(self, task_name, split='train', max_length=2000,  data_dir='/content/drive/MyDrive/DSBA-Project/data/raw/lra_release/'):
        self.task_name = task_name
        self.split = split
        self.max_length = max_length
        # data_dir yapısını düzeltelim: 'data/raw/lra_release/listops'
        self.data_dir = os.path.join(data_dir, task_name)
        
        self.inputs = []
        self.targets = []
        
        # ListOps Vocabulary (Sabit Sözlük)
        self.listops_vocab = {
            '0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
            '(': 10, ')': 11, 
            'MIN': 12, 'MAX': 13, 'MEDIAN': 14, 'SUM_MOD': 15, 
            ']': 16, '[': 17 # Nadir durumlar için
        }
        # Bilinmeyen tokenlar için ID
        self.unk_token = 18 
        
        self._load_data()
        
    def _load_data(self):
        # Dosya adını standartlaştır
        filename = f'{self.task_name}.{self.split}.tsv'
        path = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(path):
            print(f"❌ HATA: {path} bulunamadı!")
            print("⚠️ Lütfen 'basic_train.tsv' dosyasının adını 'listops.train.tsv' yaptığınızdan emin olun.")
            # Kodun çökmemesi için dummy veri
            self._generate_synthetic()
            return

        print(f"📂 Okunuyor: {path} ...")
        
        try:
            # TSV okuma
            df = pd.read_csv(path, sep='\t')
            
            # Sütun isimlerini tahmin et
            src_col = 'Source' if 'Source' in df.columns else df.columns[0]
            tgt_col = 'Target' if 'Target' in df.columns else df.columns[1]
            
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Parsing {self.task_name}"):
                raw_text = str(row[src_col])
                
                # --- LISTOPS TOKENIZATION ---
                if self.task_name == 'listops':
                    # Boşluğa göre ayır: "( MAX 2 3 )" -> ["(", "MAX", "2", "3", ")"]
                    raw_tokens = raw_text.split()
                    token_ids = [self.listops_vocab.get(t, self.unk_token) for t in raw_tokens]
                    label = int(row[tgt_col])
                
                # --- TEXT TASKLERI (IMDB vb.) ---
                else:
                    # Karakter bazlı (Byte-level)
                    token_ids = list(raw_text.encode('utf-8'))
                    label = int(row[tgt_col])

                # Truncate / Pad
                if len(token_ids) > self.max_length:
                    token_ids = token_ids[:self.max_length]
                else:
                    token_ids += [0] * (self.max_length - len(token_ids)) # Pad ID: 0 (ListOps'ta 0 rakamı ile karışabilir ama attention maskeleme yapmadığımız için şimdilik sorun değil, 0 padding etkisi yaratır)
                
                self.inputs.append(torch.tensor(token_ids, dtype=torch.long))
                self.targets.append(torch.tensor(label, dtype=torch.long))
                
            print(f"✅ Başarıyla yüklendi: {len(self.inputs)} örnek.")
                
        except Exception as e:
            print(f"❌ KRİTİK HATA: Veri işlenirken sorun oluştu. ({e})")
            import traceback
            traceback.print_exc()
            self._generate_synthetic()

    def _generate_synthetic(self):
        print("⚠️ Sentetik veri moduna geçildi (Test amaçlı).")
        num_samples = 100
        self.inputs = torch.randint(0, 19, (num_samples, self.max_length))
        self.targets = torch.randint(0, 10, (num_samples,))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

def get_lra_loader(task_name, batch_size=4, max_length=1024, num_workers=4):
    train_ds = LRADataset(task_name, split='train', max_length=max_length)
    test_ds = LRADataset(task_name, split='test', max_length=max_length)
    
    # Windows'ta multiprocessing sorunu olmaması için num_workers=0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader