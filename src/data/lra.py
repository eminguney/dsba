"""TRUBA'daki LRA verileri için yükleyiciler.

Veri kökü (varsayılan): /arf/scratch/<kullanici>/dsba_veri  (DSBA_DATA ortam değişkeniyle değişir)
    lra/listops      HF save_to_disk  (Source, Target)      -> 10 sınıf
    lra/imdb         HF save_to_disk  (text, label)         -> 2 sınıf, bayt seviyesi
    lra/cifar10      HF save_to_disk  (img, label)          -> 10 sınıf, gri tonlama 32x32
    lra/pt_ayna/pathfinder_lra.pt, pathx_lra.pt            -> 2 sınıf, piksel+1 tokenları

Ortak kural: pad id = 0, tüm diğer tokenlar >= 1. Tokenize edilmiş tensörler ilk
kullanımda `<veri_kökü>/cache/` altına yazılır; sonraki çalıştırmalar oradan okur.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_ROOT = os.environ.get("DSBA_DATA", "/arf/scratch/<kullanici>/dsba_veri")

LISTOPS_TOKENS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                  "[MIN", "[MAX", "[MED", "[SM", "]"]
LISTOPS_VOCAB = {t: i + 1 for i, t in enumerate(LISTOPS_TOKENS)}   # 0 = pad, 16 = unk

# görev -> (vocab_size, num_classes, varsayılan max_len)
TASK_INFO = {
    "listops": (17, 10, 2048),
    "text": (257, 2, 4096),
    "image": (257, 10, 1024),
    "pathfinder": (257, 2, 1024),
    "pathx": (257, 2, 16384),
    "retrieval": (257, 2, 4096),   # AAN: her örnek 2 belge, belge başına max_len
    "wikitext": (30522, None, 3072),  # WikiText-103, bert-base-uncased WordPiece, ~3K bağlam
}


class TensorDataset_(Dataset):
    def __init__(self, tokens, labels):
        self.tokens, self.labels = tokens, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.tokens[i], self.labels[i]


def _pad(seqs, max_len):
    out = torch.zeros(len(seqs), max_len, dtype=torch.int16)
    for i, s in enumerate(seqs):
        s = s[:max_len]
        out[i, :len(s)] = torch.as_tensor(s, dtype=torch.int16)
    return out


def _cached(name, build):
    path = os.path.join(DATA_ROOT, "cache", name + ".pt")
    if os.path.exists(path):
        # mmap: büyük önbellekler RAM'e tamamen yüklenmesin (1 çekirdeklik işte ~8,5 GB sınır var)
        return torch.load(path, weights_only=True, mmap=True)
    obj = build()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return obj


def _listops(split, max_len):
    from datasets import load_from_disk
    hf = {"train": "train", "val": "validation", "test": "test"}[split]

    def build():
        d = load_from_disk(os.path.join(DATA_ROOT, "lra", "listops"))[hf]
        unk = len(LISTOPS_TOKENS) + 1
        # LRA/S4 kuralı: parantezler atılır (yapı bilgisi [OP ... ] ile korunur)
        seqs = [[LISTOPS_VOCAB.get(t, unk) for t in s.replace("(", " ").replace(")", " ").split()]
                for s in d["Source"]]
        return {"tokens": _pad(seqs, max_len), "labels": torch.tensor(d["Target"], dtype=torch.long)}
    return _cached(f"listops_{split}_{max_len}", build)


def _text(split, max_len):
    from datasets import load_from_disk
    hf = "train" if split == "train" else "test"      # LRA standardı: val = test

    def build():
        d = load_from_disk(os.path.join(DATA_ROOT, "lra", "imdb"))[hf]
        seqs = [np.frombuffer(t.encode("utf-8"), dtype=np.uint8).astype(np.int16) + 1 for t in d["text"]]
        return {"tokens": _pad(seqs, max_len), "labels": torch.tensor(d["label"], dtype=torch.long)}
    return _cached(f"text_{hf}_{max_len}", build)


def _image(split, max_len):
    from datasets import load_from_disk
    hf = "train" if split == "train" else "test"

    def build():
        d = load_from_disk(os.path.join(DATA_ROOT, "lra", "cifar10"))[hf]
        imgs = np.stack([np.asarray(im.convert("L"), dtype=np.int16).reshape(-1) for im in d["img"]])
        return {"tokens": torch.from_numpy(imgs + 1), "labels": torch.tensor(d["label"], dtype=torch.long)}
    return _cached(f"image_{hf}", build)


def _aan_text(field):
    # TSV'de metinler Python bytes temsili olarak duruyor: b'...'
    if len(field) >= 3 and field[:2] in ("b'", 'b"') and field[-1] == field[1]:
        field = field[2:-1]
    return field


def _retrieval(split, max_len):
    fname = {"train": "train", "val": "eval", "test": "test"}[split]

    def build():
        path = os.path.join(DATA_ROOT, "lra", "aan_ayna", "data", "aan", f"new_aan_pairs.{fname}.tsv")
        labels, toks = [], []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 5:
                    continue
                labels.append(int(float(parts[0])))
                for t in parts[3:5]:
                    b = _aan_text(t).encode("utf-8")[:max_len]
                    toks.append(np.frombuffer(b, dtype=np.uint8).astype(np.int16) + 1)
        tok = _pad(toks, max_len).view(len(labels), 2, max_len)
        return {"tokens": tok, "labels": torch.tensor(labels, dtype=torch.long)}
    return _cached(f"retrieval_{split}_{max_len}", build)


def _wikitext(split, max_len):
    """Tüm metni WordPiece ile tokenize edip (max_len + 1) uzunluğunda örtüşmeyen parçalara böler.
    Girdi = ilk max_len token, hedef = bir kaydırılmış dizi (model içinde)."""
    hf = {"train": "train", "val": "validation", "test": "test"}[split]

    def build():
        from datasets import load_from_disk
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.path.join(DATA_ROOT, "models", "bert-base-uncased"))
        lines = load_from_disk(os.path.join(DATA_ROOT, "wikitext103"))[hf]["text"]
        ids = []
        for i in range(0, len(lines), 10000):
            enc = tok(lines[i:i + 10000], add_special_tokens=False)["input_ids"]
            for e in enc:
                ids.extend(e)
        ids = torch.tensor(ids, dtype=torch.int16)
        n = len(ids) // (max_len + 1)
        seqs = ids[: n * (max_len + 1)].view(n, max_len + 1)
        return {"tokens": seqs, "labels": seqs}
    return _cached(f"wikitext_{split}_{max_len}", build)


class _PathfinderDataset:   # .pt dosyasındaki __main__.PathfinderDataset için kabuk sınıf
    pass


_PathfinderDataset.__module__ = "__main__"
_PathfinderDataset.__name__ = _PathfinderDataset.__qualname__ = "PathfinderDataset"


def _pathfinder(task, split):
    fname = "pathfinder_lra.pt" if task == "pathfinder" else "pathx_lra.pt"
    path = os.path.join(DATA_ROOT, "lra", "pt_ayna", fname)
    with torch.serialization.safe_globals([_PathfinderDataset]):
        obj = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    part = obj[split].__dict__
    return {"tokens": part["tokens"], "labels": part["labels"]}   # mmap: RAM'e tamamen yüklenmez


def build_dataset(task, split, max_len=None):
    vocab, ncls, default_len = TASK_INFO[task]
    max_len = max_len or default_len
    if task == "listops":
        d = _listops(split, max_len)
    elif task == "text":
        d = _text(split, max_len)
    elif task == "image":
        d = _image(split, max_len)
    elif task in ("pathfinder", "pathx"):
        d = _pathfinder(task, split)
    elif task == "retrieval":
        d = _retrieval(split, max_len)
    elif task == "wikitext":
        d = _wikitext(split, max_len)
        return TensorDataset_(d["tokens"], d["tokens"])   # dil modeli: y = x
    else:
        raise ValueError(f"Bilinmeyen görev: {task}")
    return TensorDataset_(d["tokens"], d["labels"])


def collate(batch):
    toks = torch.stack([torch.as_tensor(t) for t, _ in batch]).long()
    labels = torch.stack([torch.as_tensor(y) for _, y in batch]).long()
    return toks, labels


class SyntheticDataset(Dataset):
    """Testler için: sabit seed'li rastgele diziler."""

    def __init__(self, n=64, max_len=256, vocab=17, num_classes=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(1, vocab, (n, max_len), generator=g)
        self.labels = self.tokens[:, :8].sum(1) % num_classes

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.tokens[i], self.labels[i]
