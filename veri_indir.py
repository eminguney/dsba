"""
DSBA - Veri ve model indirme scripti (internetli bilgisayarda çalıştırılır).

Her şeyi tek bir klasöre indirir. Bu klasör daha sonra rsync ile MareNostrum 5'e taşınır.

Kurulum:
    pip install datasets transformers requests tqdm

Kullanım:
    python veri_indir.py --hedef ./dsba_veri            # hepsini indir
    python veri_indir.py --hedef ./dsba_veri --sadece wikitext glue
    python veri_indir.py --listele                      # neler indirilecek, göster

Seçenekler: wikitext, glue, bert, lra_text, lra_image, lra_release
"""
import argparse
import os
import sys
import tarfile

GLUE_GOREVLERI = ["mnli", "qqp", "sst2", "mrpc"]
LRA_URL = "https://storage.googleapis.com/long-range-arena/lra_release.gz"

ACIKLAMALAR = {
    "wikitext": "WikiText-103 raw (Tablo 2)                    ~0.5 GB",
    "glue": "GLUE: MNLI, QQP, SST-2, MRPC (Tablo 3)          ~1 GB",
    "bert": "bert-base-uncased model + tokenizer (Tablo 3)   ~0.5 GB",
    "lra_text": "LRA Text görevi için IMDB                      ~0.1 GB",
    "lra_image": "LRA Image görevi için CIFAR-10                 ~0.2 GB",
    "lra_release": "LRA resmi arşivi: ListOps, Retrieval (AAN), Pathfinder, Path-X  ~7-8 GB (açılınca daha fazla)",
}


def wikitext(hedef):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    ds.save_to_disk(os.path.join(hedef, "wikitext103"))


def glue(hedef):
    from datasets import load_dataset
    for gorev in GLUE_GOREVLERI:
        print(f"  GLUE/{gorev}")
        ds = load_dataset("nyu-mll/glue", gorev)
        ds.save_to_disk(os.path.join(hedef, "glue", gorev))


def bert(hedef):
    from transformers import AutoModel, AutoTokenizer
    yol = os.path.join(hedef, "models", "bert-base-uncased")
    AutoModel.from_pretrained("google-bert/bert-base-uncased").save_pretrained(yol)
    AutoTokenizer.from_pretrained("google-bert/bert-base-uncased").save_pretrained(yol)


def lra_text(hedef):
    from datasets import load_dataset
    load_dataset("stanfordnlp/imdb").save_to_disk(os.path.join(hedef, "lra", "imdb"))


def lra_image(hedef):
    from datasets import load_dataset
    load_dataset("uoft-cs/cifar10").save_to_disk(os.path.join(hedef, "lra", "cifar10"))


def lra_release(hedef):
    """Büyük dosya: yarıda kalırsa tekrar çalıştırınca kaldığı yerden devam eder."""
    import requests
    from tqdm import tqdm

    klasor = os.path.join(hedef, "lra")
    os.makedirs(klasor, exist_ok=True)
    dosya = os.path.join(klasor, "lra_release.gz")

    mevcut = os.path.getsize(dosya) if os.path.exists(dosya) else 0
    toplam = int(requests.head(LRA_URL, allow_redirects=True).headers.get("Content-Length", 0))

    if toplam and mevcut >= toplam:
        print("  Arşiv zaten tam indirilmiş.")
    else:
        basliklar = {"Range": f"bytes={mevcut}-"} if mevcut else {}
        with requests.get(LRA_URL, headers=basliklar, stream=True, timeout=60) as r:
            r.raise_for_status()
            mod = "ab" if mevcut and r.status_code == 206 else "wb"
            if mod == "wb":
                mevcut = 0
            with open(dosya, mod) as f, tqdm(total=toplam, initial=mevcut, unit="B",
                                            unit_scale=True, desc="  lra_release.gz") as bar:
                for parca in r.iter_content(chunk_size=1 << 20):
                    f.write(parca)
                    bar.update(len(parca))

    isaret = os.path.join(klasor, ".acildi")
    if not os.path.exists(isaret):
        print("  Arşiv açılıyor (uzun sürebilir)...")
        with tarfile.open(dosya, "r:gz") as tar:
            tar.extractall(klasor, filter="data") if sys.version_info >= (3, 12) else tar.extractall(klasor)
        open(isaret, "w").close()


ISLER = {
    "wikitext": wikitext,
    "glue": glue,
    "bert": bert,
    "lra_text": lra_text,
    "lra_image": lra_image,
    "lra_release": lra_release,
}


def main():
    p = argparse.ArgumentParser(description="DSBA veri indirme")
    p.add_argument("--hedef", default="./dsba_veri", help="İndirme klasörü")
    p.add_argument("--sadece", nargs="*", choices=list(ISLER), help="Sadece bunları indir")
    p.add_argument("--listele", action="store_true", help="İndirilecekleri göster ve çık")
    a = p.parse_args()

    secilen = a.sadece or list(ISLER)
    if a.listele:
        for ad in secilen:
            print(f"{ad:12s} {ACIKLAMALAR[ad]}")
        return

    os.makedirs(a.hedef, exist_ok=True)
    os.environ.setdefault("HF_HOME", os.path.join(a.hedef, ".hf_cache"))

    hatalar = []
    for ad in secilen:
        print(f"\n==> {ad}: {ACIKLAMALAR[ad]}")
        try:
            ISLER[ad](a.hedef)
            print(f"    ✓ {ad} tamam")
        except Exception as e:  # bir hata diğerlerini durdurmasın
            print(f"    ✗ {ad} HATA: {e}")
            hatalar.append(ad)

    print("\nÖzet:")
    for ad in secilen:
        print(f"  {'✗' if ad in hatalar else '✓'} {ad}")
    if hatalar:
        print(f"\nTekrar denemek için: python veri_indir.py --hedef {a.hedef} --sadece {' '.join(hatalar)}")
    else:
        print(f"\nHepsi hazır. MN5'e taşımak için (KULLANICI ve PROJE kısmını kendine göre değiştir):")
        print(f"  rsync -avP --exclude .hf_cache {a.hedef}/ KULLANICI@transfer1.bsc.es:/gpfs/projects/PROJE/dsba_veri/")


if __name__ == "__main__":
    main()
