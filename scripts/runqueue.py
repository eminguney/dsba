"""Basit iş kuyruğu: çalıştırma listesi + kilitler. Slurm işçileri (slurm/worker.slurm) bunu kullanır.

    python scripts/runqueue.py add <kuyruk.txt> <config> [anahtar=değer ...]   # satır ekler
    python scripts/runqueue.py claim <kuyruk.txt>                             # sıradaki işi kilitler, satırı yazar
    python scripts/runqueue.py status <kuyruk.txt>

Her satır: "<config> <override...>" ve içinde run_name=... olmalı. Bir çalıştırma, run klasöründe
results.json varsa bitmiş sayılır. Kilit <run>/.lock dosyasıdır ve kilitleyen Slurm iş numarasını
içerir; o iş artık kuyrukta değilse kilit bayat sayılır ve başka işçi devralır (checkpoint'ten devam).
"""
import os
import subprocess
import sys

OUT = "/arf/scratch/<kullanici>/dsba_runs"


def run_dir(line):
    toks = line.split()
    if "--run_name" in toks:                       # glue satırları
        return os.path.join(OUT, toks[toks.index("--run_name") + 1])
    name = [t.split("=", 1)[1] for t in toks if t.startswith("run_name=")][0]
    root = [t.split("=", 1)[1] for t in line.split() if t.startswith("out_root=")]
    return os.path.join(root[0] if root else OUT, name)


def lines(qfile):
    with open(qfile) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def alive_jobs():
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                             capture_output=True, text=True, timeout=60).stdout
        return set(out.split())
    except Exception:
        return None


def claim(qfile):
    me = os.environ.get("SLURM_JOB_ID", "local")
    alive = alive_jobs()
    for line in lines(qfile):
        try:
            got = _try_claim(line, me, alive)
        except Exception as e:      # tek bir bozuk satır/klasör tüm kuyruğu durdurmasın
            print(f"atlandı ({e}): {line}", file=sys.stderr)
            continue
        if got:
            return got
    return None


def _try_claim(line, me, alive):
    d = run_dir(line)
    if os.path.islink(d) and not os.path.exists(d):
        os.remove(d)                # hedefi olmayan sembolik bağ: kaldır, sıfırdan çalışsın
    if True:
        if os.path.exists(os.path.join(d, "results.json")):
            return None
        fails = os.path.join(d, ".fails")
        if os.path.exists(fails) and int(open(fails).read() or 0) >= 3:
            return None       # 3 kez çöktü: elle bakılana kadar atla
        att = os.path.join(d, ".attempts")
        if os.path.exists(att) and int(open(att).read() or 0) >= 3:
            return None       # checkpoint yazamadan 3 kez başlatıldı: atla
        os.makedirs(d, exist_ok=True)
        lock = os.path.join(d, ".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode())
            os.close(fd)
            return line
        except FileExistsError:
            owner = open(lock).read().strip()
            if alive is not None and owner not in alive and owner != me:
                os.replace(lock, lock + ".stale")      # bayat kilit: devral
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, me.encode())
                    os.close(fd)
                    return line
                except FileExistsError:
                    return None
            return None


def main():
    cmd, qfile = sys.argv[1], sys.argv[2]
    if cmd == "add":
        with open(qfile, "a") as f:
            f.write(" ".join(sys.argv[3:]) + "\n")
    elif cmd == "claim":
        line = claim(qfile)
        if line:
            print(line)
    elif cmd == "fail":
        f = os.path.join(run_dir(" ".join(sys.argv[3:])), ".fails")
        n = int(open(f).read() or 0) + 1 if os.path.exists(f) else 1
        open(f, "w").write(str(n))
    elif cmd == "release":
        lock = os.path.join(run_dir(" ".join(sys.argv[3:])), ".lock")
        if os.path.exists(lock):
            os.remove(lock)
    elif cmd == "status":
        done = todo = 0
        for line in lines(qfile):
            d = run_dir(line)
            if os.path.exists(os.path.join(d, "results.json")):
                done += 1
            else:
                todo += 1
                st = "kilitli" if os.path.exists(os.path.join(d, ".lock")) else "bekliyor"
                print(f"{st:9s} {line}")
        print(f"bitti={done} kalan={todo}")


if __name__ == "__main__":
    main()
