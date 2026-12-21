"""Tüm koşuları toplar: görev × yöntem için ortalama ± std (seed'ler üzerinden), DSBA-v2'ye
karşı seed-eşleştirilmiş t-testi, pişmanlık ve hız/bellek özetleri. Markdown + JSON yazar.

    python scripts/aggregate.py --runs /arf/scratch/<kullanici>/dsba_runs --out /arf/scratch/<kullanici>/dsba_runs/ozet
"""
import argparse
import collections
import glob
import json
import os
import statistics as st

TASKS = ["listops", "text", "retrieval", "image", "pathfinder", "pathx"]
METHODS = [("full", "Full"), ("local6", "Local6"), ("strided6", "Strided6"), ("greedy6", "Greedy6 (MoBA tarzı)"),
           ("randhyb", "Yerel + rastgele"), ("reformer", "Reformer"), ("routing", "Routing"), ("dsba", "DSBA-v2")]
ABL = [("dsba", "DSBA-v2"), ("abl_featfull", "+ semantik bağlam"), ("abl_semantic", "yalnız semantik"),
       ("abl_nowin", "yerel pencere yok"), ("abl_nodyn", "γ = 1"), ("abl_adaptgamma", "uyarlanır γ"),
       ("randhyb", "bandit yerine rastgele")]


def ttest_paired(a, b):
    """Eşleştirilmiş t-testi (iki yönlü). scipy varsa onu, yoksa t dağılımı yaklaşımı."""
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2:
        return None, None
    try:
        from scipy import stats
        r = stats.ttest_rel(a, b)
        return float(r.statistic), float(r.pvalue)
    except Exception:
        m, s = st.mean(d), st.stdev(d)
        return (m / (s / len(d) ** 0.5) if s > 0 else float("inf")), None


def load(runs):
    R = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(runs, "*", "results.json")):
        d = os.path.basename(os.path.dirname(f))
        if d.startswith(("smoke", "INVALID")):
            continue
        p = d.split("_")
        if p[0] == "fin":
            task, meth = p[1], "_".join(p[2:-1])
        elif p[0] == "lra" and p[2] in ("full", "routing", "reformer"):
            task, meth = p[1], p[2]
        else:
            continue
        R[(task, meth)][p[-1]] = json.load(open(f))
    return R


def fmt(v):
    if not v:
        return "—"
    m = st.mean(v)
    return f"{m:.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{m:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/arf/scratch/<kullanici>/dsba_runs")
    ap.add_argument("--out", default="/arf/scratch/<kullanici>/dsba_runs/ozet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load(a.runs)
    acc = lambda t, m: {s: r["test"]["acc"] for s, r in R.get((t, m), {}).items()}  # noqa: E731
    lines = ["## LRA test doğruluğu (%) — ortalama ± std, n = seed sayısı", "",
             "| Yöntem | " + " | ".join(TASKS) + " | Ort. |", "|" + " --- |" * (len(TASKS) + 2)]
    summary = {}
    for m, name in METHODS:
        cells, means = [], []
        for t in TASKS:
            v = list(acc(t, m).values())
            cells.append(fmt(v) + (f" (n={len(v)})" if v else ""))
            if v:
                means.append(st.mean(v))
            summary.setdefault(m, {})[t] = v
        avg = f"{st.mean(means):.2f}" if len(means) == len(TASKS) else "—"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {avg} |")

    lines += ["", "## DSBA-v2'ye karşı seed-eşleştirilmiş t-testi (fark = DSBA − yöntem, puan)", "",
              "| Yöntem | " + " | ".join(TASKS) + " |", "|" + " --- |" * (len(TASKS) + 1)]
    for m, name in METHODS:
        if m == "dsba":
            continue
        cells = []
        for t in TASKS:
            A, B = acc(t, "dsba"), acc(t, m)
            common = sorted(set(A) & set(B))
            if len(common) < 2:
                cells.append("—")
                continue
            a_, b_ = [A[s] for s in common], [B[s] for s in common]
            tval, p = ttest_paired(a_, b_)
            diff = st.mean(a_) - st.mean(b_)
            cells.append(f"{diff:+.2f}" + (f" (p={p:.3f})" if p is not None else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Ablasyon (test %)", "", "| Varyant | ListOps | Pathfinder |", "| --- | --- | --- |"]
    for m, name in ABL:
        lines.append(f"| {name} | {fmt(list(acc('listops', m).values()))} | {fmt(list(acc('pathfinder', m).values()))} |")

    lines += ["", "## Pişmanlık (normalize, 500 adımda bir ölçüm ortalaması)", "",
              "| Koşu grubu | bandit | rastgele | local | strided | seçim uzaklığı (blok) |", "| --- | --- | --- | --- | --- | --- |"]
    for t in ("listops", "pathfinder"):
        for m in ("dsba", "abl_featfull", "abl_semantic", "abl_nowin", "abl_nodyn"):
            regs = [r.get("mean_regret", {}) for r in R.get((t, m), {}).values() if r.get("mean_regret")]
            regs = [g for g in regs if g.get("regret_bandit") == g.get("regret_bandit")]  # NaN at
            if not regs:
                continue
            g = lambda k: f"{st.mean([x[k] for x in regs if k in x]):.3f}" if any(k in x for x in regs) else "—"  # noqa: E731
            lines.append(f"| {t} / {m} (n={len(regs)}) | {g('regret_bandit')} | {g('regret_random')} | "
                         f"{g('regret_local')} | {g('regret_strided')} | {g('sel_block_dist')} |")

    lines += ["", "## Eğitim hızı ve bellek (medyan ms/adım, tepe GB; seed ortalaması)", "",
              "| Yöntem | " + " | ".join(TASKS) + " |", "|" + " --- |" * (len(TASKS) + 1)]
    for m, name in METHODS:
        cells = []
        for t in TASKS:
            rs = list(R.get((t, m), {}).values())
            ms = [r["ms_per_step_median"] for r in rs if r.get("ms_per_step_median")]
            gb = [r["peak_gpu_mem_gb"] for r in rs if r.get("peak_gpu_mem_gb")]
            cells.append(f"{st.mean(ms):.0f} / {st.mean(gb):.1f}" if ms else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    open(os.path.join(a.out, "tablolar.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({f"{t}|{m}": {s: r["test"]["acc"] for s, r in v.items()} for (t, m), v in R.items()},
              open(os.path.join(a.out, "ham.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
