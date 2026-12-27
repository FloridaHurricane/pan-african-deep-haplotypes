#!/usr/bin/env python3
"""Step 3 (Depth-Matched): Compare 6 African demographic models ONLY on genuinely
DEEP haplotypes matching REAL_54's empirical depth (>=30 defining SNPs AND >=0.80 SNPs/kb)."""
import os, json, time, csv
import numpy as np
import msprime
from concurrent.futures import ProcessPoolExecutor

GEN = 29.0
MU = 1.25e-8
N_AFR_DIP = 100
SEQ_LEN = 400_000
N_REPS = 600   # 600 x 400 kb = 240 Mb per model across 8 cores

EMP_RATES, EMP_KB, EMP_CM, EMP_NDEF = [], [], [], []
with open("/workspace/ghost-dna/phase2/paper2_checks/part2_uncensored_54.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        kb = float(r["new_kb_strict"])
        cm = float(r["new_cm_strict"])
        nd = int(r["n_def_strict"])
        EMP_RATES.append(max(0.05, float(r["span_cM_per_Mb"])) * 1e-8)
        if nd >= 30 and (nd / kb) >= 0.80:
            EMP_KB.append(kb); EMP_CM.append(cm); EMP_NDEF.append(nd)
EMP_RATES = np.array(EMP_RATES)

def build_dem(model_name):
    d = msprime.Demography()
    if model_name == "Panmictic_ILS":
        d.add_population(name="AFR", initial_size=25000)
    elif model_name.startswith("Weak_Stems"):
        m = 2e-5 if model_name == "Weak_Stems_low_m" else 1e-4
        d.add_population(name="AFR", initial_size=15000)
        d.add_population(name="STEM2", initial_size=15000)
        d.add_population(name="ANC", initial_size=18000)
        d.set_symmetric_migration_rate(["AFR", "STEM2"], m)
        d.add_population_split(time=1200000/GEN, derived=["AFR", "STEM2"], ancestral="ANC")
    else:
        t_ka = int(model_name.split("_")[-1].replace("ka", ""))
        d.add_population(name="AFR", initial_size=20000)
        d.add_population(name="GHOST", initial_size=15000)
        d.add_population(name="ANC", initial_size=18000)
        d.add_mass_migration(time=(t_ka*1000)/GEN, source="AFR", dest="GHOST", proportion=0.05)
        d.add_population_split(time=1300000/GEN, derived=["AFR", "GHOST"], ancestral="ANC")
    d.sort_events()
    return d

def run_chunk(args):
    model_name, chunk_idx, n_reps, base_seed = args
    dem = build_dem(model_name)
    samples = [msprime.SampleSet(N_AFR_DIP, population="AFR", time=0, ploidy=2)]
    n_h = N_AFR_DIP * 2
    rng = np.random.default_rng(base_seed + chunk_idx)

    kb_list, cm_list, nd_list = [], [], []
    for _ in range(n_reps):
        seed = int(rng.integers(1, 2**31 - 1))
        r_rate = float(rng.choice(EMP_RATES))
        ts = msprime.sim_ancestry(samples=samples, demography=dem, sequence_length=SEQ_LEN,
                                  recombination_rate=r_rate, random_seed=seed)
        mts = msprime.sim_mutations(ts, rate=MU, random_seed=seed + 1)

        pos_l, G = [], []
        for var in mts.variants():
            if len(var.alleles) != 2: continue
            g = var.genotypes
            af = g.mean()
            if 0.015 <= af <= 0.40:
                pos_l.append(int(var.site.position))
                G.append(g)
        if len(pos_l) < 30: continue
        pos = np.array(pos_l, dtype=np.int64)
        H = np.vstack(G)

        found_spans = []
        w = 50_000
        while w <= SEQ_LEN - 80_000:
            i0 = int(np.searchsorted(pos, w, side="left"))
            i1 = int(np.searchsorted(pos, w + 30_000, side="right"))
            if i1 - i0 >= 20:
                Hw = H[i0:i1]
                cnt = Hw.sum(axis=0)
                top = int(np.argmax(cnt))
                if cnt[top] >= 18:
                    di = np.where(Hw[:, top] == 1)[0]
                    sim = Hw[di, :].mean(axis=0)
                    blk = sim >= 0.75
                    ord_m = sim <= 0.15
                    if blk.sum() >= 4 and blk.sum() <= int(0.40 * n_h) and ord_m.sum() >= 20:
                        p_blk = H[:, blk].mean(axis=1)
                        p_ord = H[:, ord_m].mean(axis=1)
                        def_i = np.where((p_blk >= 0.75) & (p_ord <= 0.05))[0]
                        if len(def_i) >= 30:
                            dpos = pos[def_i]
                            in_core = np.where((dpos >= w - 5000) & (dpos <= w + 35000))[0]
                            if len(in_core) > 0:
                                li, ri = int(in_core[0]), int(in_core[-1])
                                while li > 0 and (dpos[li] - dpos[li-1]) <= 25000: li -= 1
                                while ri + 1 < len(dpos) and (dpos[ri+1] - dpos[ri]) <= 25000: ri += 1
                                span_bp = int(dpos[ri] - dpos[li])
                                n_def = int(ri - li + 1)
                                if span_bp >= 15000 and n_def >= 30 and (n_def / (span_bp/1000.0)) >= 0.80:
                                    s_bp, e_bp = int(dpos[li]), int(dpos[ri])
                                    if not any(not (e_bp < ps - 25000 or s_bp > pe + 25000) for ps, pe in found_spans):
                                        found_spans.append((s_bp, e_bp))
                                        kb_list.append(span_bp / 1000.0)
                                        cm_list.append(span_bp * r_rate * 100.0)
                                        nd_list.append(n_def)
            w += 30_000
    return kb_list, cm_list, nd_list

def summarize(kbs, cms, nds, mb_sim):
    n = len(kbs)
    if n == 0:
        return {"n_blocks": 0, "per_100Mb": 0.0, "med_kb": None, "mean_kb": None, "p90_kb": None, "max_kb": None, "pct_ge_100kb": 0.0, "med_cM": None, "med_ndef": None}
    kbs, cms, nds = np.array(kbs), np.array(cms), np.array(nds)
    return {
        "n_blocks": n, "per_100Mb": round(n / (mb_sim / 100.0), 1),
        "med_kb": round(float(np.median(kbs)), 1), "mean_kb": round(float(np.mean(kbs)), 1),
        "p90_kb": round(float(np.percentile(kbs, 90)), 1), "max_kb": round(float(np.max(kbs)), 1),
        "pct_ge_100kb": round(float((kbs >= 100.0).mean() * 100), 1),
        "med_cM": round(float(np.median(cms)), 4), "med_ndef": round(float(np.median(nds)), 1),
    }

def main():
    t0 = time.time()
    emp = summarize(EMP_KB, EMP_CM, EMP_NDEF, 100.0)
    print(f"REAL_DEEP (n={emp['n_blocks']}/54): med={emp['med_kb']} kb, mean={emp['mean_kb']} kb, p90={emp['p90_kb']} kb, max={emp['max_kb']} kb, >=100kb={emp['pct_ge_100kb']}% | med_cM={emp['med_cM']}, med_SNPs={emp['med_ndef']}\n")

    models = ["Panmictic_ILS", "Weak_Stems_low_m", "Weak_Stems_mid_m", "Ghost_pulse_250ka", "Ghost_pulse_120ka", "Ghost_pulse_60ka"]
    out = {"empirical_deep": emp, "models": {}}
    mb_sim = N_REPS * SEQ_LEN / 1e6
    with ProcessPoolExecutor(max_workers=8) as ex:
        for mi, m in enumerate(models):
            tm = time.time()
            tasks = [(m, w, N_REPS // 8, 70000*(mi+1) + w*100) for w in range(8)]
            kbs, cms, nds = [], [], []
            for a, b, c in ex.map(run_chunk, tasks):
                kbs.extend(a); cms.extend(b); nds.extend(c)
            s = summarize(kbs, cms, nds, mb_sim)
            s["elapsed_s"] = round(time.time() - tm, 1)
            out["models"][m] = s
            print(f"[{m:18s}] ({s['elapsed_s']:4.1f}s) n={s['n_blocks']:4d} ({s['per_100Mb']:5.1f}/100Mb) | "
                  f"med={s['med_kb']} kb, mean={s['mean_kb']} kb, p90={s['p90_kb']} kb, max={s['max_kb']} kb, >=100kb={s['pct_ge_100kb']}% | "
                  f"med_cM={s['med_cM']}, med_SNPs={s['med_ndef']}", flush=True)

    path = "/workspace/ghost-dna/phase2/paper2_checks/step3_length_showdown_deep.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s -> {path}", flush=True)

if __name__ == "__main__":
    main()
