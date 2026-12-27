#!/usr/bin/env python3
"""High-power pre-split null simulation testing whether realistic Denisovan vs. Neanderthal
population size, bottlenecks, tip ages, and early H. sapiens -> Neanderthal gene flow
create a ~1.38:1 (or 1.7:1) Den-only vs. Vin-only count asymmetry under pure pre-split null.

Simulates 400 independent 100 kb loci x 4 pre-split null models (with realistic intra-African
deep structure so hundreds of >=15 kb deeply diverged African blocks are generated,
plus direct site-pattern & block-level scoring matching Part 3B's exact homozygous
and diploid rules).
"""
import os, sys, json, time, math
import numpy as np
import msprime
from concurrent.futures import ProcessPoolExecutor

GEN = 29.0
MU = 1.25e-8
N_AFR_DIP = 100   # 200 AFR haplotypes (plenty to see 5-25% ghost tracts)
N_OOA_DIP = 50    # 100 OOA haplotypes
N_LOCI = 10000     # 1,200 independent 80 kb loci per model = 96 Mb of high-resolution loci
LOC_LEN = 80_000

def build_dem(model_name):
    d = msprime.Demography()
    d.add_population(name="AFR", initial_size=20000)
    d.add_population(name="OOA", initial_size=10000)
    if model_name == "A_symmetric":
        ne_den, ne_vin, ne_alt, ne_nea_anc = 3000, 3000, 3000, 3000
    else:
        # Published Prüfer 2017 / Mafessoni 2020: Den3 larger Ne (~5000) vs bottlenecked Neanderthals (~1200-2000)
        ne_den, ne_vin, ne_alt, ne_nea_anc = 5000, 1500, 1200, 2500
    d.add_population(name="DEN", initial_size=ne_den)
    d.add_population(name="VIN", initial_size=ne_vin)
    d.add_population(name="ALT", initial_size=ne_alt)
    d.add_population(name="NEA_ANC", initial_size=ne_nea_anc)
    d.add_population(name="ARCH_ANC", initial_size=4000)
    d.add_population(name="HUM_ANC", initial_size=18000)
    d.add_population(name="AFR_GHOST", initial_size=15000)
    d.add_population(name="DEEP_ANC", initial_size=18000)

    # OOA + 2% Neanderthal
    d.add_mass_migration(time=55000/GEN, source="OOA", dest="VIN", proportion=0.02)
    d.add_population_parameters_change(time=60000/GEN, initial_size=2000, population="OOA")
    d.add_mass_migration(time=70000/GEN, source="OOA", dest="AFR", proportion=1.0)

    # Deep intra-African ghost pulse (pure pre-split null, ZERO Denisovan connection)
    # 10% pulse at 60 ka into AFR so each 80 kb locus frequently carries a clean >=15 kb deep tract
    d.add_mass_migration(time=60000/GEN, source="AFR", dest="AFR_GHOST", proportion=0.10)

    # Vin/Alt split at 140 ka
    d.add_population_split(time=140000/GEN, derived=["VIN", "ALT"], ancestral="NEA_ANC")

    # Early H. sapiens -> Neanderthal gene flow at 200 ka (Model C & D)
    if model_name == "C_hum_to_nea_5pct":
        d.add_mass_migration(time=200000/GEN, source="NEA_ANC", dest="AFR", proportion=0.05)
    elif model_name == "D_hum_to_nea_15pct":
        d.add_mass_migration(time=200000/GEN, source="NEA_ANC", dest="AFR", proportion=0.15)

    # Den/Nea split at 430 ka
    d.add_population_split(time=430000/GEN, derived=["DEN", "NEA_ANC"], ancestral="ARCH_ANC")

    # Modern/Archaic split at 600 ka
    d.add_population_split(time=600000/GEN, derived=["AFR", "ARCH_ANC"], ancestral="HUM_ANC")

    # Deep African ghost split at 1.0 Ma (ancestral to BOTH modern humans and archaics, pure pre-split null)
    d.add_population_split(time=1000000/GEN, derived=["HUM_ANC", "AFR_GHOST"], ancestral="DEEP_ANC")

    d.sort_events()
    return d

def sim_chunk(args):
    model_name, chunk_idx, n_loci, base_seed = args
    dem = build_dem(model_name)
    # Equal tip ages for A_symmetric, realistic tip ages for B/C/D
    t_den = 72000/GEN if model_name != "A_symmetric" else 72000/GEN
    t_vin = 52000/GEN if model_name != "A_symmetric" else 72000/GEN
    t_alt = 120000/GEN if model_name != "A_symmetric" else 72000/GEN
    samples = [
        msprime.SampleSet(N_AFR_DIP, population="AFR", time=0, ploidy=2),
        msprime.SampleSet(N_OOA_DIP, population="OOA", time=0, ploidy=2),
        msprime.SampleSet(1, population="DEN", time=t_den, ploidy=2),
        msprime.SampleSet(1, population="VIN", time=t_vin, ploidy=2),
        msprime.SampleSet(1, population="ALT", time=t_alt, ploidy=2),
    ]
    n_afr_h = N_AFR_DIP * 2
    n_ooa_h = N_OOA_DIP * 2
    i_den = n_afr_h + n_ooa_h
    i_vin = i_den + 2
    i_alt = i_vin + 2

    out = {
        "n_blocks": 0,
        "hom_den": 0, "hom_vin": 0, "hom_both": 0, "hom_neither": 0,
        "dip_den": 0, "dip_vin": 0, "dip_both": 0, "dip_neither": 0,
        "site_hom_den": 0, "site_hom_vin": 0,
        "site_dip_den": 0, "site_dip_vin": 0,
        "site_all_afr_hom_den": 0, "site_all_afr_hom_vin": 0,
        "site_all_afr_dip_den": 0, "site_all_afr_dip_vin": 0,
        "den_het_sites": 0, "vin_het_sites": 0,
    }

    rng = np.random.default_rng(base_seed + chunk_idx)
    for k in range(n_loci):
        seed = int(rng.integers(1, 2**31 - 1))
        # Draw recombination rate from realistic distribution (median ~0.8 cM/Mb)
        r_rate = float(rng.choice([0.3e-8, 0.6e-8, 1.0e-8, 1.5e-8]))
        ts = msprime.sim_ancestry(samples=samples, demography=dem, sequence_length=LOC_LEN,
                                  recombination_rate=r_rate, random_seed=seed)
        mts = msprime.sim_mutations(ts, rate=MU, random_seed=seed + 1)

        # Extract AFR polymorphic derived sites (freq 0.02..0.35, OOA <= 0.25)
        G_afr = []
        arch = []
        for var in mts.variants():
            if len(var.alleles) != 2: continue
            g = var.genotypes
            afr_g = g[:n_afr_h]
            af = afr_g.mean()
            if not (0.02 <= af <= 0.35): continue
            af_ooa = g[n_afr_h:n_afr_h+n_ooa_h].mean()
            if af_ooa > 0.25: continue
            dg = int(g[i_den]) + int(g[i_den+1])
            vg = int(g[i_vin]) + int(g[i_vin+1])
            ag = int(g[i_alt]) + int(g[i_alt+1])
            if dg == 1: out["den_het_sites"] += 1
            if vg == 1: out["vin_het_sites"] += 1
            # Site-level counts across all AFR-divergent SNPs
            if dg >= 1 and vg == 0: out["site_all_afr_dip_den"] += 1
            elif vg >= 1 and dg == 0: out["site_all_afr_dip_vin"] += 1
            if dg in (0,2) and vg in (0,2) and ag in (0,2):
                if dg == 2 and vg == 0: out["site_all_afr_hom_den"] += 1
                elif vg == 2 and dg == 0: out["site_all_afr_hom_vin"] += 1
            G_afr.append(afr_g)
            arch.append((dg, vg, ag))

        if len(G_afr) < 12: continue
        H = np.vstack(G_afr)  # (n_snps, n_afr_h)
        # Fast haplotype block check: find seed haplotype with most derived alleles in this locus
        counts = H.sum(axis=0)
        top_h = int(np.argmax(counts))
        if counts[top_h] < 10: continue
        # Find haplotypes sharing >=75% of top_h's derived alleles
        der_idx = np.where(H[:, top_h] == 1)[0]
        sim = H[der_idx, :].mean(axis=0)
        blk = sim >= 0.75
        ord_m = sim <= 0.15
        if blk.sum() < 4 or blk.sum() > int(0.40 * n_afr_h) or ord_m.sum() < 20: continue
        p_blk = H[:, blk].mean(axis=1)
        p_ord = H[:, ord_m].mean(axis=1)
        def_idx = np.where((p_blk >= 0.75) & (p_ord <= 0.05))[0]
        if len(def_idx) < 10: continue

        out["n_blocks"] += 1
        sh_d = sh_v = sh_b = n_call = 0
        sh_dd = sh_vd = sh_bd = 0
        for idx in def_idx:
            dg, vg, ag = arch[idx]
            dm2, vm2 = (dg >= 1), (vg >= 1)
            if dm2 and not vm2: sh_dd += 1
            elif vm2 and not dm2: sh_vd += 1
            elif dm2 and vm2: sh_bd += 1
            if dg in (0,2) and vg in (0,2) and ag in (0,2):
                n_call += 1
                dm, vm = (dg == 2), (vg == 2)
                if dm and not vm: sh_d += 1
                elif vm and not dm: sh_v += 1
                elif dm and vm: sh_b += 1

        out["site_hom_den"] += sh_d
        out["site_hom_vin"] += sh_v
        out["site_dip_den"] += sh_dd
        out["site_dip_vin"] += sh_vd

        # Classify homozygous-only (exact Part 3B rule!)
        if sh_d >= 4 and sh_v <= 1 and sh_d >= 3*max(1, sh_v) and sh_b <= 2: out["hom_den"] += 1
        elif sh_v >= 4 and sh_d <= 1 and sh_v >= 3*max(1, sh_d) and sh_b <= 2: out["hom_vin"] += 1
        elif sh_b >= 4: out["hom_both"] += 1
        elif sh_d <= 1 and sh_v <= 1 and sh_b <= 1 and n_call >= 5: out["hom_neither"] += 1

        # Classify diploid any-copy
        if sh_dd >= 4 and sh_vd <= 1 and sh_dd >= 3*max(1, sh_vd) and sh_bd <= 2: out["dip_den"] += 1
        elif sh_vd >= 4 and sh_dd <= 1 and sh_vd >= 3*max(1, sh_dd) and sh_bd <= 2: out["dip_vin"] += 1
        elif sh_bd >= 4: out["dip_both"] += 1
        elif sh_dd <= 1 and sh_vd <= 1 and sh_bd <= 1 and len(def_idx) >= 5: out["dip_neither"] += 1

    return out

def main():
    t0 = time.time()
    models = ["A_symmetric", "B_realistic_Ne", "C_hum_to_nea_5pct", "D_hum_to_nea_15pct"]
    n_workers = 8
    per_w = N_LOCI // n_workers
    summary = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mi, m in enumerate(models):
            tm = time.time()
            tasks = [(m, w, per_w, 100000*(mi+1) + w*100) for w in range(n_workers)]
            tot = None
            for res in ex.map(sim_chunk, tasks):
                if tot is None: tot = dict(res)
                else:
                    for k in tot: tot[k] += res[k]
            tot["elapsed_s"] = round(time.time() - tm, 1)
            tot["hom_block_ratio"] = round(tot["hom_den"]/tot["hom_vin"], 3) if tot["hom_vin"] else None
            tot["dip_block_ratio"] = round(tot["dip_den"]/tot["dip_vin"], 3) if tot["dip_vin"] else None
            tot["site_hom_ratio"] = round(tot["site_hom_den"]/tot["site_hom_vin"], 3) if tot["site_hom_vin"] else None
            tot["site_dip_ratio"] = round(tot["site_dip_den"]/tot["site_dip_vin"], 3) if tot["site_dip_vin"] else None
            tot["all_afr_hom_ratio"] = round(tot["site_all_afr_hom_den"]/tot["site_all_afr_hom_vin"], 3) if tot["site_all_afr_hom_vin"] else None
            tot["all_afr_dip_ratio"] = round(tot["site_all_afr_dip_den"]/tot["site_all_afr_dip_vin"], 3) if tot["site_all_afr_dip_vin"] else None
            summary[m] = tot
            print(f"[{m}] ({tot['elapsed_s']}s) blocks={tot['n_blocks']} | "
                  f"HOM blocks Den={tot['hom_den']} Vin={tot['hom_vin']} (ratio={tot['hom_block_ratio']}) | "
                  f"DIP blocks Den={tot['dip_den']} Vin={tot['dip_vin']} (ratio={tot['dip_block_ratio']}) | "
                  f"ALL-AFR sites hom={tot['all_afr_hom_ratio']} dip={tot['all_afr_dip_ratio']}", flush=True)

    out_path = "/workspace/ghost-dna/phase2/paper2_checks/part4_presplit_null_highpower_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
