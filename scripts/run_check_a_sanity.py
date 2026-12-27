#!/usr/bin/env python3
"""15-second sanity check requested by all 3 Gemini 4 judges on HGDP Check A:
1. Full locus span (s38..e38, not 24 kb midpoint),
2. Unconditional allele frequency (chromosome-level) + homozygous carrier counts in San/Mbuti/Biaka,
3. Per-individual carrier spread across all 6 San and 13 Mbuti individuals (rules out 1-2 Bantu-admixed outliers)."""
import os, sys, csv, json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/workspace/ghost-dna/phase2/paper2_checks")
import tbi_http

OUT_DIR = "/workspace/ghost-dna/phase2/paper2_checks/final_3checks"
HGDP_META = os.path.join(OUT_DIR, "hgdp_meta.txt")
hgdp_pop = {}
with open(HGDP_META) as f:
    hdr = f.readline().strip().split("\t")
    i_s, i_p = hdr.index("sample"), hdr.index("population")
    for ln in f:
        p = ln.strip().split("\t")
        if len(p) > max(i_s, i_p): hgdp_pop[p[i_s]] = p[i_p]

TARGET_POPS = ["San", "Mbuti", "Biaka", "Mandenka", "Yoruba", "BantuKenya", "BantuSouthAfrica"]
HGDP_URL = "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.full.chr%s.vcf.gz"

loci = []
with open("/workspace/ghost-dna/phase2/phase1_ref/catalog_full.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["verdict"] in ("Verified-Denisovan-derived", "Verified-Neanderthal-derived"):
            loci.append({"id": r["id"], "grp": "P1_Den34" if "Denisovan" in r["verdict"] else "P1_Nea20",
                         "ch": r["ch"], "s38": int(r["b38"]), "e38": int(r["e38"])})

hgdp_tbi, hgdp_samps, hgdp_pidx, hgdp_afr = {}, {}, {}, {}
def get_chr(ch):
    if ch not in hgdp_tbi:
        url = HGDP_URL % ch
        hgdp_tbi[ch] = tbi_http.load_tbi(url + ".tbi")[0]
        samps = tbi_http.fetch_vcf_header(url)[0][9:]
        hgdp_samps[ch] = samps
        hgdp_pidx[ch] = {pop: [i for i, s in enumerate(samps) if hgdp_pop.get(s) == pop] for pop in TARGET_POPS}
        hgdp_afr[ch] = [i for i, s in enumerate(samps) if hgdp_pop.get(s) in TARGET_POPS]
    return HGDP_URL % ch, hgdp_tbi[ch], hgdp_afr[ch], hgdp_pidx[ch], hgdp_samps[ch]

chroms = sorted(set(x["ch"] for x in loci))
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(get_chr, chroms))

san_counts = {s: 0 for s in [hgdp_samps[chroms[0]][i] for i in hgdp_pidx[chroms[0]]["San"]]}
mbuti_counts = {s: 0 for s in [hgdp_samps[chroms[0]][i] for i in hgdp_pidx[chroms[0]]["Mbuti"]]}

def score_full(loc):
    ch = loc["ch"]
    url, tbi, afr_idx, pidx, samps = get_chr(ch)
    # Full locus span!
    lines, _ = tbi_http.fetch_vcf_region(url, tbi, "chr" + ch, loc["s38"], loc["e38"])
    rows = []
    for ln in lines:
        if ln[0] == "#": continue
        p = ln.split("\t", 9)
        if len(p) < 10 or len(p[3]) != 1 or len(p[4]) != 1: continue
        gts = p[9].split("\t")
        d = np.empty(len(afr_idx), dtype=np.int8)
        nm = 0
        for k, si in enumerate(afr_idx):
            g = gts[si]
            if g[0] == "." or g[2] == ".": d[k] = -1; nm += 1
            else: d[k] = (1 if g[0] == "1" else 0) + (1 if g[2] == "1" else 0)
        if nm > 10: continue
        af = d[d >= 0].mean() / 2.0
        if 0.02 <= af <= 0.45:
            rows.append((int(p[1]), d, gts))
    if len(rows) < 10: return None
    D = np.vstack([x[1] for x in rows])
    D0 = np.where(D > 0, 1, 0)
    top_ind = int(np.argmax(D0.sum(axis=0)))
    if D0[:, top_ind].sum() < 8: return None
    di = np.where(D0[:, top_ind] == 1)[0]
    sim = D0[di, :].mean(axis=0)
    car, non = sim >= 0.70, sim <= 0.15
    if car.sum() < 3 or non.sum() < 20: return None
    def_i = np.where((D0[:, car].mean(axis=1) >= 0.75) & (D0[:, non].mean(axis=1) <= 0.05))[0]
    if len(def_i) < 8: return None
    span_kb = (rows[def_i[-1]][0] - rows[def_i[0]][0]) / 1000.0
    out = {"id": loc["id"], "grp": loc["grp"], "n_def": len(def_i), "span_kb": round(span_kb, 1), "pops": {}, "san_hits": [], "mbuti_hits": []}
    for pop in TARGET_POPS:
        idxs = pidx[pop]
        dos = np.zeros((len(def_i), len(idxs)), dtype=np.int8)
        for ri, si_row in enumerate(def_i):
            gts = rows[si_row][2]
            for k, si in enumerate(idxs):
                g = gts[si]
                dos[ri, k] = (1 if g[0] == "1" else 0) + (1 if g[2] == "1" else 0)
        # Strict intact full-locus carrier: >=70% of defining SNPs across full span have >=1 copy;
        # Homozygous intact carrier: >=70% of defining SNPs have 2 copies!
        frac_car = (dos >= 1).mean(axis=0)
        frac_hom = (dos == 2).mean(axis=0)
        n_hom = int((frac_hom >= 0.70).sum())
        n_het = int(((frac_car >= 0.70) & (frac_hom < 0.70)).sum())
        af = (2 * n_hom + n_het) / (2.0 * len(idxs))
        out["pops"][pop] = {"hom": n_hom, "het": n_het, "n": len(idxs), "af": round(af, 4)}
        if pop == "San":
            out["san_hits"] = [samps[idxs[k]] for k in range(len(idxs)) if frac_car[k] >= 0.70]
        elif pop == "Mbuti":
            out["mbuti_hits"] = [samps[idxs[k]] for k in range(len(idxs)) if frac_car[k] >= 0.70]
    return out

t0 = time.time()
res = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(score_full, loci):
        if r is not None: res.append(r)

for r in res:
    for s in r["san_hits"]: san_counts[s] += 1
    for s in r["mbuti_hits"]: mbuti_counts[s] += 1

print(f"Full-locus intact HGDP check scored {len(res)}/{len(loci)} loci (median span {np.median([r['span_kb'] for r in res]):.1f} kb) in {time.time()-t0:.1f}s\n")
for pop in TARGET_POPS:
    n_pres = sum(1 for r in res if (r["pops"][pop]["hom"] + r["pops"][pop]["het"]) > 0)
    n_loci_hom = sum(1 for r in res if r["pops"][pop]["hom"] > 0)
    tot_hom = sum(r["pops"][pop]["hom"] for r in res)
    mean_af = np.mean([r["pops"][pop]["af"] for r in res]) * 100
    print(f"  {pop:18s}: intact in {n_pres:2d}/{len(res)} ({n_pres/len(res)*100:5.1f}%) | loci w/ HOM: {n_loci_hom:2d} ({tot_hom:3d} total hom) | uncond AF = {mean_af:5.2f}%")

n_any_hg = sum(1 for r in res if any((r["pops"][p]["hom"] + r["pops"][p]["het"]) > 0 for p in ("San","Mbuti","Biaka")))
n_hom_hg = sum(1 for r in res if any(r["pops"][p]["hom"] > 0 for p in ("San","Mbuti","Biaka")))
print(f"\nANY hunter-gatherer (San/Mbuti/Biaka) intact full-locus: {n_any_hg}/{len(res)} ({n_any_hg/len(res)*100:.1f}%) | with HOM carrier: {n_hom_hg}/{len(res)} ({n_hom_hg/len(res)*100:.1f}%)")
print("\nPer-individual San carrier counts (across all", len(res), "full-locus stretches):")
for s, c in sorted(san_counts.items()):
    print(f"  {s}: {c}/{len(res)} stretches")
print("\nPer-individual Mbuti carrier counts (min/median/max):",
      min(mbuti_counts.values()), np.median(list(mbuti_counts.values())), max(mbuti_counts.values()))

with open(os.path.join(OUT_DIR, "check_a_hgdp_full_sanity.json"), "w") as f:
    json.dump({"loci": res, "san_counts": san_counts, "mbuti_counts": mbuti_counts}, f, indent=2)
