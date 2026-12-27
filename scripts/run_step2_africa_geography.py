#!/usr/bin/env python3
"""Step 2: West Africa vs. East Africa population geography & allele-frequency spectrum
for all 54 uncensored stretches (Part 2) AND a representative sample of Paper 1's
34 Den-only, 20 Nea-only, and 134 Neither-archaic stretches via fast HTTP Tabix."""
import os, sys, csv, json, time, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/workspace/ghost-dna/phase2/paper2_checks")
import tbi_http

G1K_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr%s.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
PANEL_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"
PANEL_LOCAL = "/workspace/ghost-dna/phase2/paper2_checks/1kg_panel.txt"

if not os.path.exists(PANEL_LOCAL):
    urllib.request.urlretrieve(PANEL_URL, PANEL_LOCAL)

pop_of = {}
with open(PANEL_LOCAL) as f:
    next(f)
    for line in f:
        p = line.strip().split("\t")
        if len(p) >= 3:
            pop_of[p[0]] = (p[1], p[2])  # (pop, superpop)

AFR_POPS = ["YRI", "ESN", "MSL", "GWD", "LWK"]  # 4 West African + 1 East African (Kenya)
WEST_POPS = {"YRI", "ESN", "MSL", "GWD"}
EAST_POPS = {"LWK"}

# Load 54 uncensored stretches
loci = []
with open("/workspace/ghost-dna/phase2/paper2_checks/part2_uncensored_54.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        ch = r["stretch"].split(":")[0].replace("chr", "")
        s, e = int(r["new_start"]), int(r["new_end"])
        mid = (s + e) // 2
        loci.append({
            "id": r["stretch"], "group": "new54", "ch": ch,
            "start": s, "end": e, "kb": float(r["new_kb_strict"]),
            "q_start": max(1, mid - 15000), "q_end": mid + 15000,
        })

# Also add all 34 Den-only, 20 Nea-only, and 40 Neither-archaic from Paper 1 catalog_full.tsv
with open("/workspace/ghost-dna/phase2/phase1_ref/catalog_full.tsv") as f:
    neither_cnt = 0
    for r in csv.DictReader(f, delimiter="\t"):
        v = r["verdict"]
        if v == "Verified-Denisovan-derived": grp = "P1_Den34"
        elif v == "Verified-Neanderthal-derived": grp = "P1_Nea20"
        elif v == "Neither-archaic" and neither_cnt < 40:
            grp = "P1_Neither40"; neither_cnt += 1
        else:
            continue
        s, e = int(r["pos0"]), int(r["pos1"])
        mid = (s + e) // 2
        loci.append({
            "id": r["id"], "group": grp, "ch": r["ch"],
            "start": s, "end": e, "kb": float(r["win_kb"]),
            "q_start": max(1, mid - 15000), "q_end": mid + 15000,
        })

print(f"Querying {len(loci)} loci across 5 African populations (YRI, ESN, MSL, GWD vs LWK)...", flush=True)

# Cache TBI + header per chromosome
tbi_cache = {}
hdr_cache = {}
def get_chr_meta(ch):
    if ch not in tbi_cache:
        url = G1K_URL % ch
        tbi = tbi_http.load_tbi(url + ".tbi")[0]
        # Fetch header line
        samples = tbi_http.fetch_vcf_header(url)[0][9:]
        pop_idx = {p: [i for i, s in enumerate(samples) if pop_of.get(s, ("",""))[0] == p] for p in AFR_POPS}
        afr_idx = [i for i, s in enumerate(samples) if pop_of.get(s, ("",""))[1] == "AFR"]
        tbi_cache[ch] = (url, tbi)
        hdr_cache[ch] = (afr_idx, pop_idx)
    return tbi_cache[ch], hdr_cache[ch]

def query_locus(loc):
    ch = loc["ch"]
    (url, tbi), (afr_idx, pop_idx) = get_chr_meta(ch)
    res_r = tbi_http.fetch_vcf_region(url, tbi, ch, loc["q_start"], loc["q_end"])
    lines = res_r[0] if isinstance(res_r, tuple) else res_r
    # Collect Africa-private / low-OOA biallelic SNPs (AFR freq 0.015..0.45)
    snp_rows = []
    for ln in lines:
        if ln[0] == "#": continue
        p = ln.split("\t", 9)
        if len(p) < 10 or len(p[3]) != 1 or len(p[4]) != 1: continue
        info = p[7]
        af_afr = None
        for kv in info.split(";"):
            if kv.startswith("AFR_AF="):
                af_afr = float(kv[7:]); break
        if af_afr is None or not (0.015 <= af_afr <= 0.45):
            continue
        gts = p[9].split("\t")
        # Build AFR haplotype bits for minor allele
        afr_h = np.empty(len(afr_idx)*2, dtype=np.uint8)
        for k, si in enumerate(afr_idx):
            g = gts[si]
            afr_h[2*k] = 1 if g[0] == "1" else 0
            afr_h[2*k+1] = 1 if g[2] == "1" else 0
        snp_rows.append((int(p[1]), afr_h, gts))

    if len(snp_rows) < 8:
        return None
    H = np.vstack([x[1] for x in snp_rows])  # (n_snps, n_afr_h)
    cnt = H.sum(axis=0)
    top = int(np.argmax(cnt))
    if cnt[top] < 6: return None
    di = np.where(H[:, top] == 1)[0]
    sim = H[di, :].mean(axis=0)
    blk = sim >= 0.70
    ord_m = sim <= 0.15
    if blk.sum() < 6 or ord_m.sum() < 50: return None
    p_blk = H[:, blk].mean(axis=1)
    p_ord = H[:, ord_m].mean(axis=1)
    def_i = np.where((p_blk >= 0.75) & (p_ord <= 0.05))[0]
    if len(def_i) < 5: return None

    # Compute exact haplotype-block frequency in each of the 5 African populations!
    # A haplotype is a carrier if it carries >= 70% of the defining SNPs
    pop_freq = {}
    for pop in AFR_POPS:
        idxs = pop_idx[pop]
        n_h = len(idxs) * 2
        mat = np.zeros((len(def_i), n_h), dtype=np.uint8)
        for r_i, s_i in enumerate(def_i):
            gts = snp_rows[s_i][2]
            for k, si in enumerate(idxs):
                g = gts[si]
                mat[r_i, 2*k] = 1 if g[0] == "1" else 0
                mat[r_i, 2*k+1] = 1 if g[2] == "1" else 0
        carriers = (mat.mean(axis=0) >= 0.70).sum()
        pop_freq[pop] = round(float(carriers) / n_h, 4)

    west_mean = round(float(np.mean([pop_freq[p] for p in ("YRI","ESN","MSL","GWD")])), 4)
    east_lwk = pop_freq["LWK"]
    west_only = (west_mean >= 0.01 and east_lwk == 0.0)
    east_only = (east_lwk >= 0.01 and west_mean == 0.0)
    shared = (west_mean > 0.0 and east_lwk > 0.0)
    return {
        "id": loc["id"], "group": loc["group"], "kb": loc["kb"],
        "n_def": len(def_i), "pop_freq": pop_freq,
        "west_mean": west_mean, "east_lwk": east_lwk,
        "ratio_W_over_E": round(west_mean / max(0.002, east_lwk), 2),
        "west_only": west_only, "east_only": east_only, "shared": shared,
    }

t0 = time.time()
# Pre-warm chromosome metadata in parallel
chroms = sorted(set(l["ch"] for l in loci))
with ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(get_chr_meta, chroms))
print(f"Metadata ready for {len(chroms)} chroms in {time.time()-t0:.1f}s", flush=True)

results = []
with ThreadPoolExecutor(max_workers=6) as ex:
    for r in ex.map(query_locus, loci):
        if r is not None:
            results.append(r)

print(f"\nCompleted {len(results)}/{len(loci)} loci in {time.time()-t0:.1f}s\n")
for grp in ["new54", "P1_Den34", "P1_Nea20", "P1_Neither40"]:
    sub = [r for r in results if r["group"] == grp]
    if not sub: continue
    w_only = sum(1 for r in sub if r["west_only"])
    e_only = sum(1 for r in sub if r["east_only"])
    sh = sum(1 for r in sub if r["shared"])
    w_med = np.median([r["west_mean"] for r in sub]) * 100
    e_med = np.median([r["east_lwk"] for r in sub]) * 100
    w_gt_e = sum(1 for r in sub if r["west_mean"] > r["east_lwk"])
    pop_meds = {p: round(float(np.median([r["pop_freq"][p] for r in sub])*100), 2) for p in AFR_POPS}
    print(f"=== {grp} (n={len(sub)}) ===")
    print(f"  West-only (LWK=0%): {w_only}/{len(sub)} ({w_only/len(sub)*100:.1f}%) | East-only: {e_only} | Shared W+E: {sh}/{len(sub)} ({sh/len(sub)*100:.1f}%)")
    print(f"  Higher in West than East: {w_gt_e}/{len(sub)} ({w_gt_e/len(sub)*100:.1f}%) | Median freq: West={w_med:.2f}% vs East(LWK)={e_med:.2f}%")
    print(f"  Per-pop median %: {pop_meds}")

print("\n=== TOP 10 LONGEST NEW54 STRETCHES (111–306 kb) GEOGRAPHY ===")
for r in sorted([x for x in results if x["group"] == "new54"], key=lambda z: -z["kb"])[:10]:
    pf = r["pop_freq"]
    print(f"  {r['id']:12s} {r['kb']:6.1f} kb | YRI={pf['YRI']*100:4.1f}% ESN={pf['ESN']*100:4.1f}% MSL={pf['MSL']*100:4.1f}% GWD={pf['GWD']*100:4.1f}% | LWK(East)={pf['LWK']*100:4.1f}%")

with open("/workspace/ghost-dna/phase2/paper2_checks/step2_africa_geography.json", "w") as f:
    json.dump(results, f, indent=2)
