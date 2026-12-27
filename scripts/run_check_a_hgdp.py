#!/usr/bin/env python3
"""Check A only: HGDP non-Bantu African check (San, Mbuti, Biaka, Mandenka, Yoruba, BantuKenya, BantuSouthAfrica)
across Top 10 longest + Paper 1 34 Den-only + 20 Nea-only stretches (GRCh38)."""
import os, sys, csv, json, time, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/workspace/ghost-dna/phase2/paper2_checks")
import tbi_http

OUT_DIR = "/workspace/ghost-dna/phase2/paper2_checks/final_3checks"
os.makedirs(OUT_DIR, exist_ok=True)
HGDP_META = os.path.join(OUT_DIR, "hgdp_meta.txt")
if not os.path.exists(HGDP_META):
    urllib.request.urlretrieve("https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt", HGDP_META)

hgdp_pop = {}
with open(HGDP_META) as f:
    hdr = f.readline().strip().split("\t")
    i_s, i_p = hdr.index("sample"), hdr.index("population")
    for ln in f:
        p = ln.strip().split("\t")
        if len(p) > max(i_s, i_p): hgdp_pop[p[i_s]] = p[i_p]

TARGET_POPS = ["San", "Mbuti", "Biaka", "Mandenka", "Yoruba", "BantuKenya", "BantuSouthAfrica"]
HGDP_URL = "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.full.chr%s.vcf.gz"

# Build loci from Paper 1 catalog_full.tsv (which already has exact b38/e38!) + Top 10 lifted
hgdp_loci = []
with open("/workspace/ghost-dna/phase2/phase1_ref/catalog_full.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["verdict"] == "Verified-Denisovan-derived":
            hgdp_loci.append({"id": r["id"], "grp": "P1_Den34", "ch": r["ch"], "s38": int(r["b38"]), "e38": int(r["e38"])})
        elif r["verdict"] == "Verified-Neanderthal-derived":
            hgdp_loci.append({"id": r["id"], "grp": "P1_Nea20", "ch": r["ch"], "s38": int(r["b38"]), "e38": int(r["e38"])})

# Also lift Top 5 longest stretches quickly
with open("/workspace/ghost-dna/phase2/paper2_checks/part2_uncensored_54.tsv") as f:
    for r in sorted(list(csv.DictReader(f, delimiter="\t")), key=lambda x: -float(x["new_kb_strict"]))[:5]:
        ch = r["stretch"].split(":")[0].replace("chr", "")
        url = f"https://rest.ensembl.org/map/human/GRCh37/{ch}:{r['new_start']}..{r['new_end']}:1/GRCh38?content-type=application/json"
        with urllib.request.urlopen(url, timeout=15) as resp:
            m = json.loads(resp.read().decode())["mappings"][0]["mapped"]
        hgdp_loci.append({"id": r["stretch"], "grp": "Top5_new54", "ch": ch, "s38": int(m["start"]), "e38": int(m["end"])})

t0 = time.time()
hgdp_tbi, hgdp_pidx, hgdp_afr_idx = {}, {}, {}
def get_hgdp_chr(ch):
    if ch not in hgdp_tbi:
        url = HGDP_URL % ch
        hgdp_tbi[ch] = tbi_http.load_tbi(url + ".tbi")[0]
        samps = tbi_http.fetch_vcf_header(url)[0][9:]
        hgdp_pidx[ch] = {pop: [i for i, s in enumerate(samps) if hgdp_pop.get(s) == pop] for pop in TARGET_POPS}
        hgdp_afr_idx[ch] = [i for i, s in enumerate(samps) if hgdp_pop.get(s) in TARGET_POPS]
    return HGDP_URL % ch, hgdp_tbi[ch], hgdp_afr_idx[ch], hgdp_pidx[ch]

chroms = sorted(set(x["ch"] for x in hgdp_loci))
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(get_hgdp_chr, chroms))
print(f"HGDP metadata ready ({len(chroms)} chroms) in {time.time()-t0:.1f}s | Pop N: " +
      str({p: len(hgdp_pidx[chroms[0]][p]) for p in TARGET_POPS}), flush=True)

def check_loc(loc):
    ch = loc["ch"]
    url, tbi, afr_idx, pidx = get_hgdp_chr(ch)
    mid = (loc["s38"] + loc["e38"]) // 2
    lines, _ = tbi_http.fetch_vcf_region(url, tbi, "chr" + ch, max(1, mid - 12000), mid + 12000)
    dos_rows = []
    for ln in lines:
        if ln[0] == "#": continue
        p = ln.split("\t", 9)
        if len(p) < 10 or len(p[3]) != 1 or len(p[4]) != 1: continue
        gts = p[9].split("\t")
        d = np.empty(len(afr_idx), dtype=np.int8)
        n_miss = 0
        for k, si in enumerate(afr_idx):
            g = gts[si]
            if g[0] == "." or g[2] == ".": d[k] = -1; n_miss += 1
            else: d[k] = (1 if g[0] == "1" else 0) + (1 if g[2] == "1" else 0)
        if n_miss > 10: continue
        af = d[d >= 0].mean() / 2.0
        if 0.02 <= af <= 0.45:
            dos_rows.append((d, gts))
    if len(dos_rows) < 8: return None
    D = np.vstack([x[0] for x in dos_rows])
    D0 = np.where(D > 0, 1, 0)
    top_ind = int(np.argmax(D0.sum(axis=0)))
    if D0[:, top_ind].sum() < 6: return None
    di = np.where(D0[:, top_ind] == 1)[0]
    sim = D0[di, :].mean(axis=0)
    car, non = sim >= 0.70, sim <= 0.15
    if car.sum() < 3 or non.sum() < 20: return None
    def_i = np.where((D0[:, car].mean(axis=1) >= 0.75) & (D0[:, non].mean(axis=1) <= 0.05))[0]
    if len(def_i) < 5: return None
    pop_car = {}
    for pop in TARGET_POPS:
        idxs = pidx[pop]
        mat = np.zeros((len(def_i), len(idxs)), dtype=np.int8)
        for ri, si_row in enumerate(def_i):
            gts = dos_rows[si_row][1]
            for k, si in enumerate(idxs):
                g = gts[si]
                mat[ri, k] = 1 if (g[0] == "1" or g[2] == "1") else 0
        pop_car[pop] = (int((mat.mean(axis=0) >= 0.70).sum()), len(idxs))
    return {"id": loc["id"], "grp": loc["grp"], "n_def": len(def_i), "pop_car": pop_car}

res = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(check_loc, hgdp_loci):
        if r is not None: res.append(r)

print(f"\nScored {len(res)}/{len(hgdp_loci)} HGDP loci in {time.time()-t0:.1f}s\n")
for grp in ["Top5_new54", "P1_Den34", "P1_Nea20"]:
    sub = [r for r in res if r["grp"] == grp]
    if not sub: continue
    print(f"=== {grp} (n={len(sub)}) ===")
    for pop in TARGET_POPS:
        npres = sum(1 for r in sub if r["pop_car"][pop][0] > 0)
        tc = sum(r["pop_car"][pop][0] for r in sub)
        tn = sum(r["pop_car"][pop][1] for r in sub)
        print(f"  {pop:18s}: present in {npres:2d}/{len(sub):2d} ({npres/len(sub)*100:5.1f}%) | avg carrier = {tc/max(1,tn)*100:5.1f}%")
    n_hg = sum(1 for r in sub if any(r["pop_car"][p][0] > 0 for p in ("San","Mbuti","Biaka")))
    n_san = sum(1 for r in sub if r["pop_car"]["San"][0] > 0)
    print(f"  ANY hunter-gatherer (San/Mbuti/Biaka): {n_hg}/{len(sub)} ({n_hg/len(sub)*100:.1f}%) | San alone: {n_san}/{len(sub)} ({n_san/len(sub)*100:.1f}%)\n")

with open(os.path.join(OUT_DIR, "check_a_hgdp.json"), "w") as f:
    json.dump(res, f, indent=2)
