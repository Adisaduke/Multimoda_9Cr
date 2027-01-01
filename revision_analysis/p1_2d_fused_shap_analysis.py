"""
P1.2 step A (analysis) - stability of the corrected multimodal SHAP, and fair comparison with the standalone SHAP.

PUT IT IN : <project root>/revision_analysis/p1_2d_fused_shap_analysis.py
RUN       : python revision_analysis/p1_2d_fused_shap_analysis.py     (from the project root; no GPU needed, takes seconds)

READS     : outputs/reports/revision/p1_2c_fused_shap/   (5 seed files, explained_rows.csv, run_settings.json)
            outputs/reports/shap_values.npy               (standalone composition SHAP, 246 rows)
            data/metadata/dataset_manifest.csv
WRITES    : outputs/reports/revision/p1_2d_analysis/*.csv
"""
import json, os
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

SEEDS = [42, 123, 456, 789, 2024]
PROPS = ["Yield stress", "UTS", "Elongation", "Reduction of area"]
N_BOOT = 2000


def find(candidates, what):
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    raise FileNotFoundError(f"{what} not found. Tried {candidates}")


fused_dir = find(["outputs/reports/revision/p1_2c_fused_shap", "."], "fused SHAP folder")
settings = json.loads((fused_dir / "run_settings.json").read_text())
ELEMENTS = settings["elements"]
explained = pd.read_csv(fused_dir / "explained_rows.csv")
rows = explained["manifest_row"].values
standalone = np.abs(np.load(find(["outputs/reports/shap_values.npy", "shap_values.npy"], "standalone SHAP")))   # (246, 21, 4)
out = Path("outputs/reports/revision/p1_2d_analysis") if Path("outputs").exists() else Path(".")
if Path("/mnt/user-data/outputs").exists():
    out = Path("/mnt/user-data/outputs")
out.mkdir(parents=True, exist_ok=True)

# fused: |SHAP| per seed, shape (5 seeds, 29 alloys, 21 elements, 4 properties)
F = np.stack([np.abs(np.load(fused_dir / f"shap_values_seed{s}.npy")) for s in SEEDS])
print("Shape journey: seeds x alloys x elements x properties =", F.shape)
imp_seed = F.mean(axis=1)                     # (5, 21, 4)  importance per seed
consensus = imp_seed.mean(axis=0)             # (21, 4)     average over the 5 seeds
top = lambda v, k: set(np.argsort(-v)[:k])

# ---------- 1) repeatability across the 5 seeds ----------
rows_seed = []
for j, p in enumerate(PROPS):
    rho = [spearmanr(imp_seed[a, :, j], imp_seed[b, :, j])[0] for a, b in combinations(range(5), 2)]
    ov5 = [len(top(imp_seed[a, :, j], 5) & top(imp_seed[b, :, j], 5)) for a, b in combinations(range(5), 2)]
    freq = {ELEMENTS[i]: sum(i in top(imp_seed[s, :, j], 5) for s in range(5)) for i in top(consensus[:, j], 5)}
    rows_seed.append(dict(property=p, mean_spearman_between_seeds=np.mean(rho), min_spearman=np.min(rho),
                          mean_top5_shared_between_seeds=np.mean(ov5), min_top5_shared=np.min(ov5),
                          consensus_top5=",".join(ELEMENTS[i] for i in np.argsort(-consensus[:, j])[:5]),
                          seeds_with_element_in_top5=json.dumps(freq)))
seed_df = pd.DataFrame(rows_seed)

# ---------- 2) sensitivity to which alloys are included (bootstrap over the 29 alloys) ----------
rng = np.random.default_rng(0)
per_alloy = F.mean(axis=0)                    # (29, 21, 4)
rows_boot = []
for j, p in enumerate(PROPS):
    base = consensus[:, j]; b5 = top(base, 5)
    rho_l, keep_l, top1_l = [], [], []
    for _ in range(N_BOOT):
        pick = rng.integers(0, per_alloy.shape[0], per_alloy.shape[0])
        v = per_alloy[pick, :, j].mean(axis=0)
        rho_l.append(spearmanr(base, v)[0]); keep_l.append(len(b5 & top(v, 5))); top1_l.append(np.argmax(v) == np.argmax(base))
    rows_boot.append(dict(property=p, mean_spearman_vs_consensus=np.mean(rho_l), avg_top5_kept_of_5=np.mean(keep_l),
                          top1_unchanged=np.mean(top1_l)))
boot_df = pd.DataFrame(rows_boot)

# ---------- 3) fair comparison: standalone (same 29 rows) vs fused consensus ----------
rows_agree = []
rng = np.random.default_rng(1)
for label, S in [("standalone on the same 29 rows", standalone[rows].mean(axis=0)),
                 ("standalone on all 246 rows", standalone.mean(axis=0))]:
    for j, p in enumerate(PROPS):
        a, b = S[:, j], consensus[:, j]
        rho, pv = spearmanr(a, b); tau, _ = kendalltau(a, b)
        chance = np.mean([len(top(a, 5) & top(rng.permutation(b), 5)) for _ in range(5000)])
        rows_agree.append(dict(standalone_version=label, property=p, spearman=rho, spearman_p=pv, kendall_tau=tau,
                               top5_shared=len(top(a, 5) & top(b, 5)),
                               top5_shared_elements=",".join(sorted(ELEMENTS[i] for i in top(a, 5) & top(b, 5))),
                               top10_shared=len(top(a, 10) & top(b, 10)), chance_top5=chance,
                               standalone_top5=",".join(ELEMENTS[i] for i in np.argsort(-a)[:5]),
                               fused_top5=",".join(ELEMENTS[i] for i in np.argsort(-b)[:5]),
                               standalone_max_mean_abs=a.max(), fused_max_mean_abs=b.max()))
agree_df = pd.DataFrame(rows_agree)

# ---------- 4) full ranking table (for the corrected Table 9) ----------
rank_rows = []
for j, p in enumerate(PROPS):
    sd = imp_seed[:, :, j].std(axis=0)
    for r, i in enumerate(np.argsort(-consensus[:, j]), start=1):
        rank_rows.append(dict(property=p, rank=r, element=ELEMENTS[i], fused_mean_abs_shap=consensus[i, j],
                              seed_sd=sd[i], standalone_29rows=standalone[rows].mean(axis=0)[i, j]))
rank_df = pd.DataFrame(rank_rows)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
for name, df in [("1) repeatability across seeds", seed_df), ("2) alloy bootstrap", boot_df), ("3) standalone vs fused", agree_df)]:
    print("\n==", name); print(df.round(3).to_string(index=False))
seed_df.to_csv(out / "p1_2d_seed_stability.csv", index=False)
boot_df.to_csv(out / "p1_2d_alloy_bootstrap.csv", index=False)
agree_df.to_csv(out / "p1_2d_agreement.csv", index=False)
rank_df.to_csv(out / "p1_2d_consensus_ranking.csv", index=False)
print("\nSaved 4 csv files in", out)
