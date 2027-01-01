"""P1.1 - Is the multimodal gain real? Paired, alloy-level significance tests.
Inputs : three per-fold LOOCV files (composition, image, multimodal), 87 rows each.
Outputs: printed tables + p1_1_results.csv
"""
import numpy as np, pandas as pd
from scipy import stats

FILES = {"composition": "all_fold_results__1_.csv",
         "image":       "all_fold_results__2_.csv",
         "multimodal":  "all_fold_results.csv"}
PROPS = {"Yield_Stress_MPa": "Yield stress (MPa)",
         "Ultimate_Tensile_Stress_MPa": "UTS (MPa)",
         "Tensile_elongation_pct": "Elongation (%)",
         "Reduction_area_pct": "Reduction of area (%)"}
RNG = np.random.default_rng(0)
N_BOOT = 10000

# 1) load and check that all models saw the same held-out alloys in the same folds
raw = {m: pd.read_csv(f) for m, f in FILES.items()}
key = ["seed", "test_alloy"]
# row order differs between files (seed order), so line rows up by seed + held-out alloy
raw = {m: d.sort_values(key).reset_index(drop=True) for m, d in raw.items()}
ref = raw["multimodal"][key]
for m, d in raw.items():
    assert d[key].equals(ref), f"{m}: held-out alloys not aligned"
print("Check passed: same seed + held-out alloy pairs in all three files, rows =", len(ref))

# 2) collapse 3 seeds -> 1 number per alloy (29 independent alloys)
alloy = {}
for m, d in raw.items():
    cols = [f"{p}_MAE" for p in PROPS]
    alloy[m] = d.groupby("test_alloy")[cols].mean().sort_index()
print("Alloy-level table shape per model:", alloy["multimodal"].shape)

# 3) paired comparisons
def compare(a, b, label):
    rows = []
    for p, name in PROPS.items():
        col = f"{p}_MAE"
        diff = alloy[a][col].values - alloy[b][col].values       # negative = a better
        n = len(diff)
        t_p = stats.ttest_1samp(diff, 0).pvalue
        w_p = stats.wilcoxon(diff).pvalue
        boots = [RNG.choice(diff, n, replace=True).mean() for _ in range(N_BOOT)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wins = int((diff < 0).sum())
        # naive fold-level test (what the paper did conceptually: 87 'independent' folds)
        fd = raw[a][col].values - raw[b][col].values
        naive_p = stats.wilcoxon(fd).pvalue
        rows.append(dict(comparison=label, property=name,
                         mean_MAE_a=alloy[a][col].mean(), mean_MAE_b=alloy[b][col].mean(),
                         mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi,
                         dz=diff.mean() / diff.std(ddof=1),
                         a_wins=f"{wins}/{n}",
                         p_ttest=t_p, p_wilcoxon=w_p, p_naive_87folds=naive_p))
    return pd.DataFrame(rows)

res = pd.concat([compare("multimodal", "composition", "multimodal - composition"),
                 compare("multimodal", "image",       "multimodal - image")],
                ignore_index=True)

# 4) Holm correction over all 8 Wilcoxon tests (4 properties x 2 comparisons)
p = res["p_wilcoxon"].values
order = np.argsort(p); m = len(p); holm = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * p[i]); holm[i] = min(1, run)
res["p_wilcoxon_holm"] = holm

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string(index=False))
res.to_csv("/mnt/user-data/outputs/p1_1_results.csv", index=False)
