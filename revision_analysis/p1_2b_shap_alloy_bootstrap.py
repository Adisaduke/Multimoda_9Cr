"""P1.2 step 2 - How stable is the standalone SHAP ranking (List A) when the set of alloys changes?
We resample the 29 alloys with replacement 2000 times, recompute mean |SHAP| for each element each time,
and see how often the same elements land in the top 5.
NOTE: this shows stability of the importance SUMMARY to which alloys are included. It does not retrain the model.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ELEMENTS = "Fe C Cr Mn Si Ni Co Mo W Nb Al P Cu Ti Ta Hf V B N O S".split()
PROPS = ["Yield stress", "UTS", "Elongation", "Reduction of area"]
S = np.abs(np.load("shap_values.npy"))                 # (246, 21, 4)
alloy = pd.read_csv("dataset_manifest.csv")["Alloy"].values   # same row order as SHAP (checked)
names = np.unique(alloy); idx = {a: np.where(alloy == a)[0] for a in names}
rng = np.random.default_rng(0); N = 2000
orig = S.mean(0)                                        # (21, 4)
boot = np.empty((N, 21, 4))
for b in range(N):
    pick = rng.choice(names, len(names), replace=True)  # 29 alloys, with replacement
    rows = np.concatenate([idx[a] for a in pick])
    boot[b] = S[rows].mean(0)
out, freq = [], {}
for j, p in enumerate(PROPS):
    top5 = np.argsort(-orig[:, j])[:5]
    in_top5 = np.array([(np.argsort(-boot[b, :, j])[:5][:, None] == np.arange(21)).any(0) for b in range(N)])  # (N,21)
    freq[p] = pd.Series(in_top5.mean(0), index=ELEMENTS)
    rho = np.mean([spearmanr(orig[:, j], boot[b, :, j])[0] for b in range(N)])
    keep = np.mean([len(set(top5) & set(np.argsort(-boot[b, :, j])[:5])) for b in range(N)])
    top1 = np.mean([np.argmax(boot[b, :, j]) == top5[0] for b in range(N)])
    out.append(dict(property=p, original_top5=",".join(ELEMENTS[i] for i in top5),
                    mean_spearman_vs_original=rho, avg_original_top5_kept=keep,
                    top1_unchanged=top1,
                    freq_in_top5=", ".join(f"{ELEMENTS[i]} {freq[p][ELEMENTS[i]]:.0%}" for i in top5)))
res = pd.DataFrame(out)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
print(res.round(3).to_string(index=False))
import os
o = "/mnt/user-data/outputs/" if os.path.isdir("/mnt/user-data/outputs") else ""
res.to_csv(o + "p1_2b_results.csv", index=False)
pd.DataFrame(freq).to_csv(o + "p1_2b_top5_frequency_all_elements.csv")
