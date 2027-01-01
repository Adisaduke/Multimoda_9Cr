"""P1.2 step 1 - Do the two SHAP rankings agree?
List A = standalone composition model  (shap_values.npy, shape 246 samples x 21 elements x 4 properties)
List B = composition branch of fused multimodal model (shap_importance.csv, 21 elements x 4 properties)
We compare RANK ORDER only (the two files are on very different scales).
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau

ELEMENTS = "Fe C Cr Mn Si Ni Co Mo W Nb Al P Cu Ti Ta Hf V B N O S".split()   # order used in the paper
PROPS = ["Yield stress", "UTS", "Elongation", "Reduction of area"]

# List A: average |SHAP| over the 246 samples -> shape (21, 4)
A = np.abs(np.load("shap_values.npy")).mean(axis=0)
# List B: pivot the csv to the same (21, 4) layout
csv = pd.read_csv("shap_importance.csv")
prop_order = list(csv["property"].unique())
B = np.column_stack([csv[csv.property == p].set_index("element").loc[ELEMENTS, "mean_abs_shap"].values
                     for p in prop_order])

rows = []
rng = np.random.default_rng(0)
for j, name in enumerate(PROPS):
    a, b = A[:, j], B[:, j]
    rho, p = spearmanr(a, b)
    tau, _ = kendalltau(a, b)
    topA5 = [ELEMENTS[i] for i in np.argsort(-a)[:5]]
    topB5 = [ELEMENTS[i] for i in np.argsort(-b)[:5]]
    topA10 = set(ELEMENTS[i] for i in np.argsort(-a)[:10])
    topB10 = set(ELEMENTS[i] for i in np.argsort(-b)[:10])
    # what overlap would pure chance give? shuffle list B 10,000 times
    null5 = [len(set(np.argsort(-rng.permutation(b))[:5]) & set(np.argsort(-a)[:5])) for _ in range(10000)]
    rows.append(dict(property=name, spearman_rho=rho, spearman_p=p, kendall_tau=tau,
                     top5_shared=len(set(topA5) & set(topB5)), top5_shared_elements=",".join(sorted(set(topA5) & set(topB5))),
                     top10_shared=len(topA10 & topB10), chance_top5_mean=np.mean(null5),
                     listA_top5=",".join(topA5), listB_top5=",".join(topB5)))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(3).to_string(index=False))
import os
out = "/mnt/user-data/outputs/" if os.path.isdir("/mnt/user-data/outputs") else ""
res.to_csv(out + "p1_2a_results.csv", index=False)
