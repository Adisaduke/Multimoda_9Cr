"""P1.3 - Why is MC Dropout coverage so low (16.6 to 30.5% vs 95%)?  What would fix it?
Uses the held-out (LOOCV) predictions in all_predictions.csv and the MC Dropout mean std values from Table 10.
 A) How big are the REAL held-out errors compared with the MC Dropout interval half-width (1.96 x std)?
 B) How much of the variation is inside each alloy (test temperature etc.), which no per-alloy model can explain?
 C) If we calibrate the interval from the other alloys' errors (leave-one-alloy-out, conformal-style), what coverage and width do we get?
"""
import numpy as np, pandas as pd
P = {"Yield Stress, [MPa]": "YS", "Ultimate Tensile Stress, [MPa]": "UTS",
     "Tensile elongation [%]": "Elongation", "Reduction area [%]": "Reduction of area"}
# mean MC Dropout std per model and property, copied from manuscript Table 10 (order YS, UTS, El, RA)
MC_STD = {"composition": [43.617, 55.96, 2.424, 2.326],
          "image":       [23.518, 31.026, 1.49, 1.418],
          "multimodal":  [23.273, 30.945, 1.39, 1.507]}
d = pd.read_csv("all_predictions.csv")
rows = []
for model in ["composition", "image", "multimodal"]:
    for k, (col, short) in enumerate(P.items()):
        g = d[d.model == model].copy()
        g["res"] = g[col + "_pred"] - g[col + "_true"]
        g["abs"] = g["res"].abs()
        mc_half = 1.96 * MC_STD[model][k]
        q95 = g["abs"].quantile(0.95)
        cov_mc_heldout = (g["abs"] <= mc_half).mean()               # MC interval applied to held-out errors
        within_sd = g.groupby(["seed", "Alloy"])[col + "_true"].std().mean()   # spread of true values inside one alloy
        # leave-one-alloy-out calibration: width from the other 28 alloys, test on the left-out alloy
        cov, widths = [], []
        for a in g["Alloy"].unique():
            q = g.loc[g.Alloy != a, "abs"].quantile(0.95)
            test = g.loc[g.Alloy == a, "abs"]
            cov.append((test <= q).mean()); widths.append(q)
        w = np.array([len(g[g.Alloy == a]) for a in g["Alloy"].unique()])
        rows.append(dict(model=model, property=short, MAE_heldout=g["abs"].mean(),
                         MC_half_width=mc_half, real_95pct_error=q95, widen_factor_needed=q95 / mc_half,
                         coverage_of_MC_interval_on_heldout=cov_mc_heldout,
                         within_alloy_SD_true=within_sd, MC_std=MC_STD[model][k],
                         calibrated_coverage_LOAO=np.average(cov, weights=w), calibrated_half_width=np.mean(widths)))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(3).to_string(index=False))
import os
o = "/mnt/user-data/outputs/" if os.path.isdir("/mnt/user-data/outputs") else ""
res.to_csv(o + "p1_3_results.csv", index=False)
