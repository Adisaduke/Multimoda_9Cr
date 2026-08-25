"""
Significance Test — confirms whether the composition/image/multimodal
NMAE tie is statistically real, using a paired test across the SAME
87 folds (same seed+fold, same held-out alloy) for each model pair.
Paired because it's the same test cases each time — this is the
correct test, not an unpaired comparison.

Uses only files already saved from Phase 8 LOOCV — no training, no
GPU, seconds to run.

Run: python -m src.evaluation.significance_test
"""

from scipy.stats import wilcoxon, ttest_rel

from src.evaluation.ablation_comparison import load_fold_nmae, MODELS


def run_significance_tests():
    fold_data = {m: load_fold_nmae(m) for m in MODELS}

    # Merge on (seed, fold) so we're comparing the SAME held-out alloy
    # across models — required for a valid paired test.
    merged = fold_data["composition"][["seed", "fold", "overall_NMAE"]].rename(
        columns={"overall_NMAE": "composition"}
    )
    for m in ["image", "multimodal"]:
        merged = merged.merge(
            fold_data[m][["seed", "fold", "overall_NMAE"]].rename(columns={"overall_NMAE": m}),
            on=["seed", "fold"],
        )

    print(f"Paired folds available: {len(merged)}\n")

    pairs = [("multimodal", "composition"), ("multimodal", "image"), ("image", "composition")]

    for a, b in pairs:
        diff = merged[a] - merged[b]
        t_stat, t_p = ttest_rel(merged[a], merged[b])
        w_stat, w_p = wilcoxon(merged[a], merged[b])

        print(f"{a} vs {b}:")
        print(f"  Mean difference (NMAE): {diff.mean():+.4f}")
        print(f"  Paired t-test:   p = {t_p:.4f}")
        print(f"  Wilcoxon test:   p = {w_p:.4f}")
        print(f"  {'Statistically significant (p<0.05)' if w_p < 0.05 else 'NOT statistically significant — consistent with a real tie'}")
        print()


if __name__ == "__main__":
    run_significance_tests()
