"""Does the company ranking survive changes to the composite score weights?"""
import numpy as np
import pandas as pd

BASE = {"altman": 0.40, "profitability": 0.25, "liquidity": 0.20, "efficiency": 0.15}


def weight_sensitivity(scores, base=BASE, spread=0.5, n=5000, seed=42):
    """scores: one row per company, one column per component, higher = safer.
    Each weight is scaled by a random factor in [1-spread, 1+spread],
    then the weights are renormalised to sum to 1."""
    rng = np.random.default_rng(seed)
    cols = list(base)
    b = np.array([base[c] for c in cols])
    w = b * rng.uniform(1 - spread, 1 + spread, size=(n, len(b)))
    w /= w.sum(axis=1, keepdims=True)

    base_rank = pd.Series(scores[cols].values @ b, index=scores.index).rank(ascending=False)
    ranks = pd.DataFrame(scores[cols].values @ w.T, index=scores.index).rank(ascending=False)

    return pd.DataFrame({
        "base_rank": base_rank,
        "best_rank": ranks.min(axis=1),
        "worst_rank": ranks.max(axis=1),
        "pct_unchanged": ranks.eq(base_rank, axis=0).mean(axis=1) * 100,
    }).sort_values("base_rank")


if __name__ == "__main__":
    from scoring_model import calculate_extended_metrics, calculate_composite_scores

    df = calculate_composite_scores(calculate_extended_metrics())
    latest = df[df["year"] == df.groupby("ticker")["year"].transform("max")].set_index("ticker")
    scores = latest[[f"{c}_score" for c in BASE]]
    scores.columns = list(BASE)
    print(weight_sensitivity(scores).round(1))
