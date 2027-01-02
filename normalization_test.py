"""Do company rankings depend on how the metrics are normalized?"""
import numpy as np
import pandas as pd

import scoring_model as sm


def _orient(scores, higher_is_better):
    return scores if higher_is_better else 100 - scores


def percentile_rank(series, higher_is_better=True):
    ranks = series.rank()
    return _orient((ranks - 1) / (ranks.count() - 1) * 100, higher_is_better)


def winsorized_minmax(series, higher_is_better=True):
    clipped = series.clip(series.quantile(0.05), series.quantile(0.95))
    return sm.normalize_score(clipped, higher_is_better)


def z_score(series, higher_is_better=True):
    """Mean 50, 15 points per standard deviation, limited to 0-100."""
    z = (series - series.mean()) / series.std()
    return _orient((50 + 15 * z).clip(0, 100), higher_is_better)


def robust(series, higher_is_better=True):
    """Like z_score, using median and interquartile range."""
    iqr = series.quantile(0.75) - series.quantile(0.25)
    z = (series - series.median()) / iqr
    return _orient((50 + 20 * z).clip(0, 100), higher_is_better)


METHODS = {
    "minmax": sm.normalize_score,
    "percentile": percentile_rank,
    "winsorized": winsorized_minmax,
    "z_score": z_score,
    "robust": robust,
}


def compare(df):
    """Latest-year rank (1 = healthiest) for each company under each method."""
    ranks = {}
    for name, method in METHODS.items():
        scored = sm.calculate_composite_scores(df, normalize=method)
        latest = scored[scored["year"] == scored.groupby("ticker")["year"].transform("max")]
        ranks[name] = latest.set_index("ticker")["composite_score"].rank(ascending=False)
    return pd.DataFrame(ranks).sort_values("minmax")


if __name__ == "__main__":
    data = sm.calculate_extended_metrics()
    table = compare(data)
    print("Rank by method (1 = healthiest)")
    print(table.astype(int))
    # Spearman correlation = Pearson correlation of the ranks
    print("\nRank agreement with min-max (1.0 = identical)")
    print(table.corr()["minmax"].round(2))
