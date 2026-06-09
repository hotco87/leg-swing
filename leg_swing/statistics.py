from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Compute Cronbach's alpha using complete item pairs."""

    clean = items.apply(pd.to_numeric, errors="coerce").dropna()
    if clean.shape[1] < 2 or clean.shape[0] < 2:
        return float("nan")
    item_variance = clean.var(axis=0, ddof=1).sum()
    total_variance = clean.sum(axis=1).var(ddof=1)
    if total_variance == 0 or np.isnan(total_variance):
        return float("nan")
    k = clean.shape[1]
    return float(k / (k - 1) * (1 - item_variance / total_variance))


def iqr(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.quantile(0.75) - values.quantile(0.25))


def summarize_long(
    data: pd.DataFrame,
    value_col: str = "score",
    group_cols: tuple[str, ...] = ("section", "subscale", "interface"),
) -> pd.DataFrame:
    """Return median, IQR, mean, SD, and n for long-format data."""

    rows = []
    for keys, group in data.groupby(list(group_cols), dropna=False):
        values = pd.to_numeric(group[value_col], errors="coerce").dropna()
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(
            n=int(values.shape[0]),
            median=float(values.median()) if len(values) else float("nan"),
            iqr=iqr(values),
            mean=float(values.mean()) if len(values) else float("nan"),
            sd=float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, preserving original order."""

    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def repeated_measures_tests(
    data: pd.DataFrame,
    participant_col: str = "participant",
    condition_col: str = "interface",
    value_col: str = "score",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Friedman and pairwise Wilcoxon tests for repeated-measures data."""

    from scipy.stats import friedmanchisquare, wilcoxon

    wide = data.pivot_table(
        index=participant_col,
        columns=condition_col,
        values=value_col,
        aggfunc="mean",
    ).dropna()
    conditions = list(wide.columns)
    if len(conditions) < 2 or wide.empty:
        return pd.DataFrame(), pd.DataFrame()

    statistic, p_value = friedmanchisquare(*[wide[c].to_numpy() for c in conditions])
    omnibus = pd.DataFrame(
        [{"test": "Friedman", "statistic": float(statistic), "p": float(p_value), "n": int(len(wide))}]
    )

    pairs = []
    raw_p = []
    for i, left in enumerate(conditions):
        for right in conditions[i + 1 :]:
            stat, p = wilcoxon(wide[left], wide[right], zero_method="wilcox")
            raw_p.append(float(p))
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "statistic": float(stat),
                    "p": float(p),
                    "n": int(len(wide)),
                }
            )
    for row, adjusted in zip(pairs, holm_adjust(raw_p)):
        row["p_holm"] = adjusted
    return omnibus, pd.DataFrame(pairs)
