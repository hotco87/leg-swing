from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


INTERFACE_ORDER = ["controller", "joycon-sit", "legswing"]
INTERFACE_LABELS = {
    "controller": "Controller",
    "joycon-sit": "Joycon-sit",
    "legswing": "Leg-swing",
}


def padded_ylim(values: pd.Series, lower_floor: float | None = None, upper_ceiling: float | None = None) -> tuple[float, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return (0.0, 1.0)
    vmin = float(values.min())
    vmax = float(values.max())
    span = max(vmax - vmin, 1.0)
    pad = 0.08 * span
    lower = vmin - pad
    upper = vmax + pad
    if lower_floor is not None:
        lower = min(lower_floor, lower)
    if upper_ceiling is not None:
        upper = max(upper_ceiling, upper)
    return lower, upper


def custom_questionnaire_boxplot(
    long: pd.DataFrame,
    section: str,
    output: str | Path,
    title: str | None = None,
) -> Path:
    """Generate custom-questionnaire boxplots with explicit y-axis padding."""

    subset = long[long["section"].eq(section)].copy()
    subscales = ["Enjoyment", "Physical Load", "Immersion", "Control"]
    positions = []
    labels = []
    data = []
    colors = ["#6baed6", "#fdae6b", "#74c476"]

    for s_idx, subscale in enumerate(subscales):
        base = s_idx * 4
        labels.append(subscale)
        for i, interface in enumerate(INTERFACE_ORDER):
            values = subset[
                subset["subscale"].eq(subscale) & subset["interface"].eq(interface)
            ]["score"].dropna()
            data.append(values)
            positions.append(base + i)

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
    )
    for patch, color in zip(box["boxes"], colors * len(subscales)):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_xticks([i * 4 + 1 for i in range(len(subscales))], labels)
    ax.set_ylabel("Likert score (1-5)")
    ax.set_title(title or f"{section} Custom Questionnaire")
    ax.set_ylim(0.0, 5.6)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        [box["boxes"][0], box["boxes"][1], box["boxes"][2]],
        [INTERFACE_LABELS[x] for x in INTERFACE_ORDER],
        title="Interface",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def grouped_boxplot(
    long: pd.DataFrame,
    output: str | Path,
    subscales: list[str],
    title: str,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
    legend_location: str = "upper center",
) -> Path:
    """Create grouped interface boxplots with stable y-axis padding."""

    colors = ["#6baed6", "#fdae6b", "#74c476"]
    data = []
    positions = []
    for s_idx, subscale in enumerate(subscales):
        base = s_idx * 4
        for i, interface in enumerate(INTERFACE_ORDER):
            values = long[
                long["subscale"].eq(subscale) & long["interface"].eq(interface)
            ]["score"].dropna()
            data.append(values)
            positions.append(base + i)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#d62728",
            "markeredgecolor": "black",
            "markersize": 4,
        },
        medianprops={"color": "black", "linewidth": 1.4},
        flierprops={
            "marker": "o",
            "markerfacecolor": "#555555",
            "markeredgecolor": "black",
            "markersize": 3,
        },
    )
    for patch, color in zip(box["boxes"], colors * len(subscales)):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#333333")

    ax.set_xticks([i * 4 + 1 for i in range(len(subscales))], subscales)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(*padded_ylim(long["score"]))
    ax.grid(axis="y", alpha=0.25)
    handles = [Patch(facecolor=color, edgecolor="#333333", alpha=0.65) for color in colors]
    if legend_location == "upper center":
        ax.legend(
            handles,
            [INTERFACE_LABELS[x] for x in INTERFACE_ORDER],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.12),
            ncol=3,
            frameon=True,
        )
    elif legend_location == "right":
        ax.legend(
            handles,
            [INTERFACE_LABELS[x] for x in INTERFACE_ORDER],
            title="Interface",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=True,
        )
    else:
        ax.legend(handles, [INTERFACE_LABELS[x] for x in INTERFACE_ORDER], loc=legend_location)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def ssq_boxplot(long: pd.DataFrame, output: str | Path) -> Path:
    upper = max(20.0, float(pd.to_numeric(long["score"], errors="coerce").max()) * 1.08)
    return grouped_boxplot(
        long,
        output,
        ["Nausea", "Oculomotor", "Disorientation", "Total Score"],
        "Simulator Sickness Questionnaire",
        "SSQ score",
        ylim=(-5.0, upper),
        legend_location="right",
    )


def ipq_boxplot(long: pd.DataFrame, output: str | Path) -> Path:
    return grouped_boxplot(
        long,
        output,
        ["Involvement", "Realism", "Spatial Presence", "General Score"],
        "Igroup Presence Questionnaire",
        "IPQ score (0-6)",
        ylim=(-0.25, 6.5),
        legend_location="right",
    )
