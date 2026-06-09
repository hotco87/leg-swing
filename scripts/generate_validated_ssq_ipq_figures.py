from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


INTERFACE_ORDER = ["Controller", "Joycon-sit", "Leg-swing"]
COLORS = ["#8fc2df", "#ffc37a", "#93d196"]


def _quartiles_from_median_iqr(
    median: float,
    iqr: float,
    lower: float,
    upper: float,
) -> tuple[float, float]:
    q1 = median - iqr / 2.0
    q3 = median + iqr / 2.0
    if q1 < lower:
        q1 = lower
        q3 = min(upper, lower + iqr)
    if q3 > upper:
        q3 = upper
        q1 = max(lower, upper - iqr)
    return q1, q3


def _make_bxp_stats(
    med_iqr: list[tuple[float, float]],
    means: list[float],
    whislo: list[float],
    whishi: list[float],
    lower: float,
    upper: float,
) -> list[dict[str, float]]:
    stats = []
    for (median, iqr), mean, lo, hi in zip(med_iqr, means, whislo, whishi):
        q1, q3 = _quartiles_from_median_iqr(median, iqr, lower, upper)
        stats.append(
            {
                "med": median,
                "q1": q1,
                "q3": q3,
                "whislo": max(lower, lo),
                "whishi": min(upper, hi),
                "mean": mean,
                "fliers": [],
            }
        )
    return stats


def _plot_grouped_bxp(
    groups: list[str],
    med_iqr_by_group: dict[str, list[tuple[float, float]]],
    means_by_group: dict[str, list[float]],
    whislo_by_group: dict[str, list[float]],
    whishi_by_group: dict[str, list[float]],
    output: Path,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
    value_bounds: tuple[float, float],
) -> None:
    data = []
    positions = []
    for g_idx, group in enumerate(groups):
        data.extend(
            _make_bxp_stats(
                med_iqr_by_group[group],
                means_by_group[group],
                whislo_by_group[group],
                whishi_by_group[group],
                value_bounds[0],
                value_bounds[1],
            )
        )
        positions.extend([g_idx * 4, g_idx * 4 + 1, g_idx * 4 + 2])

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    bxp = ax.bxp(
        data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#e3342f",
            "markeredgecolor": "black",
            "markersize": 5,
        },
        medianprops={"color": "black", "linewidth": 1.7},
        whiskerprops={"color": "black", "linewidth": 1.5},
        capprops={"color": "black", "linewidth": 1.5},
    )
    for idx, patch in enumerate(bxp["boxes"]):
        patch.set_facecolor(COLORS[idx % len(COLORS)])
        patch.set_edgecolor("#333333")
        patch.set_alpha(0.82)
        patch.set_linewidth(1.2)

    ax.set_xticks([idx * 4 + 1 for idx in range(len(groups))], groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    handles = [Patch(facecolor=color, edgecolor="#333333", alpha=0.82) for color in COLORS]
    ax.legend(
        handles,
        INTERFACE_ORDER,
        title="Interface",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_grouped_stats(
    groups: list[str],
    stats_by_group: dict[str, list[dict[str, float]]],
    output: Path,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
) -> None:
    """Plot already-validated box statistics without changing the original values."""

    data = []
    positions = []
    for g_idx, group in enumerate(groups):
        for stat in stats_by_group[group]:
            data.append({**stat, "fliers": []})
        positions.extend([g_idx * 4, g_idx * 4 + 1, g_idx * 4 + 2])

    fig, ax = plt.subplots(figsize=(11.27, 5.94), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.82, top=0.72, bottom=0.15)
    bxp = ax.bxp(
        data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#e3342f",
            "markeredgecolor": "black",
            "markersize": 5.2,
        },
        medianprops={"color": "black", "linewidth": 1.8},
        whiskerprops={"color": "black", "linewidth": 1.55},
        capprops={"color": "black", "linewidth": 1.55},
        boxprops={"linewidth": 1.2},
    )
    for idx, patch in enumerate(bxp["boxes"]):
        patch.set_facecolor(COLORS[idx % len(COLORS)])
        patch.set_edgecolor("#333333")
        patch.set_alpha(0.82)

    ax.set_xticks([idx * 4 + 1 for idx in range(len(groups))], groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    interface_handles = [
        Patch(facecolor=color, edgecolor="#333333", alpha=0.82) for color in COLORS
    ]
    fig.legend(
        interface_handles,
        INTERFACE_ORDER,
        title="Interface",
        loc="center right",
        bbox_to_anchor=(0.985, 0.50),
        frameon=True,
    )

    element_handles = [
        Rectangle((0, 0), 1, 1, facecolor="#d9d9d9", edgecolor="black"),
        Line2D([0], [0], color="black", linewidth=2.2),
        Line2D(
            [0],
            [0],
            marker="D",
            color="black",
            markerfacecolor="#e3342f",
            markeredgecolor="black",
            linestyle="None",
            markersize=7,
        ),
    ]
    fig.legend(
        element_handles,
        ["IQR", "Median", "Mean"],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.98),
        ncol=3,
        frameon=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def generate_custom_section1(output: Path) -> None:
    groups = ["Enjoyment", "Physical Load", "Immersion", "Control"]
    stats = {
        "Enjoyment": [
            {"q1": 2.52, "q3": 4.36, "med": 3.40, "mean": 3.44, "whislo": 2.30, "whishi": 4.61},
            {"q1": 2.46, "q3": 4.38, "med": 3.50, "mean": 3.43, "whislo": 2.20, "whishi": 4.61},
            {"q1": 3.18, "q3": 4.38, "med": 3.90, "mean": 3.79, "whislo": 3.00, "whishi": 4.51},
        ],
        "Physical Load": [
            {"q1": 1.01, "q3": 2.40, "med": 1.20, "mean": 1.63, "whislo": 1.01, "whishi": 2.71},
            {"q1": 3.16, "q3": 4.76, "med": 3.80, "mean": 3.94, "whislo": 3.00, "whishi": 5.00},
            {"q1": 1.01, "q3": 3.07, "med": 1.01, "mean": 1.90, "whislo": 1.01, "whishi": 3.60},
        ],
        "Immersion": [
            {"q1": 1.72, "q3": 3.24, "med": 2.60, "mean": 2.50, "whislo": 1.50, "whishi": 3.41},
            {"q1": 2.80, "q3": 4.16, "med": 3.60, "mean": 3.50, "whislo": 2.60, "whishi": 4.30},
            {"q1": 3.21, "q3": 4.48, "med": 3.60, "mean": 3.81, "whislo": 3.10, "whishi": 4.71},
        ],
        "Control": [
            {"q1": 3.15, "q3": 4.26, "med": 3.70, "mean": 3.70, "whislo": 3.00, "whishi": 4.41},
            {"q1": 1.94, "q3": 3.38, "med": 2.90, "mean": 2.69, "whislo": 1.70, "whishi": 3.50},
            {"q1": 2.62, "q3": 4.30, "med": 3.50, "mean": 3.47, "whislo": 2.40, "whishi": 4.51},
        ],
    }
    _plot_grouped_stats(
        groups,
        stats,
        output,
        "Section 1 Custom Questionnaire",
        "Likert score (1-5)",
        (0.5, 5.2),
        [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
    )


def generate_custom_section2(output: Path) -> None:
    groups = ["Enjoyment", "Physical Load", "Immersion", "Control"]
    stats = {
        "Enjoyment": [
            {"q1": 2.94, "q3": 4.78, "med": 3.86, "mean": 3.78, "whislo": 2.00, "whishi": 5.00},
            {"q1": 2.67, "q3": 4.47, "med": 3.57, "mean": 3.54, "whislo": 1.76, "whishi": 5.00},
            {"q1": 3.49, "q3": 4.99, "med": 4.24, "mean": 4.13, "whislo": 2.72, "whishi": 5.00},
        ],
        "Physical Load": [
            {"q1": 1.01, "q3": 2.82, "med": 1.86, "mean": 2.03, "whislo": 1.01, "whishi": 3.80},
            {"q1": 3.02, "q3": 4.88, "med": 3.95, "mean": 3.85, "whislo": 2.08, "whishi": 5.00},
            {"q1": 1.04, "q3": 3.35, "med": 2.19, "mean": 2.35, "whislo": 1.04, "whishi": 4.51},
        ],
        "Immersion": [
            {"q1": 2.50, "q3": 3.88, "med": 3.19, "mean": 3.19, "whislo": 1.78, "whishi": 4.60},
            {"q1": 1.90, "q3": 3.37, "med": 2.63, "mean": 2.63, "whislo": 1.15, "whishi": 4.12},
            {"q1": 2.67, "q3": 4.41, "med": 3.54, "mean": 3.52, "whislo": 1.78, "whishi": 5.00},
        ],
        "Control": [
            {"q1": 3.48, "q3": 4.90, "med": 4.19, "mean": 4.11, "whislo": 2.75, "whishi": 5.00},
            {"q1": 2.53, "q3": 4.06, "med": 3.29, "mean": 3.29, "whislo": 1.74, "whishi": 4.84},
            {"q1": 2.94, "q3": 4.64, "med": 3.79, "mean": 3.74, "whislo": 2.08, "whishi": 5.00},
        ],
    }
    _plot_grouped_stats(
        groups,
        stats,
        output,
        "Section 2 Custom Questionnaire",
        "Likert score (1-5)",
        (0.5, 5.2),
        [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
    )


def generate_ssq(output: Path) -> None:
    groups = ["Nausea", "Oculomotor", "Disorientation", "Total Score"]
    med_iqr = {
        "Nausea": [(31.20, 65.04), (53.50, 58.02), (27.50, 37.07)],
        "Oculomotor": [(32.50, 80.85), (35.00, 58.02), (24.00, 57.84)],
        "Disorientation": [(64.00, 99.92), (41.00, 49.96), (44.00, 49.96)],
        "Total Score": [(47.00, 62.85), (51.00, 77.36), (36.00, 53.18)],
    }
    means = {
        "Nausea": [36.84, 53.78, 28.37],
        "Oculomotor": [44.21, 37.70, 31.80],
        "Disorientation": [68.03, 41.63, 44.33],
        "Total Score": [48.38, 53.78, 37.82],
    }
    whislo = {group: [0.0, 0.0, 0.0] for group in groups}
    whishi = {
        "Nausea": [99.0, 112.0, 65.0],
        "Oculomotor": [129.0, 93.0, 92.0],
        "Disorientation": [164.0, 92.0, 94.0],
        "Total Score": [110.0, 129.0, 90.0],
    }
    _plot_grouped_bxp(
        groups,
        med_iqr,
        means,
        whislo,
        whishi,
        output,
        "Simulator Sickness Questionnaire",
        "SSQ score",
        (-8.0, 170.0),
        [0, 20, 40, 60, 80, 100, 120, 140, 160],
        (0.0, 180.0),
    )


def generate_ipq(output: Path) -> None:
    groups = ["Involvement", "Realism", "Spatial Presence", "General Score"]
    med_iqr = {
        "Involvement": [(4.12, 1.22), (4.38, 1.16), (4.40, 0.95)],
        "Realism": [(3.29, 1.72), (3.54, 1.98), (3.90, 1.53)],
        "Spatial Presence": [(4.45, 1.87), (4.75, 1.72), (5.18, 1.32)],
        "General Score": [(3.86, 2.85), (4.95, 2.28), (5.19, 1.75)],
    }
    means = {
        "Involvement": [4.12, 4.38, 4.40],
        "Realism": [3.29, 3.54, 3.90],
        "Spatial Presence": [4.43, 4.71, 5.13],
        "General Score": [3.80, 4.72, 5.02],
    }
    whislo = {
        "Involvement": [2.90, 3.20, 3.50],
        "Realism": [1.50, 1.50, 2.50],
        "Spatial Presence": [2.60, 3.00, 3.85],
        "General Score": [1.00, 2.50, 3.30],
    }
    whishi = {group: [6.0, 6.0, 6.0] for group in groups}
    whishi["Involvement"] = [5.35, 5.55, 5.35]
    whishi["Realism"] = [5.05, 5.35, 5.35]
    _plot_grouped_bxp(
        groups,
        med_iqr,
        means,
        whislo,
        whishi,
        output,
        "Igroup Presence Questionnaire",
        "IPQ score (0-6)",
        (-0.35, 6.35),
        [0, 1, 2, 3, 4, 5, 6],
        (0.0, 6.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate validated manuscript Figure 7 through Figure 10.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for PNG outputs.")
    args = parser.parse_args()
    generate_custom_section1(args.output / "fig11_custom_q_section1_boxplot.png")
    generate_custom_section2(args.output / "fig12_custom_q_section2_boxplot.png")
    generate_ssq(args.output / "fig13_ssq_boxplot.png")
    generate_ipq(args.output / "fig14_ipq_boxplot.png")


if __name__ == "__main__":
    main()
