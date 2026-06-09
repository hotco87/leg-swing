from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from leg_swing.figures import custom_questionnaire_boxplot, ipq_boxplot, ssq_boxplot
from leg_swing.questionnaire import parse_custom_questionnaire, parse_ipq, parse_ssq


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript Figures 7-10.")
    parser.add_argument("--questionnaire", type=Path, required=True, help="User-study questionnaire XLSX.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for manuscript PNG outputs.")
    parser.add_argument(
        "--regenerate-ssq-ipq",
        action="store_true",
        help=(
            "Regenerate SSQ/IPQ boxplots from the spreadsheet. Leave this off "
            "when preserving the validated revision manuscript Figure 9/10 images."
        ),
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    custom_long, _, _ = parse_custom_questionnaire(args.questionnaire)
    written = [
        custom_questionnaire_boxplot(
            custom_long,
            "Section 1",
            args.output / "fig11_custom_q_section1_boxplot.png",
            "Section 1 Custom Questionnaire",
        ),
        custom_questionnaire_boxplot(
            custom_long,
            "Section 2",
            args.output / "fig12_custom_q_section2_boxplot.png",
            "Section 2 Custom Questionnaire",
        ),
    ]
    if args.regenerate_ssq_ipq:
        ssq_long = parse_ssq(args.questionnaire)
        ipq_long = parse_ipq(args.questionnaire)
        written.extend(
            [
                ssq_boxplot(ssq_long, args.output / "fig13_ssq_boxplot.png"),
                ipq_boxplot(ipq_long, args.output / "fig14_ipq_boxplot.png"),
            ]
        )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
