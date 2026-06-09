# Leg-swing Interface Reproducibility Code

This repository contains reference code for the pressure-sensor preprocessing,
speed and tilt-angle inference, questionnaire parsing, statistical summaries,
and figure generation used in the Leg-swing seated VR locomotion study.

Raw participant-level data and pressure logs are not committed to this
repository. Place local data under `data/private/` or pass explicit file paths
to the scripts.

## Layout

- `leg_swing/pressure.py`: pressure-frame parsing, preprocessing, speed
  inference, and tilt-angle inference.
- `leg_swing/questionnaire.py`: parser for the user-study questionnaire
  spreadsheet and custom questionnaire subscale scoring.
- `leg_swing/statistics.py`: repeated-measures summaries, Friedman tests,
  Wilcoxon post hoc tests, Holm correction, and Cronbach's alpha.
- `leg_swing/figures.py`: boxplot helpers with y-axis padding for the
  manuscript figures.
- `scripts/parse_repository.py`: repository/data-folder parser that produces a
  manifest and optional questionnaire outputs.
- `scripts/generate_figures.py`: regenerates the custom-questionnaire boxplots
  used for manuscript Figure 7 and Figure 8.
- `scripts/generate_validated_ssq_ipq_figures.py`: regenerates the validated
  questionnaire boxplots used for manuscript Figure 7 through Figure 10.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Example Usage

Parse a local data folder:

```bash
python scripts/parse_repository.py --input data/private --output outputs/parsed
```

Parse a questionnaire spreadsheet directly:

```bash
python scripts/parse_repository.py ^
  --questionnaire "data/private/VR_sit_user_test2.xlsx" ^
  --output outputs/questionnaire
```

The parser writes:

- `manifest.json`: discovered files and inferred file roles.
- `custom_questionnaire_long.csv`: participant/interface/subscale long table.
- `custom_questionnaire_summary.csv`: median and IQR summaries.
- `custom_questionnaire_reliability.csv`: Cronbach's alpha by section/subscale.

Regenerate manuscript questionnaire figures:

```bash
python scripts/generate_figures.py ^
  --questionnaire "data/private/VR_sit_user_test2.xlsx" ^
  --output outputs/figures

python scripts/generate_validated_ssq_ipq_figures.py ^
  --output outputs/figures
```

The validated figure script preserves the manuscript-reported median/IQR and
mean markers while applying the revised y-axis padding.

## Data Notes

The default questionnaire mapping follows the manuscript table:

- Enjoyment: single enjoyment item.
- Physical Load: tired item plus reverse-coded long-time-use item.
- Immersion: unity-with-character and immersion items.
- Control: intended movement and delay items.

If the spreadsheet column order differs from the study sheet, update
`QuestionnaireMapping` in `leg_swing/questionnaire.py` or pass an explicit
mapping from downstream code.
