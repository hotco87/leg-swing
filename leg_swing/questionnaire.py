from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .statistics import cronbach_alpha, summarize_long


@dataclass(frozen=True)
class QuestionnaireMapping:
    """Column positions for the study questionnaire spreadsheet.

    Positions are zero-based and match the submitted study spreadsheet layout.
    Physical Load uses the tired item plus reverse-coded long-time-use item,
    which reproduces the manuscript's reported alpha values.
    """

    participant: int = 2
    interface: int = 3
    section1: dict[str, tuple[int, ...]] | None = None
    section2: dict[str, tuple[int, ...]] | None = None
    reverse_code_1_to_5: tuple[int, ...] = (53, 54)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "section1",
            self.section1
            or {
                "Enjoyment": (20,),
                "Physical Load": (22, 53),
                "Immersion": (21, 24),
                "Control": (26, 27),
            },
        )
        object.__setattr__(
            self,
            "section2",
            self.section2
            or {
                "Enjoyment": (30,),
                "Physical Load": (32, 54),
                "Immersion": (31, 33),
                "Control": (36, 37),
            },
        )


def _score_items(df: pd.DataFrame, columns: tuple[int, ...], reverse_columns: set[int]) -> pd.DataFrame:
    scored = pd.DataFrame()
    for col in columns:
        values = pd.to_numeric(df.iloc[:, col], errors="coerce")
        if col in reverse_columns:
            values = 6 - values
        scored[str(col)] = values
    return scored


def parse_custom_questionnaire(
    spreadsheet: str | Path,
    mapping: QuestionnaireMapping = QuestionnaireMapping(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse custom questionnaire scores into long, summary, and reliability tables."""

    df = pd.read_excel(spreadsheet)
    reverse = set(mapping.reverse_code_1_to_5)
    rows = []
    reliability_rows = []
    sections = {"Section 1": mapping.section1, "Section 2": mapping.section2}

    for section, subscales in sections.items():
        for subscale, columns in subscales.items():
            item_scores = _score_items(df, columns, reverse)
            alpha = cronbach_alpha(item_scores) if len(columns) > 1 else float("nan")
            reliability_rows.append(
                {
                    "section": section,
                    "subscale": subscale,
                    "n_items": len(columns),
                    "n_complete": int(item_scores.dropna().shape[0]),
                    "cronbach_alpha": alpha,
                    "columns": ",".join(str(c) for c in columns),
                }
            )
            score = item_scores.mean(axis=1, skipna=False)
            for idx, value in score.items():
                rows.append(
                    {
                        "participant": df.iloc[idx, mapping.participant],
                        "interface": df.iloc[idx, mapping.interface],
                        "section": section,
                        "subscale": subscale,
                        "score": value,
                    }
                )

    long = pd.DataFrame(rows)
    summary = summarize_long(long)
    reliability = pd.DataFrame(reliability_rows)
    return long, summary, reliability


def parse_ssq(spreadsheet: str | Path, mapping: QuestionnaireMapping = QuestionnaireMapping()) -> pd.DataFrame:
    """Parse Simulator Sickness Questionnaire scores into long format.

    The spreadsheet records SSQ symptoms on a 1-4 scale. The standard SSQ
    scoring uses 0-3 symptom severity, so values are shifted by one point before
    applying the Kennedy et al. weighting factors.
    """

    df = pd.read_excel(spreadsheet)
    symptoms = df.iloc[:, 4:20].apply(pd.to_numeric, errors="coerce") - 1
    nausea = [0, 5, 6, 7, 8, 14, 15]
    oculomotor = [0, 1, 2, 3, 4, 8, 10]
    disorientation = [4, 7, 9, 10, 11, 12, 13]
    scores = pd.DataFrame(
        {
            "Nausea": symptoms.iloc[:, nausea].sum(axis=1) * 9.54,
            "Oculomotor": symptoms.iloc[:, oculomotor].sum(axis=1) * 7.58,
            "Disorientation": symptoms.iloc[:, disorientation].sum(axis=1) * 13.92,
            "Total Score": symptoms.sum(axis=1) * 3.74,
        }
    )
    return _scores_to_long(df, scores, "SSQ", mapping)


def parse_ipq(spreadsheet: str | Path, mapping: QuestionnaireMapping = QuestionnaireMapping()) -> pd.DataFrame:
    """Parse Igroup Presence Questionnaire scores into long format.

    IPQ items are converted from the recorded 1-7 scale to a 0-6 scale. Negatively
    worded items are reverse-coded before subscale averaging.
    """

    df = pd.read_excel(spreadsheet)
    items = df.iloc[:, 39:53].apply(pd.to_numeric, errors="coerce") - 1
    reverse = {2, 3, 6, 8}
    for col in reverse:
        items.iloc[:, col] = 6 - items.iloc[:, col]
    scores = pd.DataFrame(
        {
            "Involvement": items.iloc[:, [6, 7, 8, 9]].mean(axis=1, skipna=False),
            "Realism": items.iloc[:, [10, 11, 12, 13]].mean(axis=1, skipna=False),
            "Spatial Presence": items.iloc[:, [1, 2, 3, 4, 5]].mean(axis=1, skipna=False),
            "General Score": items.iloc[:, [0]].mean(axis=1, skipna=False),
        }
    )
    return _scores_to_long(df, scores, "IPQ", mapping)


def _scores_to_long(
    source: pd.DataFrame,
    scores: pd.DataFrame,
    section: str,
    mapping: QuestionnaireMapping,
) -> pd.DataFrame:
    rows = []
    for idx, score_row in scores.iterrows():
        for subscale, value in score_row.items():
            rows.append(
                {
                    "participant": source.iloc[idx, mapping.participant],
                    "interface": source.iloc[idx, mapping.interface],
                    "section": section,
                    "subscale": subscale,
                    "score": value,
                }
            )
    return pd.DataFrame(rows)
