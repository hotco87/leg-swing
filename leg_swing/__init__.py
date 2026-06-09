"""Reference code for the Leg-swing seated VR locomotion study."""

from .pressure import (
    PressureConfig,
    estimate_speed,
    estimate_tilt,
    load_pressure_frames,
    preprocess_pressure_window,
)
from .questionnaire import QuestionnaireMapping, parse_custom_questionnaire
from .statistics import cronbach_alpha, repeated_measures_tests, summarize_long

__all__ = [
    "PressureConfig",
    "QuestionnaireMapping",
    "cronbach_alpha",
    "estimate_speed",
    "estimate_tilt",
    "load_pressure_frames",
    "parse_custom_questionnaire",
    "preprocess_pressure_window",
    "repeated_measures_tests",
    "summarize_long",
]
