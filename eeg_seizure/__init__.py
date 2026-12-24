"""Synthetic EEG seizure onset detector (research/education only).

Not a medical device. All data is simulated; see README for caveats.
"""
from .evaluate import alarms_from_predictions, event_metrics, roc_auc, window_metrics
from .features import FEATURE_NAMES, extract_dataset, extract_windows, window_features
from .model import MLP, BandPowerThresholdBaseline, StandardScaler, gradient_check
from .synth import Recording, Seizure, generate_cohort, patient_split

__version__ = "1.0.0"
__all__ = [
    "MLP", "BandPowerThresholdBaseline", "StandardScaler", "gradient_check",
    "FEATURE_NAMES", "extract_dataset", "extract_windows", "window_features",
    "Recording", "Seizure", "generate_cohort", "patient_split",
    "alarms_from_predictions", "event_metrics", "roc_auc", "window_metrics",
]
