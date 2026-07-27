"""Public API for FElectronCrossings."""

from .api import FElectronCrossings
from .crossings import CrossingConfig, DEFAULT_DIRECTIONS
from .models import AnalysisResult, CrossingEvent, SpectrumResult

__all__ = [
    "AnalysisResult",
    "CrossingConfig",
    "CrossingEvent",
    "DEFAULT_DIRECTIONS",
    "FElectronCrossings",
    "SpectrumResult",
]

__version__ = "0.1.0"
