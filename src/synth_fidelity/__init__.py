"""Fidelity comparison of synthetic vs. real categorical data against a real baseline."""
from .evaluate import compare
from .report import BASELINE, FidelityReport

__all__ = ["compare", "FidelityReport", "BASELINE"]
__version__ = "0.1.0"
