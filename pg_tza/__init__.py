"""
PG-TZA-Net: Physics-Guided Tri-Zone Collaborative Network with Calibrated Uncertainty
for Cross-Center Breast Ultrasound Recognition.
"""

from .wavelet_physics import HaarDWT2D, HaarIDWT2D, WFSSM, TriZoneAnatomicalAttention
from .models import PGTZANet, build_model
from .losses import PGTZATotalLoss, EvidentialClassificationLoss, SegmentationHybridLoss
from .metrics import (
    compute_classification_metrics,
    compute_segmentation_metrics_batch,
    delong_roc_test,
    stratified_5fold_delong_test,
    decision_curve_analysis,
)

__version__ = "1.0.0"
__all__ = [
    "HaarDWT2D",
    "HaarIDWT2D",
    "WFSSM",
    "TriZoneAnatomicalAttention",
    "PGTZANet",
    "build_model",
    "PGTZATotalLoss",
    "EvidentialClassificationLoss",
    "SegmentationHybridLoss",
    "compute_classification_metrics",
    "compute_segmentation_metrics_batch",
    "delong_roc_test",
    "stratified_5fold_delong_test",
    "decision_curve_analysis",
]
