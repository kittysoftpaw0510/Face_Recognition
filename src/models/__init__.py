"""
Face Recognition Models Package

This package contains implementations for face recognition models for iOS deployment evaluation.

Models defined in config/models.yaml:
- Buffalo_L (InsightFace) - High-performance model (512D)
- Buffalo_S (InsightFace) - Lightweight MobileFaceNet (512D)
- Buffalo_M (InsightFace) - Medium ArcFace ResNet50 (512D)
- W600K MobileFaceNet (InsightFace) - Pure MobileFaceNet (512D)
- GlintR100 (InsightFace) - Large-scale trained model (512D)
"""

# Base model
from .base_model import BaseFaceRecognitionModel

# Models from config/models.yaml
from .buffalo_l import BuffaloLModel
from .buffalo_s import BuffaloSModel
from .buffalo_m import BuffaloMModel
from .w600k_mbf import W600KMobileFaceNetModel
from .glintr100 import GlintR100Model

__all__ = [
    'BaseFaceRecognitionModel',
    'BuffaloLModel',
    'BuffaloSModel',
    'BuffaloMModel',
    'W600KMobileFaceNetModel',
    'GlintR100Model'
]
