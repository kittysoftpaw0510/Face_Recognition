"""
Face Recognition Model Evaluation Framework

A comprehensive framework for evaluating face recognition models for iOS deployment.
"""

__version__ = "1.0.0"
__author__ = "Face Recognition Team"
__title__ = "face-recognition-bakeoff"
__description__ = "iOS Face Recognition Model Evaluation Framework"

# Core components
from .models import ModelRegistry
from .evaluation import Evaluator
from .config import Config
from .utils import setup_logging

__all__ = [
    'ModelRegistry',
    'Evaluator', 
    'Config',
    'setup_logging'
]
