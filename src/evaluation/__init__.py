"""
Evaluation Package

This package contains evaluation metrics and utilities for
assessing face recognition model performance.
"""

from .metrics import *

__all__ = [
    'compute_retrieval_metrics',
    'compute_similarity_distributions',
    'evaluate_child_adult_confusion',
    'create_similarity_plots'
]
