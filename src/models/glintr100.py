"""
GlintR100 Model Implementation

GlintR100 is a high-performance face recognition model trained on large-scale datasets.
It provides excellent accuracy for face recognition tasks with ResNet100 backbone.
"""

import cv2
from typing import Dict, Any
from insightface.app import FaceAnalysis
from .base_model import BaseFaceRecognitionModel


class GlintR100Model(BaseFaceRecognitionModel):
    """GlintR100 face recognition model using InsightFace."""
    
    def _initialize_model(self):
        """Initialize GlintR100 model."""
        model_name = self.config.get('model_name', 'glintr100')

        try:
            # Only use the specific model - no fallbacks
            self.app = FaceAnalysis(name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize GlintR100 model '{model_name}': {e}")

        ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
