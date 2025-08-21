"""
Buffalo_M Model Implementation

Buffalo_M is a medium-size ArcFace ResNet50-based face recognition model from InsightFace.
It provides balanced accuracy and performance for production deployment.
"""

import cv2
from typing import Dict, Any
from insightface.app import FaceAnalysis
from .base_model import BaseFaceRecognitionModel


class BuffaloMModel(BaseFaceRecognitionModel):
    """Buffalo_M (ArcFace ResNet50) face recognition model using InsightFace."""
    
    def _initialize_model(self):
        """Initialize Buffalo_M model."""
        model_name = self.config.get('model_name', 'buffalo_m')
        
        try:
            self.app = FaceAnalysis(name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Buffalo_M model '{model_name}': {e}")
        
        ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
