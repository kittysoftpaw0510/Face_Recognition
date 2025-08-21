"""
Buffalo_L Model Implementation

Buffalo_L is a high-performance face recognition model from InsightFace.
It provides excellent accuracy and is well-suited for production deployment.
"""

import cv2
from typing import Dict, Any
from insightface.app import FaceAnalysis
from .base_model import BaseFaceRecognitionModel


class BuffaloLModel(BaseFaceRecognitionModel):
    """Buffalo_L face recognition model using InsightFace."""
    
    def _initialize_model(self):
        """Initialize Buffalo_L model."""
        model_name = self.config.get('model_name', 'buffalo_l')
        
        try:
            self.app = FaceAnalysis(name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Buffalo_L model: {e}")
        
        ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
