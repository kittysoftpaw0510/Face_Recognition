"""
Buffalo_S Model Implementation

Buffalo_S is a lightweight MobileFaceNet-based face recognition model from InsightFace.
It provides good accuracy with low computational requirements, optimized for mobile deployment.
"""

import cv2
from typing import Dict, Any
from insightface.app import FaceAnalysis
from .base_model import BaseFaceRecognitionModel


class BuffaloSModel(BaseFaceRecognitionModel):
    """Buffalo_S (MobileFaceNet) face recognition model using InsightFace."""
    
    def _initialize_model(self):
        """Initialize Buffalo_S model."""
        model_name = self.config.get('model_name', 'buffalo_s')
        
        try:
            self.app = FaceAnalysis(name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Buffalo_S model '{model_name}': {e}")
        
        ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
