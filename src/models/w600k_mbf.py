"""
W600K MobileFaceNet Model Implementation

W600K MobileFaceNet is a pure MobileFaceNet architecture trained on the W600K dataset.
It provides excellent accuracy with minimal computational requirements, specifically 
optimized for mobile deployment scenarios.
"""

import cv2
from typing import Dict, Any
from insightface.app import FaceAnalysis
from .base_model import BaseFaceRecognitionModel


class W600KMobileFaceNetModel(BaseFaceRecognitionModel):
    """W600K MobileFaceNet (pure MobileFaceNet) face recognition model using InsightFace."""
    
    def _initialize_model(self):
        """Initialize W600K MobileFaceNet model."""
        model_name = self.config.get('model_name', 'w600k_mbf')
        
        try:
            self.app = FaceAnalysis(name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize W600K MobileFaceNet model '{model_name}': {e}")
        
        ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
