"""
Base Face Recognition Model

This module provides a base class for all face recognition models to ensure
consistent interface and reduce code duplication across different model implementations.
"""

import numpy as np
import cv2
import time
import psutil
import os
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
from insightface.app import FaceAnalysis

try:
    from memory_profiler import profile as _mem_profile
except Exception:  # memory_profiler not installed or unavailable
    def _mem_profile(func):
        return func

import os as _os
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except Exception:
    pass
_ENABLE_MEMPROF = _os.getenv("ENABLE_MEMPROF", "0") == "1"

def _maybe_profile(func):
    return _mem_profile(func) if _ENABLE_MEMPROF else func


class BaseFaceRecognitionModel(ABC):
    """Base class for face recognition models using InsightFace."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize base face recognition model.
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.name = config['name']
        self.embedding_dim = config['embedding_dim']
        self.input_size = tuple(config['input_size'])
        self.preprocessing = config['preprocessing']
        
        # Performance tracking
        self.inference_times = []
        self.memory_usage = []  # Memory increase during each inference

        # Initialize the model
        self._initialize_model()
        
    @abstractmethod
    def _initialize_model(self):
        """Initialize the specific model. Must be implemented by subclasses."""
        pass
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for face recognition model.
        
        Args:
            image: Input image (H, W, 3) in RGB format
            
        Returns:
            Preprocessed image tensor
        """
        # Ensure RGB format
        if len(image.shape) == 3 and image.shape[2] == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
        else:
            raise ValueError(f"Expected RGB image, got shape {image.shape}")
        
        # Resize to model input size
        if image.shape[:2] != self.input_size:
            image = cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [-1, 1] range
        image = image.astype(np.float32)
        image = (image - 127.5) / 128.0
        
        # Convert to NCHW format
        image = np.transpose(image, (2, 0, 1))
        
        return image
    
    @_maybe_profile
    def extract_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract face embedding from preprocessed image.

        Args:
            image: Preprocessed image tensor (3, H, W)

        Returns:
            Face embedding vector or None if extraction fails
        """
        start_time = time.time()
        process = psutil.Process()

        # Capture baseline memory right before inference
        baseline_memory = process.memory_info().rss / 1024 / 1024
        memory_samples = [baseline_memory]

        try:

            # Ensure HWC RGB uint8 image for InsightFace
            if image.ndim == 3 and image.shape[0] == 3 and image.shape[2] != 3:
                # CHW -> HWC
                image_hwc = np.transpose(image, (1, 2, 0))
            else:
                image_hwc = image

            # Convert dtype/range to uint8 [0,255]
            if image_hwc.dtype != np.uint8:
                imgf = image_hwc.astype(np.float32)
                vmin, vmax = float(np.min(imgf)), float(np.max(imgf))
                if vmax <= 1.5 and vmin >= 0.0:
                    imgf = imgf * 255.0
                elif vmin < 0.0 and vmax <= 1.5:
                    # Assume [-1,1]
                    imgf = imgf * 128.0 + 127.5
                image_hwc = np.clip(imgf, 0, 255).astype(np.uint8)

            # Sample memory after preprocessing
            memory_samples.append(process.memory_info().rss / 1024 / 1024)

            # Extract embedding using InsightFace
            faces = self.app.get(image_hwc)

            # Sample memory after inference
            memory_samples.append(process.memory_info().rss / 1024 / 1024)
            
            if not faces:
                return None
            
            # Get the largest face
            faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            embedding = getattr(faces[0], 'embedding', None)
            if embedding is None and hasattr(faces[0], 'normed_embedding'):
                embedding = faces[0].normed_embedding
            if embedding is None:
                return None
            
            # Record performance metrics
            end_time = time.time()
            peak_memory = max(memory_samples)
            inference_memory_delta = peak_memory - baseline_memory  # Memory increase during inference

            self.inference_times.append(end_time - start_time)
            self.memory_usage.append(inference_memory_delta)  # Store inference-only memory increase
            
            return embedding.astype(np.float32)
            
        except Exception as e:
            print(f"{self.name} embedding extraction failed: {e}")
            return None
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        if not self.inference_times:
            return {
                'avg_latency_ms': 0.0,
                'max_latency_ms': 0.0,
                'min_latency_ms': 0.0,
                'avg_memory_mb': 0.0,
                'max_memory_mb': 0.0
            }
        
        stats = {
            'avg_latency_ms': np.mean(self.inference_times) * 1000,
            'max_latency_ms': np.max(self.inference_times) * 1000,
            'min_latency_ms': np.min(self.inference_times) * 1000,
            'total_inferences': len(self.inference_times)
        }

        if self.memory_usage:
            # Memory usage now contains inference-only memory deltas
            stats.update({
                'avg_inference_memory_mb': np.mean(self.memory_usage),  # Average memory increase during inference
                'peak_inference_memory_mb': np.max(self.memory_usage),  # Maximum memory increase during inference
                'min_inference_memory_mb': np.min(self.memory_usage),   # Minimum memory increase during inference
                'total_inferences_measured': len(self.memory_usage)
            })
        else:
            stats.update({
                'avg_inference_memory_mb': 0.0,
                'peak_inference_memory_mb': 0.0,
                'min_inference_memory_mb': 0.0,
                'total_inferences_measured': 0
            })

        return stats
    
    def reset_stats(self):
        """Reset performance statistics."""
        self.inference_times = []
        self.memory_usage = []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'name': self.name,
            'embedding_dim': self.embedding_dim,
            'input_size': self.input_size,
            'preprocessing': self.preprocessing,
            'framework': 'insightface',
            'model_name': self.config.get('model_name'),
            'type': self.config.get('type', 'insightface'),
            'ios_deployment': self.config.get('ios_deployment', {})
        }
    
    def estimate_iphone_performance(self, cpu_multiplier: float = 2.5, memory_overhead: float = 1.2) -> Dict[str, float]:
        """
        Estimate iPhone 14 performance based on current measurements.

        Args:
            cpu_multiplier: CPU performance multiplier (default: 2.5 for iPhone 14)
            memory_overhead: Memory overhead multiplier (default: 1.2 for iOS)

        Returns:
            Dictionary with estimated iPhone performance metrics
        """
        if not self.inference_times:
            return {'estimated_iphone14_ms': 0.0, 'estimated_memory_mb': 0.0}

        # Use configurable multipliers instead of hardcoded values
        desktop_avg_ms = np.mean(self.inference_times) * 1000

        return {
            'estimated_iphone14_ms': desktop_avg_ms * cpu_multiplier,
            'estimated_inference_memory_mb': np.mean(self.memory_usage) * memory_overhead,
            'note': f'Estimated using {cpu_multiplier}x CPU and {memory_overhead}x memory multipliers'
        }
