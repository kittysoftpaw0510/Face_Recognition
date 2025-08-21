"""
Configuration Management

Centralized configuration handling for the face recognition evaluation framework.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str
    type: str
    model_name: str
    embedding_dim: int
    input_size: List[int]
    preprocessing: Dict[str, Any]
    performance_targets: Dict[str, float]
    ios_deployment: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionConfig:
    """Configuration for face detection."""
    name: str
    type: str
    model_name: Optional[str] = None
    confidence_threshold: float = 0.5
    max_faces: int = 10
    input_size: Optional[List[int]] = None
    ios_deployment: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation settings."""
    similarity_metric: str = "cosine"
    top_k_values: List[int] = field(default_factory=lambda: [10, 25, 50, 100])
    fpr_targets: List[float] = field(default_factory=lambda: [1e-3, 1e-4])
    child_adult_evaluation: bool = True
    memory_profiling: bool = True
    deterministic: bool = True
    seed: int = 42

    metrics: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class CoreMLConfig:
    """Configuration for Core ML conversion."""
    target_models: List[str] = field(default_factory=list)
    quantization: Dict[str, Any] = field(default_factory=dict)
    optimization: Dict[str, Any] = field(default_factory=dict)


class Config:
    """Main configuration class."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize configuration from dictionary."""
        self._config = config_dict
        self._parse_config()
    
    def _parse_config(self):
        """Parse configuration dictionary into structured objects."""
        # Parse all models (unified from tier1 and tier2)
        self.models = {}

        # Support both old tier-based and new unified structure
        if 'models' in self._config:
            # New unified structure
            for name, config in self._config.get('models', {}).items():
                self.models[name] = ModelConfig(**config)
        else:
            # Legacy tier-based structure (backward compatibility)
            for name, config in self._config.get('tier1_models', {}).items():
                self.models[name] = ModelConfig(**config)
            for name, config in self._config.get('tier2_models', {}).items():
                self.models[name] = ModelConfig(**config)

        # Parse detection configs
        self.detection = {}
        for name, config in self._config.get('detection', {}).items():
            self.detection[name] = DetectionConfig(**config)
        
        # Parse evaluation config
        eval_config = self._config.get('evaluation', {})
        self.evaluation = EvaluationConfig(**eval_config)
        
        # Parse Core ML config
        coreml_config = self._config.get('core_ml', {})
        self.core_ml = CoreMLConfig(**coreml_config)
        
        # Parse dashboard config
        self.dashboard = self._config.get('dashboard', {})
    
    @classmethod
    def from_file(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(config_dict)
    
    @classmethod
    def default(cls) -> 'Config':
        """Create default configuration."""
        default_config = {
            'models': {
                'buffalo_l': {
                    'name': 'Buffalo_L',
                    'type': 'insightface',
                    'model_name': 'buffalo_l',
                    'embedding_dim': 512,
                    'input_size': [112, 112],
                    'preprocessing': {
                        'mean': [127.5, 127.5, 127.5],
                        'std': [128.0, 128.0, 128.0],
                        'input_format': 'RGB',
                        'normalization': 'minmax'
                    },
                }
            },
            'detection': {
                'retinaface_mnet025': {
                    'name': 'RetinaFace MobileNet 0.25',
                    'type': 'retinaface',
                    'model_name': 'retinaface_mnet025',
                    'confidence_threshold': 0.5,
                    'max_faces': 10,
                    'input_size': [640, 640]
                }
            },
            'evaluation': {
                'similarity_metric': 'cosine',
                'top_k_values': [10, 25, 50, 100],
                'fpr_targets': [1e-3, 1e-4],
                'deterministic': True,
                'seed': 42
            }
        }
        
        return cls(default_config)
    
    def get_model_config(self, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for a specific model."""
        return self.models.get(model_name)
    
    def get_detection_config(self, detector_name: str) -> Optional[DetectionConfig]:
        """Get configuration for a specific detector."""
        return self.detection.get(detector_name)
    
    def list_models(self) -> List[str]:
        """List available models."""
        return list(self.models.keys())
    
    def list_detectors(self) -> List[str]:
        """List available detectors."""
        return list(self.detection.keys())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration back to dictionary."""
        return self._config
    
    def save(self, config_path: str):
        """Save configuration to YAML file."""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, default_flow_style=False, indent=2)
