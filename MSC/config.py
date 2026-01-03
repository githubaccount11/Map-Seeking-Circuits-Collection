"""
Configuration file for Map Seeking Circuits (MSC) on CIFAR-10
"""

import torch
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class MSCConfig:
    """Configuration for MSC model and training."""
    
    # Dataset settings
    dataset_name: str = "cifar10"
    num_classes: int = 10
    image_size: Tuple[int, int] = (32, 32)
    num_channels: int = 3
    
    # Transformation map settings
    num_translation_maps: int = 9  # 3x3 grid of translations
    num_rotation_maps: int = 8     # 8 rotation angles (0, 45, 90, ..., 315)
    num_scale_maps: int = 5        # 5 scale factors
    num_affine_maps: int = 6       # 6 affine transformation parameters
    
    # Translation range (in pixels)
    translation_range: Tuple[int, int] = (-4, 4)
    
    # Rotation angles (in degrees)
    rotation_angles: List[float] = field(default_factory=lambda: [0, 45, 90, 135, 180, 225, 270, 315])
    
    # Scale factors
    scale_factors: List[float] = field(default_factory=lambda: [0.8, 0.9, 1.0, 1.1, 1.2])
    
    # Feature extraction settings
    feature_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    feature_dim: int = 512
    
    # Map voting settings
    voting_temperature: float = 1.0
    voting_heads: int = 8
    
    # Model architecture
    use_batch_norm: bool = True
    dropout_rate: float = 0.3
    
    # Training settings
    batch_size: int = 128
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    lr_scheduler: str = "cosine"  # "cosine", "step", "plateau"
    lr_step_size: int = 30
    lr_gamma: float = 0.1
    
    # Data augmentation
    use_augmentation: bool = True
    random_crop_padding: int = 4
    horizontal_flip_prob: float = 0.5
    
    # Device settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    
    # Checkpoint settings
    checkpoint_dir: str = "checkpoints"
    save_frequency: int = 10
    
    # Logging settings
    log_dir: str = "logs"
    log_interval: int = 100
    
    # Random seed
    seed: int = 42


@dataclass
class CIFAR10Classes:
    """CIFAR-10 class names and indices."""
    
    names: List[str] = field(default_factory=lambda: [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ])
    
    def get_name(self, idx: int) -> str:
        """Get class name from index."""
        return self.names[idx]
    
    def get_index(self, name: str) -> int:
        """Get index from class name."""
        return self.names.index(name)


# Default configuration
default_config = MSCConfig()
cifar10_classes = CIFAR10Classes()
