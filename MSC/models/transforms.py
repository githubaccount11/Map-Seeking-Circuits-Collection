"""
Transformation Map Modules for Map Seeking Circuits.

This module implements various spatial transformations that are used
in the Map Seeking Circuits framework to find correspondences between
input images and stored templates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


class TransformationMapBase(nn.Module):
    """
    Base class for all transformation maps.
    
    Transformation maps apply spatial transformations to feature maps
    and compute similarity scores with templates.
    """
    
    def __init__(self, num_maps: int, feature_dim: int):
        super().__init__()
        self.num_maps = num_maps
        self.feature_dim = feature_dim
        
    def get_transformation_grid(self, batch_size: int, height: int, width: int, 
                                device: torch.device) -> torch.Tensor:
        """
        Generate the transformation grid for spatial transformer.
        
        Args:
            batch_size: Number of samples in batch
            height: Feature map height
            width: Feature map width
            device: Device to create tensors on
            
        Returns:
            Grid tensor of shape (batch_size * num_maps, height, width, 2)
        """
        raise NotImplementedError
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply transformation maps to input.
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Transformed tensor of shape (batch, num_maps, channels, height, width)
        """
        raise NotImplementedError


class TranslationMap(TransformationMapBase):
    """
    Translation transformation maps.
    
    Creates a grid of translation offsets to shift the input feature map
    in different directions.
    """
    
    def __init__(self, num_translations_per_axis: int = 3, 
                 translation_range: Tuple[float, float] = (-0.125, 0.125),
                 feature_dim: int = 512):
        """
        Args:
            num_translations_per_axis: Number of translations per axis (creates grid)
            translation_range: Range of translations as fraction of image size
            feature_dim: Feature dimension
        """
        num_maps = num_translations_per_axis ** 2
        super().__init__(num_maps, feature_dim)
        
        self.num_translations_per_axis = num_translations_per_axis
        self.translation_range = translation_range
        
        # Pre-compute translation offsets
        offsets = torch.linspace(translation_range[0], translation_range[1], 
                                 num_translations_per_axis)
        tx, ty = torch.meshgrid(offsets, offsets, indexing='ij')
        self.register_buffer('tx', tx.flatten())
        self.register_buffer('ty', ty.flatten())
        
        # Learnable importance weights for each translation
        self.importance = nn.Parameter(torch.ones(num_maps))
        
    def get_transformation_grid(self, batch_size: int, height: int, width: int,
                                device: torch.device) -> torch.Tensor:
        """Generate translation grids."""
        # Create base grid
        theta_base = torch.tensor([[[1, 0, 0], [0, 1, 0]]], 
                                  dtype=torch.float32, device=device)
        base_grid = F.affine_grid(theta_base.expand(batch_size, -1, -1),
                                  [batch_size, 1, height, width],
                                  align_corners=False)
        
        # Create grids for each translation
        grids = []
        for i in range(self.num_maps):
            grid = base_grid.clone()
            grid[..., 0] += self.tx[i]
            grid[..., 1] += self.ty[i]
            grids.append(grid)
            
        return torch.stack(grids, dim=1)  # (batch, num_maps, H, W, 2)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply translation maps.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Tuple of:
                - Transformed features (batch, num_maps, channels, height, width)
                - Importance weights (num_maps,)
        """
        batch_size, channels, height, width = x.shape
        device = x.device
        
        grids = self.get_transformation_grid(batch_size, height, width, device)
        
        # Apply each transformation
        outputs = []
        for i in range(self.num_maps):
            transformed = F.grid_sample(x, grids[:, i], mode='bilinear',
                                        padding_mode='zeros', align_corners=False)
            outputs.append(transformed)
            
        output = torch.stack(outputs, dim=1)  # (batch, num_maps, C, H, W)
        importance = F.softmax(self.importance, dim=0)
        
        return output, importance


class RotationMap(TransformationMapBase):
    """
    Rotation transformation maps.
    
    Creates rotation transformations at various angles.
    """
    
    def __init__(self, rotation_angles: List[float] = None, feature_dim: int = 512):
        """
        Args:
            rotation_angles: List of rotation angles in degrees
            feature_dim: Feature dimension
        """
        if rotation_angles is None:
            rotation_angles = [0, 45, 90, 135, 180, 225, 270, 315]
            
        super().__init__(len(rotation_angles), feature_dim)
        
        # Convert to radians and register as buffer
        angles_rad = torch.tensor([math.radians(a) for a in rotation_angles],
                                  dtype=torch.float32)
        self.register_buffer('angles', angles_rad)
        
        # Pre-compute rotation matrices
        cos_a = torch.cos(angles_rad)
        sin_a = torch.sin(angles_rad)
        self.register_buffer('cos_angles', cos_a)
        self.register_buffer('sin_angles', sin_a)
        
        # Learnable importance weights
        self.importance = nn.Parameter(torch.ones(len(rotation_angles)))
        
    def get_transformation_grid(self, batch_size: int, height: int, width: int,
                                device: torch.device) -> torch.Tensor:
        """Generate rotation grids."""
        grids = []
        
        for i in range(self.num_maps):
            # Create rotation matrix
            cos_a = self.cos_angles[i]
            sin_a = self.sin_angles[i]
            
            theta = torch.tensor([[[cos_a, -sin_a, 0],
                                   [sin_a, cos_a, 0]]],
                                 dtype=torch.float32, device=device)
            theta = theta.expand(batch_size, -1, -1)
            
            grid = F.affine_grid(theta, [batch_size, 1, height, width],
                                 align_corners=False)
            grids.append(grid)
            
        return torch.stack(grids, dim=1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply rotation maps."""
        batch_size, channels, height, width = x.shape
        device = x.device
        
        grids = self.get_transformation_grid(batch_size, height, width, device)
        
        outputs = []
        for i in range(self.num_maps):
            transformed = F.grid_sample(x, grids[:, i], mode='bilinear',
                                        padding_mode='zeros', align_corners=False)
            outputs.append(transformed)
            
        output = torch.stack(outputs, dim=1)
        importance = F.softmax(self.importance, dim=0)
        
        return output, importance


class ScaleMap(TransformationMapBase):
    """
    Scale transformation maps.
    
    Creates scaling transformations at various factors.
    """
    
    def __init__(self, scale_factors: List[float] = None, feature_dim: int = 512):
        """
        Args:
            scale_factors: List of scale factors
            feature_dim: Feature dimension
        """
        if scale_factors is None:
            scale_factors = [0.8, 0.9, 1.0, 1.1, 1.2]
            
        super().__init__(len(scale_factors), feature_dim)
        
        scales = torch.tensor(scale_factors, dtype=torch.float32)
        self.register_buffer('scales', scales)
        
        # Learnable importance weights
        self.importance = nn.Parameter(torch.ones(len(scale_factors)))
        
    def get_transformation_grid(self, batch_size: int, height: int, width: int,
                                device: torch.device) -> torch.Tensor:
        """Generate scale grids."""
        grids = []
        
        for i in range(self.num_maps):
            scale = self.scales[i]
            
            # Scale matrix (inverse scale for grid_sample)
            theta = torch.tensor([[[1/scale, 0, 0],
                                   [0, 1/scale, 0]]],
                                 dtype=torch.float32, device=device)
            theta = theta.expand(batch_size, -1, -1)
            
            grid = F.affine_grid(theta, [batch_size, 1, height, width],
                                 align_corners=False)
            grids.append(grid)
            
        return torch.stack(grids, dim=1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply scale maps."""
        batch_size, channels, height, width = x.shape
        device = x.device
        
        grids = self.get_transformation_grid(batch_size, height, width, device)
        
        outputs = []
        for i in range(self.num_maps):
            transformed = F.grid_sample(x, grids[:, i], mode='bilinear',
                                        padding_mode='zeros', align_corners=False)
            outputs.append(transformed)
            
        output = torch.stack(outputs, dim=1)
        importance = F.softmax(self.importance, dim=0)
        
        return output, importance


class AffineTransformMap(TransformationMapBase):
    """
    Learnable affine transformation maps.
    
    This map learns a set of affine transformations that are optimal
    for the classification task.
    """
    
    def __init__(self, num_maps: int = 6, feature_dim: int = 512):
        """
        Args:
            num_maps: Number of learnable affine maps
            feature_dim: Feature dimension
        """
        super().__init__(num_maps, feature_dim)
        
        # Initialize affine parameters (6 parameters per transformation)
        # Start with identity transformations
        theta_init = torch.zeros(num_maps, 2, 3)
        theta_init[:, 0, 0] = 1.0
        theta_init[:, 1, 1] = 1.0
        
        self.theta = nn.Parameter(theta_init)
        
        # Learnable importance weights
        self.importance = nn.Parameter(torch.ones(num_maps))
        
    def get_transformation_grid(self, batch_size: int, height: int, width: int,
                                device: torch.device) -> torch.Tensor:
        """Generate learnable affine grids."""
        grids = []
        
        for i in range(self.num_maps):
            theta = self.theta[i:i+1].expand(batch_size, -1, -1)
            grid = F.affine_grid(theta, [batch_size, 1, height, width],
                                 align_corners=False)
            grids.append(grid)
            
        return torch.stack(grids, dim=1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply learnable affine maps."""
        batch_size, channels, height, width = x.shape
        device = x.device
        
        grids = self.get_transformation_grid(batch_size, height, width, device)
        
        outputs = []
        for i in range(self.num_maps):
            transformed = F.grid_sample(x, grids[:, i], mode='bilinear',
                                        padding_mode='zeros', align_corners=False)
            outputs.append(transformed)
            
        output = torch.stack(outputs, dim=1)
        importance = F.softmax(self.importance, dim=0)
        
        return output, importance


class CompositeTransformMap(nn.Module):
    """
    Composite transformation module that combines multiple transformation types.
    
    This module aggregates outputs from translation, rotation, scale, and
    affine transformation maps.
    """
    
    def __init__(self, config):
        """
        Args:
            config: MSCConfig object containing transformation settings
        """
        super().__init__()
        
        self.translation_map = TranslationMap(
            num_translations_per_axis=int(math.sqrt(config.num_translation_maps)),
            translation_range=(config.translation_range[0] / config.image_size[0],
                              config.translation_range[1] / config.image_size[0]),
            feature_dim=config.feature_dim
        )
        
        self.rotation_map = RotationMap(
            rotation_angles=config.rotation_angles,
            feature_dim=config.feature_dim
        )
        
        self.scale_map = ScaleMap(
            scale_factors=config.scale_factors,
            feature_dim=config.feature_dim
        )
        
        self.affine_map = AffineTransformMap(
            num_maps=config.num_affine_maps,
            feature_dim=config.feature_dim
        )
        
        # Compute total number of maps
        self.total_maps = (self.translation_map.num_maps + 
                          self.rotation_map.num_maps +
                          self.scale_map.num_maps +
                          self.affine_map.num_maps)
        
        # Learnable weights for combining different transformation types
        self.transform_type_weights = nn.Parameter(torch.ones(4))
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply all transformation maps.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Tuple of:
                - All transformed features (batch, total_maps, channels, height, width)
                - Combined importance weights (total_maps,)
        """
        # Apply each transformation type
        trans_out, trans_imp = self.translation_map(x)
        rot_out, rot_imp = self.rotation_map(x)
        scale_out, scale_imp = self.scale_map(x)
        affine_out, affine_imp = self.affine_map(x)
        
        # Concatenate outputs
        all_outputs = torch.cat([trans_out, rot_out, scale_out, affine_out], dim=1)
        
        # Weight importances by transformation type
        type_weights = F.softmax(self.transform_type_weights, dim=0)
        
        all_importance = torch.cat([
            trans_imp * type_weights[0],
            rot_imp * type_weights[1],
            scale_imp * type_weights[2],
            affine_imp * type_weights[3]
        ])
        
        return all_outputs, all_importance


class SpatialTransformerNetwork(nn.Module):
    """
    Spatial Transformer Network for learning input-dependent transformations.
    
    This module predicts transformation parameters from the input image
    and applies them.
    """
    
    def __init__(self, in_channels: int, feature_dim: int = 512):
        super().__init__()
        
        # Localization network
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4)
        )
        
        # Regressor for transformation parameters
        self.fc_loc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 6)
        )
        
        # Initialize to identity transformation
        self.fc_loc[-1].weight.data.zero_()
        self.fc_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply input-dependent spatial transformation.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Transformed tensor (batch, channels, height, width)
        """
        batch_size = x.size(0)
        
        # Predict transformation parameters
        xs = self.localization(x)
        xs = xs.view(batch_size, -1)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        # Apply transformation
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        
        return x
