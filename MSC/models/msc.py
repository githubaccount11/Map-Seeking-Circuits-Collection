"""
Map Seeking Circuits (MSC) Model for Image Classification.

This module implements the main MSC architecture that combines:
1. Feature extraction backbone
2. Transformation maps (translation, rotation, scale, affine)
3. Map voting mechanism for classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List

from .transforms import (
    CompositeTransformMap,
    TranslationMap,
    RotationMap,
    ScaleMap,
    AffineTransformMap,
    SpatialTransformerNetwork
)
from .voting import (
    MapVoting,
    MultiHeadMapVoting,
    SoftMapVoting,
    HierarchicalVoting
)


class ConvBlock(nn.Module):
    """Basic convolutional block with batch normalization and activation."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, use_bn: bool = True):
        super().__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                             stride=stride, padding=padding, bias=not use_bn)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(self, channels: int, use_bn: bool = True):
        super().__init__()
        
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return self.relu(out)


class FeatureExtractor(nn.Module):
    """
    Feature extraction backbone for MSC.
    
    Uses a series of convolutional blocks to extract multi-scale features.
    """
    
    def __init__(self, in_channels: int = 3, feature_channels: List[int] = None,
                 use_bn: bool = True, dropout_rate: float = 0.3):
        """
        Args:
            in_channels: Number of input channels
            feature_channels: List of channel dimensions for each stage
            use_bn: Whether to use batch normalization
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        if feature_channels is None:
            feature_channels = [64, 128, 256, 512]
            
        self.feature_channels = feature_channels
        
        # Initial convolution
        self.stem = nn.Sequential(
            ConvBlock(in_channels, feature_channels[0], use_bn=use_bn),
            ResidualBlock(feature_channels[0], use_bn=use_bn)
        )
        
        # Feature extraction stages
        self.stages = nn.ModuleList()
        for i in range(len(feature_channels) - 1):
            stage = nn.Sequential(
                ConvBlock(feature_channels[i], feature_channels[i+1], 
                         stride=2, use_bn=use_bn),
                ResidualBlock(feature_channels[i+1], use_bn=use_bn),
                ResidualBlock(feature_channels[i+1], use_bn=use_bn)
            )
            self.stages.append(stage)
            
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # Output dimension
        self.out_channels = feature_channels[-1]
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Extract features from input.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Tuple of:
                - Final feature map
                - List of intermediate feature maps (for multi-scale processing)
        """
        features = []
        
        x = self.stem(x)
        features.append(x)
        
        for stage in self.stages:
            x = stage(x)
            x = self.dropout(x)
            features.append(x)
            
        return x, features


class MapSeekingCircuit(nn.Module):
    """
    Map Seeking Circuit module.
    
    This module applies transformation maps to feature maps and aggregates
    the results using a voting mechanism.
    """
    
    def __init__(self, config):
        """
        Args:
            config: MSCConfig object
        """
        super().__init__()
        
        self.config = config
        
        # Transformation maps
        self.transform_maps = CompositeTransformMap(config)
        
        # Number of total maps
        self.num_maps = self.transform_maps.total_maps
        
        # Map voting mechanism
        self.voting = SoftMapVoting(
            num_maps=self.num_maps,
            feature_dim=config.feature_dim,
            num_classes=config.num_classes,
            temperature=config.voting_temperature
        )
        
        # Optional: Learnable template matching
        self.use_templates = True
        if self.use_templates:
            self.templates = nn.Parameter(
                torch.randn(config.num_classes, config.feature_dim) * 0.01
            )
            
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Apply map seeking process.
        
        Args:
            features: Feature map (batch, channels, height, width)
            
        Returns:
            Tuple of:
                - Classification logits
                - Dictionary with intermediate outputs
        """
        # Apply transformation maps
        transformed, importance = self.transform_maps(features)
        
        # Voting
        logits, voting_weights = self.voting(transformed, importance)
        
        # Template matching (optional additional pathway)
        if self.use_templates:
            # Global pool and compute similarity with templates
            pooled = F.adaptive_avg_pool2d(features, 1).squeeze(-1).squeeze(-1)
            template_sim = F.cosine_similarity(
                pooled.unsqueeze(1),
                self.templates.unsqueeze(0),
                dim=-1
            )
            logits = logits + template_sim * 0.5
        
        outputs = {
            'transformed_features': transformed,
            'importance_weights': importance,
            'voting_weights': voting_weights
        }
        
        return logits, outputs


class MSCClassifier(nn.Module):
    """
    Complete MSC Classifier for image classification.
    
    Combines feature extraction, map seeking, and classification.
    """
    
    def __init__(self, config):
        """
        Args:
            config: MSCConfig object with all configuration parameters
        """
        super().__init__()
        
        self.config = config
        
        # Feature extractor
        self.feature_extractor = FeatureExtractor(
            in_channels=config.num_channels,
            feature_channels=config.feature_channels,
            use_bn=config.use_batch_norm,
            dropout_rate=config.dropout_rate
        )
        
        # Optional spatial transformer for input normalization
        self.use_stn = True
        if self.use_stn:
            self.stn = SpatialTransformerNetwork(
                in_channels=config.num_channels,
                feature_dim=config.feature_dim
            )
        
        # Map seeking circuit
        self.msc = MapSeekingCircuit(config)
        
        # Multi-scale feature fusion
        self.feature_fusion = nn.ModuleList([
            nn.Conv2d(ch, config.feature_dim, 1) 
            for ch in config.feature_channels
        ])
        
        # Auxiliary classifier (for multi-scale predictions)
        self.aux_classifier = nn.Linear(config.feature_dim, config.num_classes)
        
        # Final classifier
        self.final_classifier = nn.Sequential(
            nn.Linear(config.feature_dim + config.num_classes, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(256, config.num_classes)
        )
        
    def forward(self, x: torch.Tensor, return_features: bool = False) -> Dict:
        """
        Forward pass.
        
        Args:
            x: Input images (batch, channels, height, width)
            return_features: Whether to return intermediate features
            
        Returns:
            Dictionary containing:
                - 'logits': Classification logits
                - 'aux_logits': Auxiliary logits (for training)
                - 'features': Intermediate features (if return_features=True)
                - 'msc_outputs': MSC intermediate outputs
        """
        batch_size = x.size(0)
        
        # Optional spatial transformation
        if self.use_stn:
            x = self.stn(x)
        
        # Extract features
        features, multi_scale_features = self.feature_extractor(x)
        
        # Multi-scale feature fusion
        fused_features = []
        target_size = features.shape[2:]
        
        for i, (feat, fusion) in enumerate(zip(multi_scale_features, self.feature_fusion)):
            projected = fusion(feat)
            if projected.shape[2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode='bilinear',
                                         align_corners=False)
            fused_features.append(projected)
            
        # Combine multi-scale features
        combined_features = sum(fused_features) / len(fused_features)
        
        # Apply map seeking circuit
        msc_logits, msc_outputs = self.msc(combined_features)
        
        # Auxiliary prediction from pooled features
        pooled = F.adaptive_avg_pool2d(features, 1).view(batch_size, -1)
        aux_logits = self.aux_classifier(pooled)
        
        # Final prediction combining MSC and auxiliary
        combined = torch.cat([pooled, msc_logits], dim=1)
        final_logits = self.final_classifier(combined)
        
        # Combine predictions
        logits = final_logits + msc_logits * 0.5 + aux_logits * 0.3
        
        output = {
            'logits': logits,
            'msc_logits': msc_logits,
            'aux_logits': aux_logits,
            'msc_outputs': msc_outputs
        }
        
        if return_features:
            output['features'] = features
            output['multi_scale_features'] = multi_scale_features
            
        return output
    
    def get_attention_maps(self, x: torch.Tensor) -> Dict:
        """
        Get attention/voting maps for visualization.
        
        Args:
            x: Input images
            
        Returns:
            Dictionary with attention maps
        """
        with torch.no_grad():
            output = self.forward(x, return_features=True)
            
        return {
            'voting_weights': output['msc_outputs']['voting_weights'],
            'importance_weights': output['msc_outputs']['importance_weights'],
            'transformed_features': output['msc_outputs']['transformed_features']
        }


class MSCWithHierarchicalVoting(nn.Module):
    """
    MSC with hierarchical voting mechanism.
    
    Groups transformation maps by type and uses two-level voting.
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # Feature extractor
        self.feature_extractor = FeatureExtractor(
            in_channels=config.num_channels,
            feature_channels=config.feature_channels,
            use_bn=config.use_batch_norm,
            dropout_rate=config.dropout_rate
        )
        
        # Individual transformation maps
        self.translation_map = TranslationMap(
            num_translations_per_axis=int(config.num_translation_maps ** 0.5),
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
        
        # Map groups: [translation, rotation, scale, affine]
        map_groups = [
            self.translation_map.num_maps,
            self.rotation_map.num_maps,
            self.scale_map.num_maps,
            self.affine_map.num_maps
        ]
        
        # Hierarchical voting
        self.hierarchical_voting = HierarchicalVoting(
            map_groups=map_groups,
            feature_dim=config.feature_dim,
            num_classes=config.num_classes,
            temperature=config.voting_temperature
        )
        
        # Feature projection
        self.feature_proj = nn.Conv2d(
            config.feature_channels[-1], config.feature_dim, 1
        )
        
    def forward(self, x: torch.Tensor) -> Dict:
        """Forward pass with hierarchical voting."""
        # Extract features
        features, _ = self.feature_extractor(x)
        features = self.feature_proj(features)
        
        # Apply transformation maps
        trans_out, trans_imp = self.translation_map(features)
        rot_out, rot_imp = self.rotation_map(features)
        scale_out, scale_imp = self.scale_map(features)
        affine_out, affine_imp = self.affine_map(features)
        
        # Concatenate all transformed features
        all_transformed = torch.cat([trans_out, rot_out, scale_out, affine_out], dim=1)
        all_importance = torch.cat([trans_imp, rot_imp, scale_imp, affine_imp])
        
        # Hierarchical voting
        logits, voting_info = self.hierarchical_voting(all_transformed, all_importance)
        
        return {
            'logits': logits,
            'voting_info': voting_info,
            'transformed_features': all_transformed,
            'importance_weights': all_importance
        }


class LightweightMSC(nn.Module):
    """
    Lightweight version of MSC for faster training/inference.
    
    Uses fewer transformation maps and simpler voting.
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # Simplified feature extractor
        self.features = nn.Sequential(
            ConvBlock(config.num_channels, 64),
            nn.MaxPool2d(2),
            ConvBlock(64, 128),
            nn.MaxPool2d(2),
            ConvBlock(128, 256),
            nn.MaxPool2d(2),
            ConvBlock(256, config.feature_dim),
            nn.AdaptiveAvgPool2d(4)
        )
        
        # Reduced transformation maps
        self.translation_map = TranslationMap(
            num_translations_per_axis=3,
            feature_dim=config.feature_dim
        )
        self.rotation_map = RotationMap(
            rotation_angles=[0, 90, 180, 270],
            feature_dim=config.feature_dim
        )
        
        num_maps = 9 + 4  # 3x3 translations + 4 rotations
        
        # Simple voting
        self.voting = MapVoting(
            num_maps=num_maps,
            feature_dim=config.feature_dim,
            num_classes=config.num_classes,
            temperature=config.voting_temperature
        )
        
    def forward(self, x: torch.Tensor) -> Dict:
        """Forward pass."""
        features = self.features(x)
        
        # Apply transformations
        trans_out, trans_imp = self.translation_map(features)
        rot_out, rot_imp = self.rotation_map(features)
        
        # Combine
        all_transformed = torch.cat([trans_out, rot_out], dim=1)
        all_importance = torch.cat([trans_imp, rot_imp])
        
        # Vote
        logits, voting_weights = self.voting(all_transformed, all_importance)
        
        return {
            'logits': logits,
            'voting_weights': voting_weights
        }


def create_msc_model(config, model_type: str = 'standard') -> nn.Module:
    """
    Factory function to create MSC models.
    
    Args:
        config: MSCConfig object
        model_type: Type of model ('standard', 'hierarchical', 'lightweight')
        
    Returns:
        MSC model
    """
    if model_type == 'standard':
        return MSCClassifier(config)
    elif model_type == 'hierarchical':
        return MSCWithHierarchicalVoting(config)
    elif model_type == 'lightweight':
        return LightweightMSC(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
