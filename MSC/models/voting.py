"""
Map Voting Mechanisms for Map Seeking Circuits.

This module implements voting mechanisms that aggregate evidence from
multiple transformation maps to make classification decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class MapVoting(nn.Module):
    """
    Basic map voting mechanism.
    
    Aggregates features from multiple transformation maps using
    weighted voting based on similarity scores.
    """
    
    def __init__(self, num_maps: int, feature_dim: int, num_classes: int,
                 temperature: float = 1.0):
        """
        Args:
            num_maps: Number of transformation maps
            feature_dim: Dimension of feature vectors
            num_classes: Number of output classes
            temperature: Temperature for softmax voting
        """
        super().__init__()
        
        self.num_maps = num_maps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.temperature = temperature
        
        # Template features for each class (prototypes)
        self.templates = nn.Parameter(torch.randn(num_classes, feature_dim) * 0.01)
        
        # Map-specific bias (some maps may be more important for certain patterns)
        self.map_bias = nn.Parameter(torch.zeros(num_maps, num_classes))
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
    def compute_similarity(self, features: torch.Tensor, 
                          templates: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between features and templates.
        
        Args:
            features: Feature vectors (batch, num_maps, feature_dim)
            templates: Template vectors (num_classes, feature_dim)
            
        Returns:
            Similarity scores (batch, num_maps, num_classes)
        """
        # Normalize features and templates
        features_norm = F.normalize(features, p=2, dim=-1)
        templates_norm = F.normalize(templates, p=2, dim=-1)
        
        # Compute cosine similarity
        # (batch, num_maps, feature_dim) @ (feature_dim, num_classes)
        similarity = torch.matmul(features_norm, templates_norm.T)
        
        return similarity
    
    def forward(self, transformed_features: torch.Tensor, 
                importance_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform map voting.
        
        Args:
            transformed_features: Features from transformation maps
                                  (batch, num_maps, channels, height, width)
            importance_weights: Importance weights for each map (num_maps,)
            
        Returns:
            Tuple of:
                - Class logits (batch, num_classes)
                - Voting weights (batch, num_maps, num_classes)
        """
        batch_size = transformed_features.size(0)
        
        # Global average pooling to get feature vectors
        # (batch, num_maps, channels, H, W) -> (batch, num_maps, channels)
        features = transformed_features.view(-1, *transformed_features.shape[2:])
        features = self.global_pool(features).squeeze(-1).squeeze(-1)
        features = features.view(batch_size, self.num_maps, -1)
        
        # Compute similarity with templates
        similarity = self.compute_similarity(features, self.templates)
        
        # Add map-specific bias
        similarity = similarity + self.map_bias.unsqueeze(0)
        
        # Apply temperature scaling
        similarity = similarity / self.temperature
        
        # Weight by importance
        weighted_similarity = similarity * importance_weights.unsqueeze(0).unsqueeze(-1)
        
        # Aggregate votes across maps
        # Use soft voting (sum of weighted similarities)
        logits = weighted_similarity.sum(dim=1)
        
        # Compute voting weights for interpretability
        voting_weights = F.softmax(similarity, dim=-1)
        
        return logits, voting_weights


class MultiHeadMapVoting(nn.Module):
    """
    Multi-head map voting mechanism.
    
    Uses multiple attention heads to learn different voting patterns
    for different aspects of the input.
    """
    
    def __init__(self, num_maps: int, feature_dim: int, num_classes: int,
                 num_heads: int = 8, temperature: float = 1.0):
        """
        Args:
            num_maps: Number of transformation maps
            feature_dim: Dimension of feature vectors
            num_classes: Number of output classes
            num_heads: Number of attention heads
            temperature: Temperature for softmax
        """
        super().__init__()
        
        self.num_maps = num_maps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.temperature = temperature
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Multi-head projections
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        
        # Templates for each head
        self.templates = nn.Parameter(torch.randn(num_heads, num_classes, self.head_dim) * 0.01)
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, num_classes)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, transformed_features: torch.Tensor,
                importance_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform multi-head map voting.
        
        Args:
            transformed_features: Features from transformation maps
                                  (batch, num_maps, channels, height, width)
            importance_weights: Importance weights for each map (num_maps,)
            
        Returns:
            Tuple of:
                - Class logits (batch, num_classes)
                - Attention weights (batch, num_heads, num_maps, num_classes)
        """
        batch_size = transformed_features.size(0)
        
        # Global average pooling
        features = transformed_features.view(-1, *transformed_features.shape[2:])
        features = self.global_pool(features).squeeze(-1).squeeze(-1)
        features = features.view(batch_size, self.num_maps, -1)
        features = self.layer_norm(features)
        
        # Project to query, key, value
        Q = self.query_proj(features)  # (batch, num_maps, feature_dim)
        K = self.key_proj(features)
        V = self.value_proj(features)
        
        # Reshape for multi-head attention
        # (batch, num_maps, num_heads, head_dim)
        Q = Q.view(batch_size, self.num_maps, self.num_heads, self.head_dim)
        K = K.view(batch_size, self.num_maps, self.num_heads, self.head_dim)
        V = V.view(batch_size, self.num_maps, self.num_heads, self.head_dim)
        
        # Transpose for attention computation
        # (batch, num_heads, num_maps, head_dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Compute attention with templates
        # templates: (num_heads, num_classes, head_dim)
        # Q: (batch, num_heads, num_maps, head_dim)
        # attention: (batch, num_heads, num_maps, num_classes)
        attention = torch.matmul(Q, self.templates.transpose(-1, -2))
        attention = attention / (self.head_dim ** 0.5 * self.temperature)
        
        # Apply importance weights
        attention = attention * importance_weights.view(1, 1, -1, 1)
        
        # Softmax over maps (which map votes for which class)
        attention_weights = F.softmax(attention, dim=2)
        
        # Aggregate across maps
        # (batch, num_heads, head_dim)
        weighted_V = torch.matmul(attention_weights.transpose(-1, -2), V)
        
        # Concatenate heads
        # (batch, num_classes, feature_dim)
        weighted_V = weighted_V.transpose(1, 2).contiguous()
        weighted_V = weighted_V.view(batch_size, self.num_classes, -1)
        
        # Average over classes dimension and project to logits
        features_agg = weighted_V.mean(dim=1)
        logits = self.out_proj(features_agg)
        
        return logits, attention_weights


class SoftMapVoting(nn.Module):
    """
    Soft map voting with learnable aggregation.
    
    Uses learnable attention mechanism to aggregate evidence from
    different transformation maps.
    """
    
    def __init__(self, num_maps: int, feature_dim: int, num_classes: int,
                 hidden_dim: int = 256, temperature: float = 1.0):
        """
        Args:
            num_maps: Number of transformation maps
            feature_dim: Dimension of feature vectors
            num_classes: Number of output classes
            hidden_dim: Hidden dimension for attention network
            temperature: Temperature for softmax
        """
        super().__init__()
        
        self.num_maps = num_maps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.temperature = temperature
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Attention network for computing map importance
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Class-specific attention
        self.class_attention = nn.Linear(hidden_dim, num_classes)
        
        # Map-class compatibility matrix
        self.map_class_compat = nn.Parameter(torch.zeros(num_maps, num_classes))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, transformed_features: torch.Tensor,
                importance_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform soft map voting.
        
        Args:
            transformed_features: Features from transformation maps
                                  (batch, num_maps, channels, height, width)
            importance_weights: Importance weights for each map (num_maps,)
            
        Returns:
            Tuple of:
                - Class logits (batch, num_classes)
                - Map voting weights (batch, num_maps)
        """
        batch_size = transformed_features.size(0)
        
        # Global average pooling
        features = transformed_features.view(-1, *transformed_features.shape[2:])
        features = self.global_pool(features).squeeze(-1).squeeze(-1)
        features = features.view(batch_size, self.num_maps, -1)
        
        # Project features
        projected = self.feature_proj(features)  # (batch, num_maps, hidden_dim)
        
        # Compute attention scores (which maps are important)
        attention_scores = self.attention_net(projected).squeeze(-1)  # (batch, num_maps)
        
        # Combine with pre-computed importance weights
        combined_importance = attention_scores + torch.log(importance_weights + 1e-10)
        attention_weights = F.softmax(combined_importance / self.temperature, dim=1)
        
        # Weighted aggregation of features
        weighted_features = torch.sum(projected * attention_weights.unsqueeze(-1), dim=1)
        
        # Classification
        logits = self.classifier(weighted_features)
        
        # Add map-class compatibility bias
        class_attention = self.class_attention(projected)  # (batch, num_maps, num_classes)
        class_attention = class_attention + self.map_class_compat.unsqueeze(0)
        class_attention = class_attention * attention_weights.unsqueeze(-1)
        logits = logits + class_attention.sum(dim=1)
        
        return logits, attention_weights


class ConsensusVoting(nn.Module):
    """
    Consensus-based voting mechanism.
    
    Maps vote independently for classes, and the final decision is based
    on consensus among maps.
    """
    
    def __init__(self, num_maps: int, feature_dim: int, num_classes: int):
        """
        Args:
            num_maps: Number of transformation maps
            feature_dim: Dimension of feature vectors
            num_classes: Number of output classes
        """
        super().__init__()
        
        self.num_maps = num_maps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Independent classifier for each map
        self.map_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(feature_dim // 2, num_classes)
            ) for _ in range(num_maps)
        ])
        
        # Learnable reliability weights for each map
        self.reliability = nn.Parameter(torch.ones(num_maps))
        
    def forward(self, transformed_features: torch.Tensor,
                importance_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform consensus voting.
        
        Args:
            transformed_features: Features from transformation maps
                                  (batch, num_maps, channels, height, width)
            importance_weights: Importance weights for each map (num_maps,)
            
        Returns:
            Tuple of:
                - Class logits (batch, num_classes)
                - Individual map votes (batch, num_maps, num_classes)
        """
        batch_size = transformed_features.size(0)
        
        # Global average pooling
        features = transformed_features.view(-1, *transformed_features.shape[2:])
        features = self.global_pool(features).squeeze(-1).squeeze(-1)
        features = features.view(batch_size, self.num_maps, -1)
        
        # Get votes from each map
        map_votes = []
        for i in range(self.num_maps):
            vote = self.map_classifiers[i](features[:, i])
            map_votes.append(vote)
            
        map_votes = torch.stack(map_votes, dim=1)  # (batch, num_maps, num_classes)
        
        # Combine reliability with importance
        weights = F.softmax(self.reliability, dim=0) * importance_weights
        weights = weights / (weights.sum() + 1e-10)
        
        # Weighted consensus
        logits = torch.sum(map_votes * weights.view(1, -1, 1), dim=1)
        
        return logits, map_votes


class HierarchicalVoting(nn.Module):
    """
    Hierarchical voting mechanism.
    
    Groups maps by transformation type and performs two-level voting:
    1. Within-group voting
    2. Between-group voting
    """
    
    def __init__(self, map_groups: list, feature_dim: int, num_classes: int,
                 temperature: float = 1.0):
        """
        Args:
            map_groups: List of integers indicating number of maps per group
            feature_dim: Dimension of feature vectors
            num_classes: Number of output classes
            temperature: Temperature for softmax
        """
        super().__init__()
        
        self.map_groups = map_groups
        self.num_groups = len(map_groups)
        self.total_maps = sum(map_groups)
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.temperature = temperature
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Group-level classifiers
        self.group_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(feature_dim // 2, num_classes)
            ) for _ in range(self.num_groups)
        ])
        
        # Within-group attention
        self.within_group_attention = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 4),
                nn.Tanh(),
                nn.Linear(feature_dim // 4, 1)
            ) for _ in range(self.num_groups)
        ])
        
        # Between-group weights
        self.group_weights = nn.Parameter(torch.ones(self.num_groups))
        
    def forward(self, transformed_features: torch.Tensor,
                importance_weights: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Perform hierarchical voting.
        
        Args:
            transformed_features: Features from transformation maps
                                  (batch, total_maps, channels, height, width)
            importance_weights: Importance weights for each map (total_maps,)
            
        Returns:
            Tuple of:
                - Class logits (batch, num_classes)
                - Dictionary with group-level voting info
        """
        batch_size = transformed_features.size(0)
        
        # Global average pooling
        features = transformed_features.view(-1, *transformed_features.shape[2:])
        features = self.global_pool(features).squeeze(-1).squeeze(-1)
        features = features.view(batch_size, self.total_maps, -1)
        
        group_logits = []
        group_attention_weights = []
        
        start_idx = 0
        for g, num_maps in enumerate(self.map_groups):
            end_idx = start_idx + num_maps
            
            # Get features for this group
            group_features = features[:, start_idx:end_idx]  # (batch, num_maps, feature_dim)
            group_importance = importance_weights[start_idx:end_idx]
            
            # Within-group attention
            attention = self.within_group_attention[g](group_features).squeeze(-1)
            attention = attention + torch.log(group_importance + 1e-10)
            attention = F.softmax(attention / self.temperature, dim=1)
            group_attention_weights.append(attention)
            
            # Aggregate features within group
            agg_features = torch.sum(group_features * attention.unsqueeze(-1), dim=1)
            
            # Group classification
            group_logit = self.group_classifiers[g](agg_features)
            group_logits.append(group_logit)
            
            start_idx = end_idx
            
        group_logits = torch.stack(group_logits, dim=1)  # (batch, num_groups, num_classes)
        
        # Between-group weighting
        group_weights = F.softmax(self.group_weights, dim=0)
        
        # Final aggregation
        logits = torch.sum(group_logits * group_weights.view(1, -1, 1), dim=1)
        
        voting_info = {
            'group_logits': group_logits,
            'group_weights': group_weights,
            'within_group_attention': group_attention_weights
        }
        
        return logits, voting_info
