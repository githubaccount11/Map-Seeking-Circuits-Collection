"""
Map Seeking Circuits (MSC) Core Implementation
Based on David Arathorn's work on solving inverse problems through superposition.

MSC works by:
1. Maintaining a set of prototype patterns for each class
2. Applying various transformations to prototypes
3. Using superposition to find the best matching transformation
4. Competition between prototypes to find the best match
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum
import warnings

warnings.filterwarnings('ignore')


class TransformationType(Enum):
    """Types of transformations applied in MSC"""
    IDENTITY = "identity"
    TRANSLATION = "translation"
    SCALE = "scale"
    ROTATION = "rotation"
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"


@dataclass
class Transformation:
    """Represents a single transformation with parameters"""
    transform_type: TransformationType
    params: Dict[str, float]
    
    def __hash__(self):
        return hash((self.transform_type, tuple(sorted(self.params.items()))))


class TransformationSpace:
    """
    Defines the space of transformations to search over.
    For non-conv implementation, we use pixel-level transformations.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 translation_range: int = 4,
                 scale_factors: List[float] = None,
                 rotation_angles: List[float] = None,
                 brightness_range: Tuple[float, float] = (-0.2, 0.2),
                 contrast_range: Tuple[float, float] = (0.8, 1.2)):
        
        self.image_shape = image_shape  # (H, W, C)
        self.translation_range = translation_range
        self.scale_factors = scale_factors or [0.9, 1.0, 1.1]
        self.rotation_angles = rotation_angles or [0, -5, 5]  # degrees
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        
        # Pre-compute transformation matrices for efficiency
        self._build_transformation_set()
    
    def _build_transformation_set(self):
        """Build the discrete set of transformations"""
        self.transformations = []
        
        # Identity
        self.transformations.append(
            Transformation(TransformationType.IDENTITY, {})
        )
        
        # Translations
        for dx in range(-self.translation_range, self.translation_range + 1, 2):
            for dy in range(-self.translation_range, self.translation_range + 1, 2):
                if dx != 0 or dy != 0:
                    self.transformations.append(
                        Transformation(TransformationType.TRANSLATION, {'dx': dx, 'dy': dy})
                    )
        
        # Brightness adjustments
        for b in np.linspace(self.brightness_range[0], self.brightness_range[1], 5):
            if b != 0:
                self.transformations.append(
                    Transformation(TransformationType.BRIGHTNESS, {'delta': b})
                )
        
        # Contrast adjustments
        for c in np.linspace(self.contrast_range[0], self.contrast_range[1], 5):
            if c != 1.0:
                self.transformations.append(
                    Transformation(TransformationType.CONTRAST, {'factor': c})
                )
        
        print(f"Built transformation space with {len(self.transformations)} transformations")
    
    def apply_transformation(self, image: np.ndarray, transform: Transformation) -> np.ndarray:
        """Apply a single transformation to an image"""
        if transform.transform_type == TransformationType.IDENTITY:
            return image.copy()
        
        elif transform.transform_type == TransformationType.TRANSLATION:
            return self._translate(image, int(transform.params['dx']), int(transform.params['dy']))
        
        elif transform.transform_type == TransformationType.BRIGHTNESS:
            return self._adjust_brightness(image, transform.params['delta'])
        
        elif transform.transform_type == TransformationType.CONTRAST:
            return self._adjust_contrast(image, transform.params['factor'])
        
        elif transform.transform_type == TransformationType.SCALE:
            return self._scale(image, transform.params['factor'])
        
        elif transform.transform_type == TransformationType.ROTATION:
            return self._rotate(image, transform.params['angle'])
        
        return image.copy()
    
    def _translate(self, image: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Translate image by (dx, dy) pixels"""
        result = np.zeros_like(image)
        h, w = image.shape[:2]
        
        # Calculate source and destination regions
        src_x_start = max(0, -dx)
        src_x_end = min(w, w - dx)
        src_y_start = max(0, -dy)
        src_y_end = min(h, h - dy)
        
        dst_x_start = max(0, dx)
        dst_x_end = min(w, w + dx)
        dst_y_start = max(0, dy)
        dst_y_end = min(h, h + dy)
        
        if len(image.shape) == 3:
            result[dst_y_start:dst_y_end, dst_x_start:dst_x_end, :] = \
                image[src_y_start:src_y_end, src_x_start:src_x_end, :]
        else:
            result[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
                image[src_y_start:src_y_end, src_x_start:src_x_end]
        
        return result
    
    def _adjust_brightness(self, image: np.ndarray, delta: float) -> np.ndarray:
        """Adjust image brightness"""
        return np.clip(image + delta, 0, 1)
    
    def _adjust_contrast(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image contrast"""
        mean = np.mean(image)
        return np.clip((image - mean) * factor + mean, 0, 1)
    
    def _scale(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Scale image by factor (simple nearest-neighbor)"""
        h, w = image.shape[:2]
        new_h, new_w = int(h * factor), int(w * factor)
        
        # Create coordinate grids
        y_indices = (np.arange(h) / factor).astype(int)
        x_indices = (np.arange(w) / factor).astype(int)
        
        y_indices = np.clip(y_indices, 0, h - 1)
        x_indices = np.clip(x_indices, 0, w - 1)
        
        # Apply scaling using indexing
        if len(image.shape) == 3:
            result = image[y_indices[:, np.newaxis], x_indices, :]
        else:
            result = image[y_indices[:, np.newaxis], x_indices]
        
        return result
    
    def _rotate(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by angle degrees (simple implementation)"""
        # For simplicity, we use a basic rotation without scipy
        # This is a simplified version - full implementation would use proper interpolation
        if angle == 0:
            return image.copy()
        
        h, w = image.shape[:2]
        center_y, center_x = h / 2, w / 2
        angle_rad = np.radians(angle)
        
        # Create output image
        result = np.zeros_like(image)
        
        # Create coordinate grids
        y_coords, x_coords = np.mgrid[0:h, 0:w]
        
        # Translate to center
        y_centered = y_coords - center_y
        x_centered = x_coords - center_x
        
        # Rotate
        cos_a, sin_a = np.cos(-angle_rad), np.sin(-angle_rad)
        y_rotated = y_centered * cos_a - x_centered * sin_a + center_y
        x_rotated = y_centered * sin_a + x_centered * cos_a + center_x
        
        # Nearest neighbor interpolation
        y_src = np.round(y_rotated).astype(int)
        x_src = np.round(x_rotated).astype(int)
        
        # Mask valid coordinates
        valid = (y_src >= 0) & (y_src < h) & (x_src >= 0) & (x_src < w)
        
        if len(image.shape) == 3:
            for c in range(image.shape[2]):
                result_c = result[:, :, c]
                result_c[valid] = image[:, :, c][y_src[valid], x_src[valid]]
        else:
            result[valid] = image[y_src[valid], x_src[valid]]
        
        return result


class PrototypeBank:
    """
    Stores and manages prototype patterns for each class.
    Prototypes are learned from training data.
    """
    
    def __init__(self, num_classes: int, max_prototypes_per_class: int = 50):
        self.num_classes = num_classes
        self.max_prototypes = max_prototypes_per_class
        self.prototypes: Dict[int, List[np.ndarray]] = {i: [] for i in range(num_classes)}
        self.prototype_weights: Dict[int, List[float]] = {i: [] for i in range(num_classes)}
    
    def add_prototype(self, class_id: int, pattern: np.ndarray, weight: float = 1.0):
        """Add a prototype pattern for a class"""
        if len(self.prototypes[class_id]) < self.max_prototypes:
            self.prototypes[class_id].append(pattern.copy())
            self.prototype_weights[class_id].append(weight)
    
    def get_prototypes(self, class_id: int) -> List[np.ndarray]:
        """Get all prototypes for a class"""
        return self.prototypes[class_id]
    
    def get_all_prototypes(self) -> List[Tuple[int, np.ndarray, float]]:
        """Get all prototypes across all classes"""
        result = []
        for class_id in range(self.num_classes):
            for proto, weight in zip(self.prototypes[class_id], self.prototype_weights[class_id]):
                result.append((class_id, proto, weight))
        return result
    
    def compute_class_centroid(self, class_id: int) -> Optional[np.ndarray]:
        """Compute weighted centroid of prototypes for a class"""
        if not self.prototypes[class_id]:
            return None
        
        weights = np.array(self.prototype_weights[class_id])
        weights = weights / weights.sum()
        
        centroid = np.zeros_like(self.prototypes[class_id][0])
        for proto, w in zip(self.prototypes[class_id], weights):
            centroid += w * proto
        
        return centroid


class MapSeekingCircuit:
    """
    Main MSC implementation for pattern recognition.
    
    The circuit works by:
    1. Taking an input pattern
    2. Computing residuals with all (prototype, transformation) combinations
    3. Using superposition weights to combine transformed prototypes
    4. Iteratively refining weights through competition
    5. Classifying based on final weight distribution
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_iterations: int = 5,
                 competition_strength: float = 2.0,
                 use_feature_extraction: bool = True):
        
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.num_iterations = num_iterations
        self.competition_strength = competition_strength
        self.use_feature_extraction = use_feature_extraction
        
        # Initialize components
        self.transform_space = TransformationSpace(image_shape)
        self.prototype_bank = PrototypeBank(num_classes)
        
        # Feature extraction weights (learned or random)
        self.feature_dim = 256
        if use_feature_extraction:
            self._init_feature_extractor()
    
    def _init_feature_extractor(self):
        """Initialize random feature extraction (like extreme learning machine)"""
        flat_size = np.prod(self.image_shape)
        # Random projection for feature extraction
        self.random_weights = np.random.randn(flat_size, self.feature_dim) * 0.1
        self.random_bias = np.random.randn(self.feature_dim) * 0.1
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features from image using random projection + nonlinearity"""
        if not self.use_feature_extraction:
            return image.flatten()
        
        flat = image.flatten()
        features = np.dot(flat, self.random_weights) + self.random_bias
        # ReLU-like nonlinearity
        features = np.maximum(0, features)
        # L2 normalize
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features
    
    def compute_similarity(self, input_features: np.ndarray, prototype_features: np.ndarray) -> float:
        """Compute similarity between input and prototype features"""
        # Cosine similarity
        dot_product = np.dot(input_features, prototype_features)
        return dot_product
    
    def _superposition_step(self, 
                           input_features: np.ndarray,
                           prototype_features: List[Tuple[int, np.ndarray, float]],
                           weights: np.ndarray) -> np.ndarray:
        """
        Compute superposition of transformed prototypes.
        Returns residual with input.
        """
        # Weighted sum of prototype features
        superposition = np.zeros_like(input_features)
        total_weight = weights.sum()
        
        if total_weight > 0:
            for i, (class_id, features, proto_weight) in enumerate(prototype_features):
                superposition += weights[i] * features
            superposition /= total_weight
        
        # Residual
        residual = input_features - superposition
        return residual
    
    def _competition_step(self, 
                         input_features: np.ndarray,
                         prototype_features: List[Tuple[int, np.ndarray, float]],
                         weights: np.ndarray) -> np.ndarray:
        """
        Competition step - update weights based on similarity.
        Better matching prototypes get higher weights.
        """
        new_weights = np.zeros_like(weights)
        
        for i, (class_id, features, proto_weight) in enumerate(prototype_features):
            similarity = self.compute_similarity(input_features, features)
            # Apply competition strength as exponent
            new_weights[i] = weights[i] * np.exp(self.competition_strength * similarity)
        
        # Normalize
        total = new_weights.sum()
        if total > 0:
            new_weights /= total
        else:
            new_weights = np.ones_like(weights) / len(weights)
        
        return new_weights
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Classify a single image using MSC.
        Returns predicted class and class probabilities.
        """
        input_features = self.extract_features(image)
        
        # Get all (prototype, transformation) combinations and their features
        prototype_transform_features = []
        
        for class_id, proto, proto_weight in self.prototype_bank.get_all_prototypes():
            for transform in self.transform_space.transformations:
                transformed = self.transform_space.apply_transformation(proto, transform)
                features = self.extract_features(transformed)
                prototype_transform_features.append((class_id, features, proto_weight))
        
        if not prototype_transform_features:
            # No prototypes, return random
            return 0, np.ones(self.num_classes) / self.num_classes
        
        # Initialize uniform weights
        num_combinations = len(prototype_transform_features)
        weights = np.ones(num_combinations) / num_combinations
        
        # Iterative refinement
        for iteration in range(self.num_iterations):
            # Superposition
            residual = self._superposition_step(input_features, prototype_transform_features, weights)
            
            # Competition
            weights = self._competition_step(input_features, prototype_transform_features, weights)
        
        # Aggregate weights by class
        class_weights = np.zeros(self.num_classes)
        for i, (class_id, _, _) in enumerate(prototype_transform_features):
            class_weights[class_id] += weights[i]
        
        # Normalize to get probabilities
        total = class_weights.sum()
        if total > 0:
            class_probs = class_weights / total
        else:
            class_probs = np.ones(self.num_classes) / self.num_classes
        
        predicted_class = np.argmax(class_probs)
        return predicted_class, class_probs
    
    def train(self, images: np.ndarray, labels: np.ndarray, 
              selection_method: str = 'diverse'):
        """
        Train the MSC by selecting prototypes from training data.
        
        Args:
            images: Training images (N, H, W, C)
            labels: Training labels (N,)
            selection_method: 'random', 'diverse', or 'centroid'
        """
        print(f"Training MSC with {len(images)} images...")
        
        if selection_method == 'random':
            self._select_random_prototypes(images, labels)
        elif selection_method == 'diverse':
            self._select_diverse_prototypes(images, labels)
        elif selection_method == 'centroid':
            self._select_centroid_prototypes(images, labels)
        else:
            raise ValueError(f"Unknown selection method: {selection_method}")
        
        total_prototypes = sum(len(p) for p in self.prototype_bank.prototypes.values())
        print(f"Selected {total_prototypes} prototypes across {self.num_classes} classes")
    
    def _select_random_prototypes(self, images: np.ndarray, labels: np.ndarray):
        """Select random prototypes from each class"""
        for class_id in range(self.num_classes):
            class_mask = labels == class_id
            class_images = images[class_mask]
            
            n_select = min(len(class_images), self.prototype_bank.max_prototypes)
            indices = np.random.choice(len(class_images), n_select, replace=False)
            
            for idx in indices:
                self.prototype_bank.add_prototype(class_id, class_images[idx])
    
    def _select_diverse_prototypes(self, images: np.ndarray, labels: np.ndarray):
        """Select diverse prototypes using k-means-like selection"""
        for class_id in range(self.num_classes):
            class_mask = labels == class_id
            class_images = images[class_mask]
            
            if len(class_images) == 0:
                continue
            
            # Extract features for all class images
            features = np.array([self.extract_features(img) for img in class_images])
            
            n_select = min(len(class_images), self.prototype_bank.max_prototypes)
            
            # Greedy diverse selection
            selected_indices = []
            
            # Start with a random image
            first_idx = np.random.randint(len(class_images))
            selected_indices.append(first_idx)
            
            # Greedily add most different images
            for _ in range(n_select - 1):
                max_min_dist = -1
                best_idx = -1
                
                for i in range(len(class_images)):
                    if i in selected_indices:
                        continue
                    
                    # Compute minimum distance to selected
                    min_dist = float('inf')
                    for sel_idx in selected_indices:
                        dist = np.linalg.norm(features[i] - features[sel_idx])
                        min_dist = min(min_dist, dist)
                    
                    if min_dist > max_min_dist:
                        max_min_dist = min_dist
                        best_idx = i
                
                if best_idx >= 0:
                    selected_indices.append(best_idx)
            
            for idx in selected_indices:
                self.prototype_bank.add_prototype(class_id, class_images[idx])
    
    def _select_centroid_prototypes(self, images: np.ndarray, labels: np.ndarray):
        """Select prototypes closest to class centroids"""
        for class_id in range(self.num_classes):
            class_mask = labels == class_id
            class_images = images[class_mask]
            
            if len(class_images) == 0:
                continue
            
            # Compute centroid
            features = np.array([self.extract_features(img) for img in class_images])
            centroid = features.mean(axis=0)
            
            # Select images closest to centroid
            distances = np.linalg.norm(features - centroid, axis=1)
            n_select = min(len(class_images), self.prototype_bank.max_prototypes)
            closest_indices = np.argsort(distances)[:n_select]
            
            for idx in closest_indices:
                self.prototype_bank.add_prototype(class_id, class_images[idx])
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray, 
                 batch_size: int = 100) -> Dict[str, float]:
        """
        Evaluate MSC on test data.
        Returns accuracy and other metrics.
        """
        correct = 0
        total = len(images)
        
        class_correct = np.zeros(self.num_classes)
        class_total = np.zeros(self.num_classes)
        
        print(f"Evaluating on {total} images...")
        
        for i in range(0, total, batch_size):
            batch_end = min(i + batch_size, total)
            
            for j in range(i, batch_end):
                pred_class, _ = self.classify_single(images[j])
                true_class = labels[j]
                
                if pred_class == true_class:
                    correct += 1
                    class_correct[true_class] += 1
                
                class_total[true_class] += 1
            
            if (i + batch_size) % 500 == 0:
                print(f"  Processed {min(i + batch_size, total)}/{total} images")
        
        accuracy = correct / total
        per_class_accuracy = class_correct / np.maximum(class_total, 1)
        
        return {
            'accuracy': accuracy,
            'per_class_accuracy': per_class_accuracy.tolist(),
            'correct': correct,
            'total': total
        }


class HierarchicalMSC:
    """
    Hierarchical MSC with coarse-to-fine classification.
    First classifies into coarse categories, then refines.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 coarse_groups: Dict[int, List[int]] = None):
        """
        Args:
            image_shape: Shape of input images
            num_classes: Number of fine-grained classes
            coarse_groups: Mapping from coarse class to list of fine classes
        """
        self.image_shape = image_shape
        self.num_classes = num_classes
        
        # Default coarse groups for CIFAR-10
        # Group 0: vehicles (airplane, automobile, ship, truck)
        # Group 1: animals (bird, cat, deer, dog, frog, horse)
        if coarse_groups is None:
            self.coarse_groups = {
                0: [0, 1, 8, 9],  # airplane, automobile, ship, truck
                1: [2, 3, 4, 5, 6, 7]  # bird, cat, deer, dog, frog, horse
            }
        else:
            self.coarse_groups = coarse_groups
        
        self.num_coarse = len(self.coarse_groups)
        
        # Create fine-to-coarse mapping
        self.fine_to_coarse = {}
        for coarse_id, fine_ids in self.coarse_groups.items():
            for fine_id in fine_ids:
                self.fine_to_coarse[fine_id] = coarse_id
        
        # Coarse level MSC
        self.coarse_msc = MapSeekingCircuit(
            image_shape, self.num_coarse,
            num_iterations=3,
            competition_strength=1.5
        )
        
        # Fine level MSCs (one per coarse group)
        self.fine_mscs = {}
        for coarse_id, fine_ids in self.coarse_groups.items():
            self.fine_mscs[coarse_id] = MapSeekingCircuit(
                image_shape, len(fine_ids),
                num_iterations=5,
                competition_strength=2.0
            )
    
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train hierarchical MSC"""
        # Create coarse labels
        coarse_labels = np.array([self.fine_to_coarse[l] for l in labels])
        
        # Train coarse MSC
        print("Training coarse-level MSC...")
        self.coarse_msc.train(images, coarse_labels, selection_method='diverse')
        
        # Train fine MSCs
        for coarse_id, fine_ids in self.coarse_groups.items():
            print(f"Training fine-level MSC for coarse group {coarse_id}...")
            
            # Get images belonging to this coarse group
            mask = np.isin(labels, fine_ids)
            group_images = images[mask]
            group_labels = labels[mask]
            
            # Remap labels to local indices
            fine_id_to_local = {fid: i for i, fid in enumerate(fine_ids)}
            local_labels = np.array([fine_id_to_local[l] for l in group_labels])
            
            self.fine_mscs[coarse_id].train(group_images, local_labels, selection_method='diverse')
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Classify using hierarchical approach"""
        # Coarse classification
        coarse_pred, coarse_probs = self.coarse_msc.classify_single(image)
        
        # Fine classification within predicted coarse group
        fine_ids = self.coarse_groups[coarse_pred]
        fine_pred_local, fine_probs_local = self.fine_mscs[coarse_pred].classify_single(image)
        
        # Map back to global class
        fine_pred_global = fine_ids[fine_pred_local]
        
        # Compute global probabilities
        global_probs = np.zeros(self.num_classes)
        for coarse_id, fine_id_list in self.coarse_groups.items():
            coarse_prob = coarse_probs[coarse_id]
            if coarse_id == coarse_pred:
                for i, fine_id in enumerate(fine_id_list):
                    global_probs[fine_id] = coarse_prob * fine_probs_local[i]
            else:
                # Distribute uniformly among fine classes in other groups
                _, other_fine_probs = self.fine_mscs[coarse_id].classify_single(image)
                for i, fine_id in enumerate(fine_id_list):
                    global_probs[fine_id] = coarse_prob * other_fine_probs[i]
        
        return fine_pred_global, global_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Evaluate hierarchical MSC"""
        correct = 0
        total = len(images)
        
        print(f"Evaluating hierarchical MSC on {total} images...")
        
        for i in range(total):
            pred_class, _ = self.classify_single(images[i])
            if pred_class == labels[i]:
                correct += 1
            
            if (i + 1) % 500 == 0:
                print(f"  Processed {i + 1}/{total} images")
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }
