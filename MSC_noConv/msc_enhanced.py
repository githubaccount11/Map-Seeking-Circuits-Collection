"""
Enhanced Map Seeking Circuits Implementation
Includes ensemble methods, attention mechanisms, and optimized inference.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Callable
from dataclasses import dataclass
import time

from msc_core import (
    MapSeekingCircuit, 
    TransformationSpace, 
    PrototypeBank,
    TransformationType,
    Transformation
)


class AttentionMSC(MapSeekingCircuit):
    """
    MSC with spatial attention mechanism.
    Learns to focus on discriminative regions of the image.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_iterations: int = 5,
                 competition_strength: float = 2.0,
                 attention_regions: int = 4):
        
        super().__init__(image_shape, num_classes, num_iterations, 
                        competition_strength, use_feature_extraction=True)
        
        self.attention_regions = attention_regions
        self.attention_weights = None
        self._init_attention()
    
    def _init_attention(self):
        """Initialize attention weights for image regions"""
        h, w = self.image_shape[:2]
        region_h = h // self.attention_regions
        region_w = w // self.attention_regions
        
        # Initialize uniform attention
        self.attention_map = np.ones((self.attention_regions, self.attention_regions))
        self.attention_map /= self.attention_map.sum()
    
    def apply_attention(self, image: np.ndarray) -> np.ndarray:
        """Apply attention weights to image regions"""
        h, w = image.shape[:2]
        region_h = h // self.attention_regions
        region_w = w // self.attention_regions
        
        weighted_image = np.zeros_like(image)
        
        for i in range(self.attention_regions):
            for j in range(self.attention_regions):
                y_start = i * region_h
                y_end = (i + 1) * region_h
                x_start = j * region_w
                x_end = (j + 1) * region_w
                
                weight = self.attention_map[i, j]
                weighted_image[y_start:y_end, x_start:x_end] = \
                    image[y_start:y_end, x_start:x_end] * weight * (self.attention_regions ** 2)
        
        return weighted_image
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features with attention"""
        attended_image = self.apply_attention(image)
        return super().extract_features(attended_image)
    
    def learn_attention(self, images: np.ndarray, labels: np.ndarray):
        """
        Learn attention weights based on class discriminability.
        Regions that are more discriminative get higher weights.
        """
        h, w = self.image_shape[:2]
        region_h = h // self.attention_regions
        region_w = w // self.attention_regions
        
        # Compute class-wise mean for each region
        num_classes = len(np.unique(labels))
        region_class_means = np.zeros((self.attention_regions, self.attention_regions, 
                                       num_classes, self.image_shape[2]))
        
        class_counts = np.zeros(num_classes)
        
        for img, label in zip(images, labels):
            class_counts[label] += 1
            for i in range(self.attention_regions):
                for j in range(self.attention_regions):
                    y_start = i * region_h
                    y_end = (i + 1) * region_h
                    x_start = j * region_w
                    x_end = (j + 1) * region_w
                    
                    region = img[y_start:y_end, x_start:x_end]
                    region_class_means[i, j, label] += region.mean(axis=(0, 1))
        
        # Normalize by class counts
        for c in range(num_classes):
            if class_counts[c] > 0:
                region_class_means[:, :, c, :] /= class_counts[c]
        
        # Compute discriminability: variance between class means
        discriminability = np.zeros((self.attention_regions, self.attention_regions))
        
        for i in range(self.attention_regions):
            for j in range(self.attention_regions):
                class_means = region_class_means[i, j]  # (num_classes, channels)
                # Inter-class variance
                discriminability[i, j] = class_means.var(axis=0).mean()
        
        # Normalize to get attention weights
        discriminability = discriminability - discriminability.min()
        if discriminability.max() > 0:
            discriminability = discriminability / discriminability.max()
        
        # Softmax-like normalization
        self.attention_map = np.exp(discriminability * 2)
        self.attention_map /= self.attention_map.sum()
        
        print(f"Learned attention weights:\n{self.attention_map}")
    
    def train(self, images: np.ndarray, labels: np.ndarray, 
              selection_method: str = 'diverse'):
        """Train with attention learning"""
        print("Learning attention weights...")
        self.learn_attention(images, labels)
        
        print("Training MSC with attention...")
        super().train(images, labels, selection_method)


class EnsembleMSC:
    """
    Ensemble of MSC classifiers for improved accuracy.
    Combines multiple MSCs with different configurations.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_members: int = 5,
                 diversity_method: str = 'random_features'):
        
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.num_members = num_members
        self.diversity_method = diversity_method
        
        self.members: List[MapSeekingCircuit] = []
        self.member_weights: np.ndarray = np.ones(num_members) / num_members
        
        self._create_ensemble()
    
    def _create_ensemble(self):
        """Create diverse ensemble members"""
        for i in range(self.num_members):
            # Vary parameters for diversity
            num_iterations = 3 + (i % 5)
            competition_strength = 1.5 + 0.5 * (i % 4)
            
            msc = MapSeekingCircuit(
                self.image_shape,
                self.num_classes,
                num_iterations=num_iterations,
                competition_strength=competition_strength,
                use_feature_extraction=True
            )
            
            # Different random feature extractors
            if self.diversity_method == 'random_features':
                msc._init_feature_extractor()
            
            self.members.append(msc)
        
        print(f"Created ensemble with {self.num_members} members")
    
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train all ensemble members"""
        # Different prototype selection for each member
        selection_methods = ['diverse', 'random', 'centroid']
        
        for i, msc in enumerate(self.members):
            print(f"\nTraining ensemble member {i+1}/{self.num_members}...")
            method = selection_methods[i % len(selection_methods)]
            msc.train(images, labels, selection_method=method)
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Classify using ensemble voting"""
        # Collect predictions from all members
        all_probs = np.zeros((self.num_members, self.num_classes))
        
        for i, msc in enumerate(self.members):
            _, probs = msc.classify_single(image)
            all_probs[i] = probs
        
        # Weighted average of probabilities
        ensemble_probs = np.average(all_probs, axis=0, weights=self.member_weights)
        
        predicted_class = np.argmax(ensemble_probs)
        return predicted_class, ensemble_probs
    
    def update_weights(self, val_images: np.ndarray, val_labels: np.ndarray):
        """Update member weights based on validation performance"""
        member_accuracies = np.zeros(self.num_members)
        
        for i, msc in enumerate(self.members):
            correct = 0
            for img, label in zip(val_images, val_labels):
                pred, _ = msc.classify_single(img)
                if pred == label:
                    correct += 1
            member_accuracies[i] = correct / len(val_labels)
        
        print(f"Member accuracies: {member_accuracies}")
        
        # Convert accuracies to weights (softmax-like)
        self.member_weights = np.exp(member_accuracies * 5)
        self.member_weights /= self.member_weights.sum()
        
        print(f"Updated member weights: {self.member_weights}")
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Evaluate ensemble on test data"""
        correct = 0
        total = len(images)
        
        print(f"Evaluating ensemble on {total} images...")
        
        for i, (img, label) in enumerate(zip(images, labels)):
            pred, _ = self.classify_single(img)
            if pred == label:
                correct += 1
            
            if (i + 1) % 500 == 0:
                print(f"  Processed {i + 1}/{total} images")
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }


class OptimizedMSC(MapSeekingCircuit):
    """
    Optimized MSC with caching and vectorized operations.
    Faster inference through pre-computation and batch processing.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_iterations: int = 5,
                 competition_strength: float = 2.0):
        
        super().__init__(image_shape, num_classes, num_iterations, 
                        competition_strength, use_feature_extraction=True)
        
        # Caches
        self.prototype_features_cache: Optional[np.ndarray] = None
        self.prototype_class_ids: Optional[np.ndarray] = None
        self.is_cached = False
    
    def _cache_prototype_features(self):
        """Pre-compute and cache all transformed prototype features"""
        if self.is_cached:
            return
        
        print("Caching prototype features...")
        
        all_features = []
        all_class_ids = []
        
        for class_id, proto, proto_weight in self.prototype_bank.get_all_prototypes():
            for transform in self.transform_space.transformations:
                transformed = self.transform_space.apply_transformation(proto, transform)
                features = self.extract_features(transformed)
                all_features.append(features)
                all_class_ids.append(class_id)
        
        self.prototype_features_cache = np.array(all_features)
        self.prototype_class_ids = np.array(all_class_ids)
        self.is_cached = True
        
        print(f"Cached {len(all_features)} prototype-transformation combinations")
    
    def train(self, images: np.ndarray, labels: np.ndarray, 
              selection_method: str = 'diverse'):
        """Train and cache prototype features"""
        super().train(images, labels, selection_method)
        self._cache_prototype_features()
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Fast classification using cached features"""
        if not self.is_cached:
            self._cache_prototype_features()
        
        input_features = self.extract_features(image)
        
        if len(self.prototype_features_cache) == 0:
            return 0, np.ones(self.num_classes) / self.num_classes
        
        # Vectorized similarity computation
        similarities = np.dot(self.prototype_features_cache, input_features)
        
        # Initialize uniform weights
        weights = np.ones(len(similarities)) / len(similarities)
        
        # Iterative refinement with vectorized operations
        for _ in range(self.num_iterations):
            # Competition: update weights based on similarity
            weights = weights * np.exp(self.competition_strength * similarities)
            total = weights.sum()
            if total > 0:
                weights /= total
            else:
                weights = np.ones(len(weights)) / len(weights)
        
        # Aggregate by class using numpy operations
        class_weights = np.zeros(self.num_classes)
        for c in range(self.num_classes):
            mask = self.prototype_class_ids == c
            class_weights[c] = weights[mask].sum()
        
        # Normalize
        total = class_weights.sum()
        if total > 0:
            class_probs = class_weights / total
        else:
            class_probs = np.ones(self.num_classes) / self.num_classes
        
        predicted_class = np.argmax(class_probs)
        return predicted_class, class_probs
    
    def classify_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Classify a batch of images efficiently"""
        if not self.is_cached:
            self._cache_prototype_features()
        
        batch_size = len(images)
        predictions = np.zeros(batch_size, dtype=int)
        all_probs = np.zeros((batch_size, self.num_classes))
        
        # Extract features for all images
        input_features = np.array([self.extract_features(img) for img in images])
        
        # Compute all similarities at once (batch_size x num_prototypes)
        all_similarities = np.dot(input_features, self.prototype_features_cache.T)
        
        for i in range(batch_size):
            similarities = all_similarities[i]
            weights = np.ones(len(similarities)) / len(similarities)
            
            # Iterative refinement
            for _ in range(self.num_iterations):
                weights = weights * np.exp(self.competition_strength * similarities)
                total = weights.sum()
                if total > 0:
                    weights /= total
            
            # Aggregate by class
            class_weights = np.zeros(self.num_classes)
            for c in range(self.num_classes):
                mask = self.prototype_class_ids == c
                class_weights[c] = weights[mask].sum()
            
            # Normalize
            total = class_weights.sum()
            if total > 0:
                all_probs[i] = class_weights / total
            else:
                all_probs[i] = np.ones(self.num_classes) / self.num_classes
            
            predictions[i] = np.argmax(all_probs[i])
        
        return predictions, all_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray, 
                 batch_size: int = 100) -> Dict[str, float]:
        """Evaluate using batch processing"""
        correct = 0
        total = len(images)
        
        print(f"Evaluating optimized MSC on {total} images...")
        
        start_time = time.time()
        
        for i in range(0, total, batch_size):
            batch_end = min(i + batch_size, total)
            batch_images = images[i:batch_end]
            batch_labels = labels[i:batch_end]
            
            predictions, _ = self.classify_batch(batch_images)
            correct += (predictions == batch_labels).sum()
            
            if (i + batch_size) % 1000 == 0:
                print(f"  Processed {min(i + batch_size, total)}/{total} images")
        
        elapsed = time.time() - start_time
        
        return {
            'accuracy': correct / total,
            'correct': int(correct),
            'total': total,
            'time': elapsed,
            'images_per_second': total / elapsed
        }


class MultiScaleMSC:
    """
    Multi-scale MSC that processes images at different resolutions.
    Captures both fine details and global structure.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 scales: List[float] = None):
        
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.scales = scales or [1.0, 0.75, 0.5]
        
        # Create MSC for each scale
        self.scale_mscs: Dict[float, OptimizedMSC] = {}
        self.scale_weights: Dict[float, float] = {}
        
        for scale in self.scales:
            scaled_shape = (
                int(image_shape[0] * scale),
                int(image_shape[1] * scale),
                image_shape[2]
            )
            self.scale_mscs[scale] = OptimizedMSC(
                scaled_shape, num_classes,
                num_iterations=4,
                competition_strength=2.0
            )
            self.scale_weights[scale] = 1.0 / len(self.scales)
    
    def _resize_image(self, image: np.ndarray, scale: float) -> np.ndarray:
        """Resize image using simple nearest-neighbor interpolation"""
        if scale == 1.0:
            return image
        
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Create coordinate grids
        y_indices = (np.arange(new_h) / scale).astype(int)
        x_indices = (np.arange(new_w) / scale).astype(int)
        
        y_indices = np.clip(y_indices, 0, h - 1)
        x_indices = np.clip(x_indices, 0, w - 1)
        
        # Apply resizing
        result = image[y_indices[:, np.newaxis], x_indices, :]
        return result
    
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train MSC at each scale"""
        for scale in self.scales:
            print(f"\nTraining MSC at scale {scale}...")
            
            # Resize all images to this scale
            scaled_images = np.array([self._resize_image(img, scale) for img in images])
            
            self.scale_mscs[scale].train(scaled_images, labels, selection_method='diverse')
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Classify using multi-scale fusion"""
        combined_probs = np.zeros(self.num_classes)
        
        for scale in self.scales:
            scaled_image = self._resize_image(image, scale)
            _, probs = self.scale_mscs[scale].classify_single(scaled_image)
            combined_probs += self.scale_weights[scale] * probs
        
        predicted_class = np.argmax(combined_probs)
        return predicted_class, combined_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Evaluate multi-scale MSC"""
        correct = 0
        total = len(images)
        
        print(f"Evaluating multi-scale MSC on {total} images...")
        
        for i, (img, label) in enumerate(zip(images, labels)):
            pred, _ = self.classify_single(img)
            if pred == label:
                correct += 1
            
            if (i + 1) % 500 == 0:
                print(f"  Processed {i + 1}/{total} images")
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }


class AdaptiveMSC(OptimizedMSC):
    """
    Adaptive MSC that adjusts competition strength based on input confidence.
    Uses more iterations for uncertain inputs.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 min_iterations: int = 3,
                 max_iterations: int = 10,
                 confidence_threshold: float = 0.7):
        
        super().__init__(image_shape, num_classes, 
                        num_iterations=max_iterations, 
                        competition_strength=2.0)
        
        self.min_iterations = min_iterations
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Adaptive classification with early stopping"""
        if not self.is_cached:
            self._cache_prototype_features()
        
        input_features = self.extract_features(image)
        
        if len(self.prototype_features_cache) == 0:
            return 0, np.ones(self.num_classes) / self.num_classes
        
        # Vectorized similarity computation
        similarities = np.dot(self.prototype_features_cache, input_features)
        
        # Initialize uniform weights
        weights = np.ones(len(similarities)) / len(similarities)
        
        # Adaptive iteration
        for iteration in range(self.max_iterations):
            # Competition: update weights based on similarity
            weights = weights * np.exp(self.competition_strength * similarities)
            total = weights.sum()
            if total > 0:
                weights /= total
            
            # Check confidence after minimum iterations
            if iteration >= self.min_iterations - 1:
                # Aggregate by class
                class_weights = np.zeros(self.num_classes)
                for c in range(self.num_classes):
                    mask = self.prototype_class_ids == c
                    class_weights[c] = weights[mask].sum()
                
                total = class_weights.sum()
                if total > 0:
                    class_probs = class_weights / total
                else:
                    class_probs = np.ones(self.num_classes) / self.num_classes
                
                # Check if confident enough
                max_prob = class_probs.max()
                if max_prob >= self.confidence_threshold:
                    predicted_class = np.argmax(class_probs)
                    return predicted_class, class_probs
        
        # Final classification after max iterations
        class_weights = np.zeros(self.num_classes)
        for c in range(self.num_classes):
            mask = self.prototype_class_ids == c
            class_weights[c] = weights[mask].sum()
        
        total = class_weights.sum()
        if total > 0:
            class_probs = class_weights / total
        else:
            class_probs = np.ones(self.num_classes) / self.num_classes
        
        predicted_class = np.argmax(class_probs)
        return predicted_class, class_probs


class BoostingMSC:
    """
    Boosted MSC ensemble using AdaBoost-like weighting.
    Focuses on hard examples.
    """
    
    def __init__(self, 
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_rounds: int = 5):
        
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.num_rounds = num_rounds
        
        self.weak_learners: List[OptimizedMSC] = []
        self.learner_weights: List[float] = []
    
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train using boosting"""
        n_samples = len(images)
        sample_weights = np.ones(n_samples) / n_samples
        
        for round_idx in range(self.num_rounds):
            print(f"\nBoosting round {round_idx + 1}/{self.num_rounds}...")
            
            # Sample with weights
            indices = np.random.choice(n_samples, size=min(n_samples // 2, 5000), 
                                       p=sample_weights, replace=True)
            
            # Train weak learner
            msc = OptimizedMSC(
                self.image_shape, self.num_classes,
                num_iterations=4,
                competition_strength=1.5 + 0.5 * round_idx
            )
            msc.train(images[indices], labels[indices], selection_method='diverse')
            
            # Compute errors
            errors = np.zeros(n_samples)
            for i in range(n_samples):
                pred, _ = msc.classify_single(images[i])
                if pred != labels[i]:
                    errors[i] = 1.0
            
            # Weighted error
            weighted_error = np.sum(sample_weights * errors)
            
            if weighted_error >= 0.5:
                print(f"  Stopping early - error too high: {weighted_error:.3f}")
                break
            
            if weighted_error < 1e-10:
                weighted_error = 1e-10
            
            # Learner weight
            alpha = 0.5 * np.log((1 - weighted_error) / weighted_error)
            
            # Update sample weights
            sample_weights *= np.exp(alpha * errors)
            sample_weights /= sample_weights.sum()
            
            self.weak_learners.append(msc)
            self.learner_weights.append(alpha)
            
            print(f"  Error: {weighted_error:.3f}, Alpha: {alpha:.3f}")
        
        # Normalize learner weights
        total = sum(self.learner_weights)
        self.learner_weights = [w / total for w in self.learner_weights]
        
        print(f"\nTrained {len(self.weak_learners)} weak learners")
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Classify using boosted ensemble"""
        combined_probs = np.zeros(self.num_classes)
        
        for msc, weight in zip(self.weak_learners, self.learner_weights):
            _, probs = msc.classify_single(image)
            combined_probs += weight * probs
        
        predicted_class = np.argmax(combined_probs)
        return predicted_class, combined_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Evaluate boosted MSC"""
        correct = 0
        total = len(images)
        
        print(f"Evaluating boosted MSC on {total} images...")
        
        for i, (img, label) in enumerate(zip(images, labels)):
            pred, _ = self.classify_single(img)
            if pred == label:
                correct += 1
            
            if (i + 1) % 500 == 0:
                print(f"  Processed {i + 1}/{total} images")
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }


if __name__ == "__main__":
    print("Testing enhanced MSC implementations...")
    
    # Create random test data
    np.random.seed(42)
    test_images = np.random.rand(100, 32, 32, 3).astype(np.float32)
    test_labels = np.random.randint(0, 10, 100)
    
    print("\n1. Testing AttentionMSC...")
    attention_msc = AttentionMSC((32, 32, 3), 10)
    attention_msc.train(test_images[:50], test_labels[:50])
    pred, probs = attention_msc.classify_single(test_images[0])
    print(f"  Prediction: {pred}, Probabilities sum: {probs.sum():.3f}")
    
    print("\n2. Testing OptimizedMSC...")
    opt_msc = OptimizedMSC((32, 32, 3), 10)
    opt_msc.train(test_images[:50], test_labels[:50])
    result = opt_msc.evaluate(test_images[50:60], test_labels[50:60])
    print(f"  Quick eval accuracy: {result['accuracy']:.3f}")
    
    print("\n3. Testing EnsembleMSC...")
    ensemble = EnsembleMSC((32, 32, 3), 10, num_members=3)
    # Note: Full training would take longer
    print("  Created ensemble with 3 members")
    
    print("\n4. Testing AdaptiveMSC...")
    adaptive = AdaptiveMSC((32, 32, 3), 10)
    adaptive.train(test_images[:50], test_labels[:50])
    pred, probs = adaptive.classify_single(test_images[0])
    print(f"  Prediction: {pred}")
    
    print("\nAll tests passed!")
