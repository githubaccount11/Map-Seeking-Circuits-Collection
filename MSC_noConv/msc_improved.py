"""
Improved Map Seeking Circuits Implementation
Better feature extraction and more faithful MSC dynamics.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import time


class ImprovedFeatureExtractor:
    """
    Better feature extraction without CNNs.
    Uses hand-crafted features: HOG-like, color histograms, spatial features.
    """
    
    def __init__(self, image_shape: Tuple[int, int, int], feature_dim: int = 512):
        self.image_shape = image_shape
        self.feature_dim = feature_dim
        self.h, self.w, self.c = image_shape
        
    def extract_hog_features(self, image: np.ndarray, cell_size: int = 4, 
                             num_bins: int = 9) -> np.ndarray:
        """Extract HOG-like gradient orientation histograms"""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = 0.299 * image[:,:,0] + 0.587 * image[:,:,1] + 0.114 * image[:,:,2]
        else:
            gray = image
        
        # Compute gradients
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        
        # Magnitude and orientation
        magnitude = np.sqrt(gx**2 + gy**2)
        orientation = np.arctan2(gy, gx)  # Range: -pi to pi
        
        # Normalize orientation to [0, num_bins)
        orientation = (orientation + np.pi) / (2 * np.pi) * num_bins
        orientation = np.clip(orientation, 0, num_bins - 0.001)
        
        # Compute cell histograms
        num_cells_y = self.h // cell_size
        num_cells_x = self.w // cell_size
        
        features = []
        for cy in range(num_cells_y):
            for cx in range(num_cells_x):
                y_start = cy * cell_size
                y_end = (cy + 1) * cell_size
                x_start = cx * cell_size
                x_end = (cx + 1) * cell_size
                
                cell_mag = magnitude[y_start:y_end, x_start:x_end].flatten()
                cell_ori = orientation[y_start:y_end, x_start:x_end].flatten().astype(int)
                
                hist = np.zeros(num_bins)
                for m, o in zip(cell_mag, cell_ori):
                    hist[o % num_bins] += m
                
                # Normalize histogram
                norm = np.linalg.norm(hist)
                if norm > 0:
                    hist = hist / norm
                features.extend(hist)
        
        return np.array(features)
    
    def extract_color_histogram(self, image: np.ndarray, bins: int = 16) -> np.ndarray:
        """Extract color histograms for each channel"""
        features = []
        for c in range(min(image.shape[2], 3)):
            hist, _ = np.histogram(image[:,:,c], bins=bins, range=(0, 1))
            hist = hist.astype(np.float32)
            norm = hist.sum()
            if norm > 0:
                hist = hist / norm
            features.extend(hist)
        return np.array(features)
    
    def extract_spatial_features(self, image: np.ndarray, grid_size: int = 4) -> np.ndarray:
        """Extract spatial grid features (mean and std per cell)"""
        features = []
        cell_h = self.h // grid_size
        cell_w = self.w // grid_size
        
        for gy in range(grid_size):
            for gx in range(grid_size):
                y_start = gy * cell_h
                y_end = (gy + 1) * cell_h
                x_start = gx * cell_w
                x_end = (gx + 1) * cell_w
                
                cell = image[y_start:y_end, x_start:x_end]
                
                # Mean color per channel
                for c in range(min(cell.shape[2], 3)):
                    features.append(cell[:,:,c].mean())
                    features.append(cell[:,:,c].std())
        
        return np.array(features)
    
    def extract_edge_features(self, image: np.ndarray) -> np.ndarray:
        """Extract simple edge statistics"""
        if len(image.shape) == 3:
            gray = 0.299 * image[:,:,0] + 0.587 * image[:,:,1] + 0.114 * image[:,:,2]
        else:
            gray = image
        
        # Sobel-like operators
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        
        # Edge magnitude
        edges = np.sqrt(gx**2 + gy**2)
        
        # Statistics
        features = [
            edges.mean(),
            edges.std(),
            edges.max(),
            np.percentile(edges, 25),
            np.percentile(edges, 50),
            np.percentile(edges, 75),
        ]
        
        # Edge histogram in spatial regions
        for gy_idx in range(4):
            for gx_idx in range(4):
                cell = edges[gy_idx*8:(gy_idx+1)*8, gx_idx*8:(gx_idx+1)*8]
                features.append(cell.mean())
        
        return np.array(features)
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract all features and concatenate"""
        hog = self.extract_hog_features(image)
        color = self.extract_color_histogram(image)
        spatial = self.extract_spatial_features(image)
        edges = self.extract_edge_features(image)
        
        features = np.concatenate([hog, color, spatial, edges])
        
        # L2 normalize final feature vector
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features


class ImprovedMSC:
    """
    Improved Map Seeking Circuits with better feature extraction
    and balanced competition dynamics.
    """
    
    def __init__(self,
                 image_shape: Tuple[int, int, int],
                 num_classes: int,
                 num_iterations: int = 10,
                 competition_strength: float = 3.0,
                 temperature: float = 0.5):
        
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.num_iterations = num_iterations
        self.competition_strength = competition_strength
        self.temperature = temperature  # For softmax-like normalization
        
        # Feature extractor
        self.feature_extractor = ImprovedFeatureExtractor(image_shape)
        
        # Prototype storage
        self.max_prototypes_per_class = 50
        self.prototypes: Dict[int, List[np.ndarray]] = {i: [] for i in range(num_classes)}
        self.prototype_features: Dict[int, List[np.ndarray]] = {i: [] for i in range(num_classes)}
        
        # Class prior (will be computed from training data)
        self.class_prior = np.ones(num_classes) / num_classes
        
        # Cached data for fast inference
        self.all_features: Optional[np.ndarray] = None
        self.all_class_ids: Optional[np.ndarray] = None
        
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train MSC by selecting diverse prototypes"""
        print(f"Training Improved MSC with {len(images)} images...")
        
        # Compute class prior
        unique, counts = np.unique(labels, return_counts=True)
        for cls, cnt in zip(unique, counts):
            self.class_prior[cls] = cnt / len(labels)
        
        # Select prototypes for each class
        for class_id in range(self.num_classes):
            class_mask = labels == class_id
            class_images = images[class_mask]
            
            if len(class_images) == 0:
                continue
            
            print(f"  Processing class {class_id} ({len(class_images)} images)...")
            
            # Extract features for all class images
            class_features = np.array([
                self.feature_extractor.extract_features(img) 
                for img in class_images
            ])
            
            # Select diverse prototypes using k-medoids-like approach
            n_select = min(len(class_images), self.max_prototypes_per_class)
            selected_indices = self._select_diverse(class_features, n_select)
            
            for idx in selected_indices:
                self.prototypes[class_id].append(class_images[idx])
                self.prototype_features[class_id].append(class_features[idx])
        
        # Cache all prototype features for fast inference
        self._cache_features()
        
        total_prototypes = sum(len(p) for p in self.prototypes.values())
        print(f"Selected {total_prototypes} prototypes across {self.num_classes} classes")
    
    def _select_diverse(self, features: np.ndarray, n_select: int) -> List[int]:
        """Select diverse prototypes using farthest-first traversal"""
        n_samples = len(features)
        if n_samples <= n_select:
            return list(range(n_samples))
        
        # Start with random point
        selected = [np.random.randint(n_samples)]
        
        # Precompute pairwise distances (more efficient)
        # Using cosine distance: 1 - dot(a,b)
        similarities = np.dot(features, features.T)
        distances = 1 - similarities
        
        for _ in range(n_select - 1):
            # Find point with maximum distance to nearest selected point
            min_distances = distances[:, selected].min(axis=1)
            min_distances[selected] = -1  # Exclude already selected
            
            next_idx = np.argmax(min_distances)
            selected.append(next_idx)
        
        return selected
    
    def _cache_features(self):
        """Cache all prototype features for fast inference"""
        all_features = []
        all_class_ids = []
        
        for class_id in range(self.num_classes):
            for feat in self.prototype_features[class_id]:
                all_features.append(feat)
                all_class_ids.append(class_id)
        
        self.all_features = np.array(all_features) if all_features else np.array([])
        self.all_class_ids = np.array(all_class_ids) if all_class_ids else np.array([])
        
        print(f"Cached {len(self.all_features)} prototype features")
    
    def classify_single(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """Classify a single image using MSC competition"""
        if len(self.all_features) == 0:
            return 0, np.ones(self.num_classes) / self.num_classes
        
        # Extract input features
        input_features = self.feature_extractor.extract_features(image)
        
        # Compute similarities with all prototypes
        similarities = np.dot(self.all_features, input_features)
        
        # Initialize class scores (not prototype weights, but class-level)
        class_scores = np.zeros(self.num_classes)
        
        # Method 1: Max similarity per class
        for class_id in range(self.num_classes):
            mask = self.all_class_ids == class_id
            if mask.sum() > 0:
                class_similarities = similarities[mask]
                # Use top-k average instead of just max for stability
                k = min(5, len(class_similarities))
                top_k = np.sort(class_similarities)[-k:]
                class_scores[class_id] = top_k.mean()
        
        # Apply temperature scaling and softmax
        class_scores = class_scores / self.temperature
        
        # Subtract max for numerical stability
        class_scores = class_scores - class_scores.max()
        
        # Softmax
        exp_scores = np.exp(class_scores)
        class_probs = exp_scores / exp_scores.sum()
        
        # Apply class prior (Bayesian update)
        class_probs = class_probs * self.class_prior
        class_probs = class_probs / class_probs.sum()
        
        predicted_class = np.argmax(class_probs)
        return predicted_class, class_probs
    
    def classify_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Classify a batch of images"""
        batch_size = len(images)
        predictions = np.zeros(batch_size, dtype=int)
        all_probs = np.zeros((batch_size, self.num_classes))
        
        # Extract features for all images
        input_features = np.array([
            self.feature_extractor.extract_features(img) 
            for img in images
        ])
        
        if len(self.all_features) == 0:
            return predictions, np.ones((batch_size, self.num_classes)) / self.num_classes
        
        # Compute all similarities at once
        all_similarities = np.dot(input_features, self.all_features.T)
        
        for i in range(batch_size):
            similarities = all_similarities[i]
            
            # Compute class scores
            class_scores = np.zeros(self.num_classes)
            for class_id in range(self.num_classes):
                mask = self.all_class_ids == class_id
                if mask.sum() > 0:
                    class_sims = similarities[mask]
                    k = min(5, len(class_sims))
                    top_k = np.sort(class_sims)[-k:]
                    class_scores[class_id] = top_k.mean()
            
            # Temperature scaling and softmax
            class_scores = class_scores / self.temperature
            class_scores = class_scores - class_scores.max()
            exp_scores = np.exp(class_scores)
            class_probs = exp_scores / exp_scores.sum()
            
            # Apply class prior
            class_probs = class_probs * self.class_prior
            class_probs = class_probs / class_probs.sum()
            
            predictions[i] = np.argmax(class_probs)
            all_probs[i] = class_probs
        
        return predictions, all_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray, 
                 batch_size: int = 100) -> Dict:
        """Evaluate on test set"""
        total = len(images)
        correct = 0
        
        class_correct = np.zeros(self.num_classes)
        class_total = np.zeros(self.num_classes)
        
        print(f"Evaluating Improved MSC on {total} images...")
        start_time = time.time()
        
        for i in range(0, total, batch_size):
            batch_end = min(i + batch_size, total)
            batch_images = images[i:batch_end]
            batch_labels = labels[i:batch_end]
            
            predictions, _ = self.classify_batch(batch_images)
            
            for pred, true_label in zip(predictions, batch_labels):
                class_total[true_label] += 1
                if pred == true_label:
                    correct += 1
                    class_correct[true_label] += 1
            
            if (i + batch_size) % 1000 == 0:
                print(f"  Processed {min(i + batch_size, total)}/{total} images")
        
        elapsed = time.time() - start_time
        
        per_class_acc = class_correct / np.maximum(class_total, 1)
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total,
            'time': elapsed,
            'per_class_accuracy': per_class_acc.tolist(),
            'images_per_second': total / elapsed
        }


class NearestPrototypeMSC:
    """
    Simpler baseline: k-NN style classification with prototype features.
    """
    
    def __init__(self, image_shape: Tuple[int, int, int], num_classes: int, k: int = 5):
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.k = k
        
        self.feature_extractor = ImprovedFeatureExtractor(image_shape)
        self.prototype_features: List[np.ndarray] = []
        self.prototype_labels: List[int] = []
        self.max_prototypes_per_class = 100
    
    def train(self, images: np.ndarray, labels: np.ndarray):
        """Train by storing prototype features"""
        print(f"Training Nearest Prototype MSC with {len(images)} images...")
        
        for class_id in range(self.num_classes):
            class_mask = labels == class_id
            class_images = images[class_mask]
            
            if len(class_images) == 0:
                continue
            
            print(f"  Processing class {class_id}...")
            
            # Randomly select prototypes
            n_select = min(len(class_images), self.max_prototypes_per_class)
            indices = np.random.choice(len(class_images), n_select, replace=False)
            
            for idx in indices:
                feat = self.feature_extractor.extract_features(class_images[idx])
                self.prototype_features.append(feat)
                self.prototype_labels.append(class_id)
        
        self.prototype_features = np.array(self.prototype_features)
        self.prototype_labels = np.array(self.prototype_labels)
        
        print(f"Stored {len(self.prototype_features)} prototypes")
    
    def classify_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Classify using k-NN voting"""
        batch_size = len(images)
        predictions = np.zeros(batch_size, dtype=int)
        all_probs = np.zeros((batch_size, self.num_classes))
        
        # Extract features
        input_features = np.array([
            self.feature_extractor.extract_features(img) 
            for img in images
        ])
        
        # Compute similarities
        similarities = np.dot(input_features, self.prototype_features.T)
        
        for i in range(batch_size):
            sims = similarities[i]
            
            # Get top-k most similar prototypes
            top_k_idx = np.argsort(sims)[-self.k:]
            top_k_labels = self.prototype_labels[top_k_idx]
            top_k_sims = sims[top_k_idx]
            
            # Weighted voting
            class_votes = np.zeros(self.num_classes)
            for label, sim in zip(top_k_labels, top_k_sims):
                class_votes[label] += max(0, sim)  # Use similarity as weight
            
            # Normalize
            total = class_votes.sum()
            if total > 0:
                all_probs[i] = class_votes / total
            else:
                all_probs[i] = np.ones(self.num_classes) / self.num_classes
            
            predictions[i] = np.argmax(all_probs[i])
        
        return predictions, all_probs
    
    def evaluate(self, images: np.ndarray, labels: np.ndarray, 
                 batch_size: int = 100) -> Dict:
        """Evaluate on test set"""
        total = len(images)
        correct = 0
        
        class_correct = np.zeros(self.num_classes)
        class_total = np.zeros(self.num_classes)
        
        print(f"Evaluating Nearest Prototype MSC on {total} images...")
        start_time = time.time()
        
        for i in range(0, total, batch_size):
            batch_end = min(i + batch_size, total)
            batch_images = images[i:batch_end]
            batch_labels = labels[i:batch_end]
            
            predictions, _ = self.classify_batch(batch_images)
            
            for pred, true_label in zip(predictions, batch_labels):
                class_total[true_label] += 1
                if pred == true_label:
                    correct += 1
                    class_correct[true_label] += 1
            
            if (i + batch_size) % 1000 == 0:
                print(f"  Processed {min(i + batch_size, total)}/{total} images")
        
        elapsed = time.time() - start_time
        
        per_class_acc = class_correct / np.maximum(class_total, 1)
        
        return {
            'accuracy': correct / total,
            'correct': correct,
            'total': total,
            'time': elapsed,
            'per_class_accuracy': per_class_acc.tolist(),
            'images_per_second': total / elapsed
        }


if __name__ == "__main__":
    # Quick test
    print("Testing Improved MSC...")
    np.random.seed(42)
    
    # Fake data
    test_images = np.random.rand(100, 32, 32, 3).astype(np.float32)
    test_labels = np.random.randint(0, 10, 100)
    
    msc = ImprovedMSC((32, 32, 3), 10)
    msc.max_prototypes_per_class = 5
    msc.train(test_images[:50], test_labels[:50])
    
    result = msc.evaluate(test_images[50:], test_labels[50:])
    print(f"Test accuracy: {result['accuracy']*100:.2f}%")
    print(f"Per-class: {result['per_class_accuracy']}")
