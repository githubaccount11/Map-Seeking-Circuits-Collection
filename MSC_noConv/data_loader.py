"""
CIFAR-10 Data Loading Utilities
Handles downloading, preprocessing, and augmentation of CIFAR-10 dataset.
"""

import numpy as np
import os
import pickle
import urllib.request
import tarfile
from typing import Tuple, Optional, Dict, List
import hashlib


# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# CIFAR-10 URL and expected hash
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"


def download_cifar10(data_dir: str = './data') -> str:
    """
    Download CIFAR-10 dataset if not already present.
    
    Args:
        data_dir: Directory to store the dataset
        
    Returns:
        Path to the extracted dataset directory
    """
    os.makedirs(data_dir, exist_ok=True)
    
    tar_path = os.path.join(data_dir, 'cifar-10-python.tar.gz')
    extract_path = os.path.join(data_dir, 'cifar-10-batches-py')
    
    # Check if already extracted
    if os.path.exists(extract_path):
        print(f"CIFAR-10 already exists at {extract_path}")
        return extract_path
    
    # Download if needed
    if not os.path.exists(tar_path):
        print(f"Downloading CIFAR-10 from {CIFAR10_URL}...")
        urllib.request.urlretrieve(CIFAR10_URL, tar_path)
        print("Download complete!")
    
    # Verify MD5
    print("Verifying download...")
    md5 = hashlib.md5(open(tar_path, 'rb').read()).hexdigest()
    if md5 != CIFAR10_MD5:
        raise RuntimeError(f"MD5 mismatch! Expected {CIFAR10_MD5}, got {md5}")
    
    # Extract
    print("Extracting...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(data_dir)
    
    print(f"CIFAR-10 extracted to {extract_path}")
    return extract_path


def _load_batch(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a single CIFAR-10 batch file"""
    with open(filepath, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    
    data = batch[b'data']
    labels = np.array(batch[b'labels'])
    
    # Reshape to (N, 3, 32, 32) then transpose to (N, 32, 32, 3)
    data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    
    return data, labels


def load_cifar10(data_dir: str = './data', 
                 normalize: bool = True,
                 flatten: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load CIFAR-10 dataset.
    
    Args:
        data_dir: Directory containing or to download the dataset
        normalize: Whether to normalize pixel values to [0, 1]
        flatten: Whether to flatten images to 1D vectors
        
    Returns:
        train_images, train_labels, test_images, test_labels
    """
    # Download if needed
    cifar_path = download_cifar10(data_dir)
    
    # Load training batches
    train_images = []
    train_labels = []
    
    for i in range(1, 6):
        batch_path = os.path.join(cifar_path, f'data_batch_{i}')
        images, labels = _load_batch(batch_path)
        train_images.append(images)
        train_labels.append(labels)
    
    train_images = np.concatenate(train_images, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)
    
    # Load test batch
    test_path = os.path.join(cifar_path, 'test_batch')
    test_images, test_labels = _load_batch(test_path)
    
    # Normalize
    if normalize:
        train_images = train_images.astype(np.float32) / 255.0
        test_images = test_images.astype(np.float32) / 255.0
    
    # Flatten if requested
    if flatten:
        train_images = train_images.reshape(len(train_images), -1)
        test_images = test_images.reshape(len(test_images), -1)
    
    print(f"Loaded CIFAR-10:")
    print(f"  Training: {train_images.shape}, {train_labels.shape}")
    print(f"  Test: {test_images.shape}, {test_labels.shape}")
    
    return train_images, train_labels, test_images, test_labels


def get_class_name(class_id: int) -> str:
    """Get the class name for a given class ID"""
    return CIFAR10_CLASSES[class_id]


def get_class_samples(images: np.ndarray, 
                      labels: np.ndarray, 
                      class_id: int, 
                      num_samples: int = 10) -> np.ndarray:
    """Get random samples from a specific class"""
    class_mask = labels == class_id
    class_images = images[class_mask]
    
    if len(class_images) < num_samples:
        return class_images
    
    indices = np.random.choice(len(class_images), num_samples, replace=False)
    return class_images[indices]


def create_subset(images: np.ndarray, 
                  labels: np.ndarray, 
                  samples_per_class: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a smaller subset of the data with equal samples per class.
    Useful for faster experimentation.
    """
    subset_images = []
    subset_labels = []
    
    num_classes = len(np.unique(labels))
    
    for class_id in range(num_classes):
        class_mask = labels == class_id
        class_images = images[class_mask]
        
        n_samples = min(len(class_images), samples_per_class)
        indices = np.random.choice(len(class_images), n_samples, replace=False)
        
        subset_images.append(class_images[indices])
        subset_labels.extend([class_id] * n_samples)
    
    subset_images = np.concatenate(subset_images, axis=0)
    subset_labels = np.array(subset_labels)
    
    # Shuffle
    perm = np.random.permutation(len(subset_images))
    return subset_images[perm], subset_labels[perm]


class DataAugmenter:
    """
    Data augmentation for CIFAR-10 images.
    Applies various transformations to increase training data diversity.
    """
    
    def __init__(self, 
                 horizontal_flip: bool = True,
                 brightness_range: Tuple[float, float] = (-0.1, 0.1),
                 contrast_range: Tuple[float, float] = (0.9, 1.1),
                 noise_std: float = 0.02):
        
        self.horizontal_flip = horizontal_flip
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.noise_std = noise_std
    
    def augment(self, image: np.ndarray) -> np.ndarray:
        """Apply random augmentations to a single image"""
        result = image.copy()
        
        # Random horizontal flip
        if self.horizontal_flip and np.random.random() > 0.5:
            result = np.fliplr(result)
        
        # Random brightness
        if self.brightness_range:
            delta = np.random.uniform(*self.brightness_range)
            result = np.clip(result + delta, 0, 1)
        
        # Random contrast
        if self.contrast_range:
            factor = np.random.uniform(*self.contrast_range)
            mean = result.mean()
            result = np.clip((result - mean) * factor + mean, 0, 1)
        
        # Random noise
        if self.noise_std > 0:
            noise = np.random.randn(*result.shape) * self.noise_std
            result = np.clip(result + noise, 0, 1)
        
        return result.astype(np.float32)
    
    def augment_batch(self, images: np.ndarray) -> np.ndarray:
        """Apply augmentation to a batch of images"""
        return np.array([self.augment(img) for img in images])


class FeaturePreprocessor:
    """
    Feature preprocessing for MSC.
    Extracts various features from images without using convolutions.
    """
    
    def __init__(self, 
                 use_color_histogram: bool = True,
                 use_gradient_histogram: bool = True,
                 use_spatial_pyramid: bool = True,
                 histogram_bins: int = 16):
        
        self.use_color_histogram = use_color_histogram
        self.use_gradient_histogram = use_gradient_histogram
        self.use_spatial_pyramid = use_spatial_pyramid
        self.histogram_bins = histogram_bins
    
    def extract_color_histogram(self, image: np.ndarray) -> np.ndarray:
        """Extract color histogram features"""
        features = []
        for c in range(image.shape[2]):
            hist, _ = np.histogram(image[:, :, c], bins=self.histogram_bins, range=(0, 1))
            hist = hist / hist.sum()  # Normalize
            features.append(hist)
        return np.concatenate(features)
    
    def extract_gradient_histogram(self, image: np.ndarray) -> np.ndarray:
        """Extract gradient orientation histogram (simple HOG-like)"""
        # Convert to grayscale
        gray = np.mean(image, axis=2)
        
        # Compute gradients
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        
        # Compute magnitude and orientation
        magnitude = np.sqrt(gx**2 + gy**2)
        orientation = np.arctan2(gy, gx)
        
        # Histogram of orientations weighted by magnitude
        hist, _ = np.histogram(orientation, bins=self.histogram_bins, 
                               range=(-np.pi, np.pi), weights=magnitude)
        
        if hist.sum() > 0:
            hist = hist / hist.sum()
        
        return hist
    
    def extract_spatial_pyramid(self, image: np.ndarray, levels: int = 2) -> np.ndarray:
        """Extract spatial pyramid features"""
        features = []
        
        for level in range(levels):
            n_cells = 2 ** level
            cell_h = image.shape[0] // n_cells
            cell_w = image.shape[1] // n_cells
            
            for i in range(n_cells):
                for j in range(n_cells):
                    cell = image[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                    # Mean color in cell
                    features.append(cell.mean(axis=(0, 1)))
                    # Variance in cell
                    features.append(cell.var(axis=(0, 1)))
        
        return np.concatenate(features)
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract all features from an image"""
        features = []
        
        if self.use_color_histogram:
            features.append(self.extract_color_histogram(image))
        
        if self.use_gradient_histogram:
            features.append(self.extract_gradient_histogram(image))
        
        if self.use_spatial_pyramid:
            features.append(self.extract_spatial_pyramid(image))
        
        return np.concatenate(features) if features else image.flatten()
    
    def extract_features_batch(self, images: np.ndarray) -> np.ndarray:
        """Extract features from a batch of images"""
        return np.array([self.extract_features(img) for img in images])


def compute_dataset_statistics(images: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute mean and std of the dataset for normalization"""
    mean = images.mean(axis=(0, 1, 2))
    std = images.std(axis=(0, 1, 2))
    return {'mean': mean, 'std': std}


def apply_normalization(images: np.ndarray, 
                        mean: np.ndarray, 
                        std: np.ndarray) -> np.ndarray:
    """Apply zero-mean unit-variance normalization"""
    return (images - mean) / (std + 1e-7)


def stratified_split(images: np.ndarray, 
                     labels: np.ndarray, 
                     val_ratio: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and validation sets, maintaining class balance.
    """
    train_images, train_labels = [], []
    val_images, val_labels = [], []
    
    num_classes = len(np.unique(labels))
    
    for class_id in range(num_classes):
        class_mask = labels == class_id
        class_images = images[class_mask]
        
        n_val = int(len(class_images) * val_ratio)
        n_train = len(class_images) - n_val
        
        # Shuffle
        perm = np.random.permutation(len(class_images))
        
        train_images.append(class_images[perm[:n_train]])
        train_labels.extend([class_id] * n_train)
        
        val_images.append(class_images[perm[n_train:]])
        val_labels.extend([class_id] * n_val)
    
    train_images = np.concatenate(train_images, axis=0)
    train_labels = np.array(train_labels)
    val_images = np.concatenate(val_images, axis=0)
    val_labels = np.array(val_labels)
    
    # Shuffle training set
    perm = np.random.permutation(len(train_images))
    train_images = train_images[perm]
    train_labels = train_labels[perm]
    
    return train_images, train_labels, val_images, val_labels


if __name__ == "__main__":
    # Test data loading
    print("Testing CIFAR-10 data loading...")
    
    train_images, train_labels, test_images, test_labels = load_cifar10()
    
    print(f"\nDataset shapes:")
    print(f"  Train images: {train_images.shape}")
    print(f"  Train labels: {train_labels.shape}")
    print(f"  Test images: {test_images.shape}")
    print(f"  Test labels: {test_labels.shape}")
    
    print(f"\nPixel value range: [{train_images.min():.3f}, {train_images.max():.3f}]")
    
    print(f"\nClass distribution (train):")
    for i, name in enumerate(CIFAR10_CLASSES):
        count = (train_labels == i).sum()
        print(f"  {name}: {count}")
    
    # Test augmentation
    print("\nTesting augmentation...")
    augmenter = DataAugmenter()
    sample = train_images[0]
    augmented = augmenter.augment(sample)
    print(f"  Original shape: {sample.shape}, Augmented shape: {augmented.shape}")
    
    # Test feature extraction
    print("\nTesting feature extraction...")
    preprocessor = FeaturePreprocessor()
    features = preprocessor.extract_features(sample)
    print(f"  Feature dimension: {features.shape}")
    
    print("\nAll tests passed!")
