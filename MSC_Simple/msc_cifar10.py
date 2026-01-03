"""
Simple Map Seeking Circuits (MSC) Implementation for CIFAR-10
============================================================

Map Seeking Circuits is a computational model for pattern recognition that uses
iterative correlation-based matching to find the best match between an input
and stored templates.

Key concepts:
1. Templates (Maps): Stored reference patterns from training data
2. Transformations: Optional geometric or intensity transformations
3. Activity Maps: Track which templates best match the input
4. Iterative Refinement: Repeatedly update activities based on correlations

This implementation is a straightforward, non-convolutional approach.
"""

import numpy as np
from typing import Tuple, List, Optional
import pickle
import os
import urllib.request
import tarfile


class CIFAR10Loader:
    """Load CIFAR-10 dataset without external dependencies."""
    
    CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.cifar_dir = os.path.join(data_dir, "cifar-10-batches-py")
        
    def download_and_extract(self):
        """Download and extract CIFAR-10 if not present."""
        if os.path.exists(self.cifar_dir):
            print("CIFAR-10 already downloaded.")
            return
            
        os.makedirs(self.data_dir, exist_ok=True)
        tar_path = os.path.join(self.data_dir, "cifar-10-python.tar.gz")
        
        print("Downloading CIFAR-10...")
        urllib.request.urlretrieve(self.CIFAR10_URL, tar_path)
        
        print("Extracting...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(self.data_dir)
        
        os.remove(tar_path)
        print("Done!")
    
    def _load_batch(self, filename: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load a single batch file."""
        with open(filename, 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        data = batch[b'data']
        labels = np.array(batch[b'labels'])
        return data, labels
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load all CIFAR-10 data."""
        self.download_and_extract()
        
        # Load training data (5 batches)
        train_data = []
        train_labels = []
        for i in range(1, 6):
            batch_file = os.path.join(self.cifar_dir, f"data_batch_{i}")
            data, labels = self._load_batch(batch_file)
            train_data.append(data)
            train_labels.append(labels)
        
        train_data = np.vstack(train_data)
        train_labels = np.hstack(train_labels)
        
        # Load test data
        test_file = os.path.join(self.cifar_dir, "test_batch")
        test_data, test_labels = self._load_batch(test_file)
        
        return train_data, train_labels, test_data, test_labels
    
    @staticmethod
    def get_class_names() -> List[str]:
        """Return CIFAR-10 class names."""
        return ['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck']


class MapSeekingCircuit:
    """
    Simple Map Seeking Circuit for pattern recognition.
    
    The MSC algorithm works by:
    1. Storing template patterns (maps) from training examples
    2. Computing correlations between input and templates
    3. Iteratively refining activity values to find best matches
    4. Selecting the class with highest cumulative activity
    
    This is a simplified version that:
    - Uses flattened image vectors as templates
    - Computes normalized correlation as similarity measure
    - Uses softmax-like competition between activities
    - Averages activities across templates per class for classification
    """
    
    def __init__(self, 
                 num_templates_per_class: int = 100,
                 num_iterations: int = 5,
                 temperature: float = 0.1,
                 use_grayscale: bool = True):
        """
        Initialize MSC.
        
        Args:
            num_templates_per_class: Number of template images to store per class
            num_iterations: Number of MSC iterations for refinement
            temperature: Temperature for softmax competition (lower = more selective)
            use_grayscale: Convert images to grayscale for simpler matching
        """
        self.num_templates_per_class = num_templates_per_class
        self.num_iterations = num_iterations
        self.temperature = temperature
        self.use_grayscale = use_grayscale
        self.num_classes = 10
        
        # Templates storage: list of (template_vector, class_label) per class
        self.templates: List[np.ndarray] = []
        self.template_labels: List[int] = []
        
    def _preprocess(self, images: np.ndarray) -> np.ndarray:
        """
        Preprocess images for MSC.
        
        Args:
            images: Raw image data of shape (N, 3072) for CIFAR-10
            
        Returns:
            Preprocessed and normalized image vectors
        """
        # Reshape to (N, 3, 32, 32) then to (N, 32, 32, 3)
        images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        
        if self.use_grayscale:
            # Convert to grayscale: 0.299*R + 0.587*G + 0.114*B
            images = np.dot(images[..., :3], [0.299, 0.587, 0.114])
        
        # Flatten
        images = images.reshape(images.shape[0], -1)
        
        # Normalize to zero mean and unit variance
        images = images.astype(np.float32)
        mean = images.mean(axis=1, keepdims=True)
        std = images.std(axis=1, keepdims=True) + 1e-8
        images = (images - mean) / std
        
        return images
    
    def _compute_correlation(self, input_vec: np.ndarray, 
                            template_vec: np.ndarray) -> float:
        """
        Compute normalized correlation between input and template.
        
        This is the core similarity measure in MSC - how well does
        the input match a stored template/map.
        
        Args:
            input_vec: Normalized input vector
            template_vec: Normalized template vector
            
        Returns:
            Correlation coefficient in range [-1, 1]
        """
        # Dot product of normalized vectors gives correlation
        correlation = np.dot(input_vec, template_vec)
        # Normalize by vector lengths (should be ~1 if pre-normalized)
        norm = np.linalg.norm(input_vec) * np.linalg.norm(template_vec) + 1e-8
        return correlation / norm
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax with temperature."""
        x = x / self.temperature
        exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
        return exp_x / (np.sum(exp_x) + 1e-8)
    
    def _msc_iteration(self, input_vec: np.ndarray, 
                       activities: np.ndarray) -> np.ndarray:
        """
        Perform one MSC iteration.
        
        The key MSC operation:
        1. Compute correlation of input with each template
        2. Weight correlations by current activities
        3. Update activities using competitive dynamics
        
        Args:
            input_vec: Preprocessed input image vector
            activities: Current activity values for each template
            
        Returns:
            Updated activity values
        """
        num_templates = len(self.templates)
        correlations = np.zeros(num_templates)
        
        # Compute correlations with all templates
        for i, template in enumerate(self.templates):
            correlations[i] = self._compute_correlation(input_vec, template)
        
        # Weight by current activities (evidence accumulation)
        weighted_correlations = correlations * activities
        
        # Apply competitive dynamics (softmax normalization)
        # Higher correlations get more activity, creating winner-take-all dynamics
        new_activities = self._softmax(correlations + weighted_correlations)
        
        return new_activities
    
    def fit(self, train_data: np.ndarray, train_labels: np.ndarray):
        """
        Store templates from training data.
        
        In MSC, we store "maps" (templates) that represent the patterns
        we want to recognize. Here we simply select examples from each class.
        
        Args:
            train_data: Training images of shape (N, 3072)
            train_labels: Training labels of shape (N,)
        """
        print(f"Storing {self.num_templates_per_class} templates per class...")
        
        # Preprocess all training data
        train_data = self._preprocess(train_data)
        
        self.templates = []
        self.template_labels = []
        
        # Store templates for each class
        for class_idx in range(self.num_classes):
            class_mask = train_labels == class_idx
            class_data = train_data[class_mask]
            
            # Randomly select templates for this class
            num_available = class_data.shape[0]
            num_to_select = min(self.num_templates_per_class, num_available)
            
            indices = np.random.choice(num_available, num_to_select, replace=False)
            selected_templates = class_data[indices]
            
            for template in selected_templates:
                self.templates.append(template)
                self.template_labels.append(class_idx)
        
        self.templates = [t for t in self.templates]  # Keep as list for flexibility
        self.template_labels = np.array(self.template_labels)
        
        print(f"Stored {len(self.templates)} templates total.")
    
    def predict_single(self, input_image: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Classify a single input image using MSC.
        
        The MSC classification process:
        1. Initialize uniform activities across all templates
        2. Iteratively refine activities based on correlations
        3. Sum activities per class to get class scores
        4. Return class with highest total activity
        
        Args:
            input_image: Single image vector (preprocessed)
            
        Returns:
            Tuple of (predicted_class, class_activities)
        """
        num_templates = len(self.templates)
        
        # Initialize activities uniformly
        activities = np.ones(num_templates) / num_templates
        
        # Iterative MSC refinement
        for iteration in range(self.num_iterations):
            activities = self._msc_iteration(input_image, activities)
        
        # Aggregate activities by class
        class_activities = np.zeros(self.num_classes)
        for i, label in enumerate(self.template_labels):
            class_activities[label] += activities[i]
        
        # Normalize by number of templates per class
        for class_idx in range(self.num_classes):
            count = np.sum(self.template_labels == class_idx)
            if count > 0:
                class_activities[class_idx] /= count
        
        predicted_class = np.argmax(class_activities)
        return predicted_class, class_activities
    
    def predict(self, test_data: np.ndarray) -> np.ndarray:
        """
        Classify multiple images.
        
        Args:
            test_data: Test images of shape (N, 3072)
            
        Returns:
            Array of predicted class labels
        """
        # Preprocess test data
        test_data = self._preprocess(test_data)
        
        predictions = []
        num_samples = test_data.shape[0]
        
        for i in range(num_samples):
            if (i + 1) % 100 == 0:
                print(f"Processing {i + 1}/{num_samples}...")
            
            pred, _ = self.predict_single(test_data[i])
            predictions.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, test_data: np.ndarray, test_labels: np.ndarray,
                 num_samples: Optional[int] = None) -> float:
        """
        Evaluate MSC on test data.
        
        Args:
            test_data: Test images
            test_labels: True labels
            num_samples: Number of samples to evaluate (None for all)
            
        Returns:
            Accuracy as a fraction
        """
        if num_samples is not None:
            indices = np.random.choice(len(test_labels), num_samples, replace=False)
            test_data = test_data[indices]
            test_labels = test_labels[indices]
        
        predictions = self.predict(test_data)
        accuracy = np.mean(predictions == test_labels)
        
        return accuracy


def main():
    """Main function to demonstrate MSC on CIFAR-10."""
    
    print("=" * 60)
    print("Map Seeking Circuits (MSC) - CIFAR-10 Classification")
    print("=" * 60)
    print()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Load CIFAR-10 data
    print("Loading CIFAR-10 dataset...")
    loader = CIFAR10Loader()
    train_data, train_labels, test_data, test_labels = loader.load_data()
    class_names = loader.get_class_names()
    
    print(f"Training samples: {train_data.shape[0]}")
    print(f"Test samples: {test_data.shape[0]}")
    print()
    
    # Create and train MSC
    print("Initializing Map Seeking Circuit...")
    msc = MapSeekingCircuit(
        num_templates_per_class=100,  # Store 100 templates per class
        num_iterations=5,              # 5 MSC iterations
        temperature=0.1,               # Softmax temperature
        use_grayscale=True             # Use grayscale for simplicity
    )
    
    print()
    msc.fit(train_data, train_labels)
    print()
    
    # Evaluate on a subset of test data
    num_test_samples = 500  # Evaluate on 500 samples for speed
    print(f"Evaluating on {num_test_samples} test samples...")
    print()
    
    accuracy = msc.evaluate(test_data, test_labels, num_samples=num_test_samples)
    
    print()
    print("=" * 60)
    print(f"MSC Classification Accuracy: {accuracy * 100:.2f}%")
    print("=" * 60)
    
    # Show some example predictions
    print()
    print("Example Predictions:")
    print("-" * 40)
    
    # Preprocess test data for individual predictions
    test_preprocessed = msc._preprocess(test_data[:10])
    
    for i in range(10):
        pred, class_activities = msc.predict_single(test_preprocessed[i])
        true_label = test_labels[i]
        
        correct = "✓" if pred == true_label else "✗"
        print(f"  {correct} True: {class_names[true_label]:12} | "
              f"Predicted: {class_names[pred]:12} | "
              f"Confidence: {class_activities[pred]:.4f}")
    
    print()
    print("Note: This is a simple implementation. Accuracy can be improved by:")
    print("  - Using more templates per class")
    print("  - Adding transformation invariance (shifts, rotations)")
    print("  - Using better feature representations")
    print("  - Tuning hyperparameters")


if __name__ == "__main__":
    main()
