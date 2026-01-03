# Map Seeking Circuits (MSC) for CIFAR-10

A pure NumPy implementation of Map Seeking Circuits for image classification on the CIFAR-10 dataset, **without using convolutional neural networks**.

## Overview

Map Seeking Circuits (MSC), introduced by David Arathorn, is an approach to pattern recognition that solves inverse problems through superposition and competition. Unlike traditional neural networks, MSC:

1. **Stores prototype patterns** from each class
2. **Applies various transformations** (translation, brightness, contrast, etc.) to prototypes
3. **Uses superposition** to combine transformed prototypes
4. **Employs competition** to find the best matching prototype-transformation pair
5. **Iteratively refines** weights to classify inputs

This implementation is designed to work without convolutions, using only dense operations and explicit transformations.

## Experimental Results

Tested on CIFAR-10 with 5000 training samples per class, 100 prototypes per class:

| Model | Val Accuracy | Test Accuracy | Training Time | Notes |
|-------|--------------|---------------|---------------|-------|
| **Nearest Prototype** | 34.94% | **35.22%** | 2.1s | k-NN with HOG features (best) |
| **Improved MSC** | 27.60% | 27.03% | 90.0s | MSC with HOG + spatial features |
| **Optimized MSC** | 15.96% | 15.41% | 520.4s | Random projection features |

### Per-Class Accuracy (Best Model - Nearest Prototype)

| Class | Accuracy |
|-------|----------|
| frog | 66.10% |
| ship | 55.90% |
| automobile | 43.40% |
| truck | 42.50% |
| airplane | 34.60% |
| horse | 32.60% |
| deer | 23.70% |
| dog | 22.50% |
| bird | 19.40% |
| cat | 11.50% |

## Project Structure

```
MSC_noConv/
├── msc_core.py          # Core MSC implementation (MapSeekingCircuit, HierarchicalMSC)
├── msc_enhanced.py      # Enhanced variants (ensemble, attention, adaptive, boosting)
├── msc_improved.py      # Improved MSC with HOG/color features
├── data_loader.py       # CIFAR-10 data loading utilities
├── train.py             # Training and evaluation script
├── MSC_noConv.sh        # SLURM job script
├── requirements.txt     # Dependencies (only NumPy!)
└── README.md            # This file
```

## Key Components

### Core Classes (msc_core.py)

- **`TransformationSpace`**: Defines geometric/photometric transformations (translation, brightness, contrast)
- **`PrototypeBank`**: Stores and manages prototype patterns for each class
- **`MapSeekingCircuit`**: Main MSC classifier with superposition and competition
- **`HierarchicalMSC`**: Two-level coarse-to-fine classification

### Improved Classes (msc_improved.py)

- **`ImprovedFeatureExtractor`**: Hand-crafted features (HOG, color histograms, spatial grid, edges)
- **`ImprovedMSC`**: MSC with better features and temperature-scaled softmax
- **`NearestPrototypeMSC`**: k-NN baseline using HOG features (best accuracy)

### Enhanced Classes (msc_enhanced.py)

- **`OptimizedMSC`**: Cached prototype features for faster inference
- **`EnsembleMSC`**: Multiple MSC classifiers combined
- **`AttentionMSC`**: Spatial attention mechanism
- **`MultiScaleMSC`**: Multi-resolution processing
- **`AdaptiveMSC`**: Dynamic iteration count based on confidence
- **`BoostingMSC`**: AdaBoost-like sample weighting

## Installation

```bash
cd MSC_noConv
pip install -r requirements.txt  # Only NumPy required!
```

## Usage

### Quick Demo

```bash
python train.py --model nearest --train-samples 500 --test-samples 200
```

### Full Training (Recommended Models)

```bash
# Nearest Prototype MSC (Best accuracy - 35%)
python train.py --model nearest --prototypes 100

# Improved MSC with HOG features (27%)
python train.py --model improved --prototypes 100 --iterations 10 --competition-strength 3.0

# Optimized MSC baseline (15%)
python train.py --model optimized --prototypes 100 --iterations 5
```

### SLURM Cluster

```bash
sbatch MSC_noConv.sh
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | optimized | Model: basic, optimized, improved, nearest, ensemble, attention, hierarchical, multiscale, adaptive, boosting |
| `--prototypes` | 50 | Number of prototypes per class |
| `--iterations` | 5 | Number of competition iterations |
| `--competition-strength` | 2.0 | Competition strength parameter |
| `--train-samples` | 5000 | Training samples per class (0 for all) |
| `--test-samples` | 1000 | Test samples per class (0 for all) |
| `--selection-method` | diverse | Prototype selection: random, diverse, centroid |
| `--data-dir` | ./data | Directory for CIFAR-10 data |
| `--output-dir` | ./results | Directory for results |

## How MSC Works

### Algorithm Flow

```
Input Image → Feature Extraction → 
    For each (prototype, transformation):
        → Apply transformation → Extract features → Compute similarity
    → Initialize uniform weights
    → Iterate:
        → Superposition (weighted sum of prototype features)
        → Competition (update weights based on similarity)
    → Aggregate weights by class
    → Output: Class with highest weight
```

### Competition Mechanism

Weights are updated using exponential scaling:
```python
w_i = w_i * exp(competition_strength * similarity_i)
w_i = w_i / sum(w)  # Normalize
```

### Feature Extraction

**Improved Models (HOG-based):**
1. **HOG Features**: 8x8 cell grid, 9 orientation bins, magnitude-weighted
2. **Color Histograms**: 16 bins per RGB channel
3. **Spatial Grid**: 4x4 grid, mean/std per channel per cell
4. **Edge Statistics**: Mean, std, max, percentiles, regional density

**Original Models (Random Projection):**
```python
features = ReLU(image.flatten() @ random_weights + bias)
features = features / ||features||  # L2 normalize
```

### Transformation Space

- **Identity**: No change
- **Translation**: ±4, ±2 pixels in x/y
- **Brightness**: ±0.1, ±0.2
- **Contrast**: 0.8, 0.9, 1.1, 1.2

## API Examples

### Nearest Prototype (Best Model)

```python
from msc_improved import NearestPrototypeMSC
from data_loader import load_cifar10

train_images, train_labels, test_images, test_labels = load_cifar10()

msc = NearestPrototypeMSC((32, 32, 3), num_classes=10, k=5)
msc.max_prototypes_per_class = 100
msc.train(train_images, train_labels)

results = msc.evaluate(test_images, test_labels)
print(f"Accuracy: {results['accuracy']*100:.2f}%")  # ~35%
```

### Improved MSC

```python
from msc_improved import ImprovedMSC

msc = ImprovedMSC(
    image_shape=(32, 32, 3),
    num_classes=10,
    num_iterations=10,
    competition_strength=3.0,
    temperature=0.5
)
msc.max_prototypes_per_class = 100
msc.train(train_images, train_labels)

predictions, probs = msc.classify_batch(test_images[:100])
```

### Core MSC

```python
from msc_core import MapSeekingCircuit

msc = MapSeekingCircuit(
    image_shape=(32, 32, 3),
    num_classes=10,
    num_iterations=5,
    competition_strength=2.0
)
msc.prototype_bank.max_prototypes = 50
msc.train(train_images, train_labels, selection_method='diverse')

pred_class, probs = msc.classify_single(test_images[0])
```

## Performance Context

**Why ~35% accuracy (vs CNNs at 95%)?**

1. **No learned features**: Hand-crafted HOG/color features don't adapt to data
2. **Simple transformations**: Only explicit geometric/photometric transforms
3. **No hierarchical representations**: Unlike CNN layers
4. **Design purpose**: MSC was designed for different problems (pose estimation, etc.)

**Context:**
- Random chance: 10%
- HOG + SVM (classic): ~55-60%
- Simple CNN: ~75-85%
- ResNet/ViT: ~95%+

## References

1. Arathorn, D. W. (2002). "Map-Seeking Circuits in Visual Cognition: A Computational Mechanism for Biological and Machine Vision"
2. Arathorn, D. W. (2005). "Computation in the Higher Visual Cortices: Map-Seeking Circuits II"

## License

MIT License
