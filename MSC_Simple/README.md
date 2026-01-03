# Map Seeking Circuits (MSC) for CIFAR-10

A simple, straightforward implementation of Map Seeking Circuits for image classification on the CIFAR-10 dataset, **without using convolutional neural networks**.

## What are Map Seeking Circuits?

Map Seeking Circuits (MSC) is a computational model for pattern recognition originally proposed by David Arathorn. The key ideas are:

1. **Template Matching**: Store reference patterns (called "maps" or templates) from training examples
2. **Correlation-Based Similarity**: Measure how well an input matches each template using correlation
3. **Iterative Refinement**: Use competitive dynamics to iteratively refine which templates best match the input
4. **Evidence Accumulation**: Activities are updated based on accumulated evidence over iterations

### How This Implementation Works

```
Input Image → Preprocess → Compute Correlations → Iterative Refinement → Classification
                              with all templates      (MSC iterations)
```

1. **Template Storage**: During training, we store a subset of examples from each class as templates
2. **Preprocessing**: Images are converted to grayscale and normalized
3. **Correlation Computation**: For each input, compute normalized correlations with all stored templates
4. **MSC Iteration**: 
   - Weight correlations by current activity values
   - Apply softmax competition to create winner-take-all dynamics
   - Repeat for several iterations
5. **Classification**: Aggregate activities by class and select the class with highest total activity

## Requirements

- Python 3.7+
- NumPy

That's it! No deep learning frameworks required.

## Installation

```bash
# Clone or download this repository
cd MSC_Simple

# Make sure you have numpy installed
pip install numpy
```

## Usage

### Basic Usage

```bash
python msc_cifar10.py
```

### Running on a SLURM Cluster

Submit the job to a SLURM cluster:

```bash
sbatch run_msc.sh
```

Monitor the job:
```bash
squeue -u $USER
```

View output:
```bash
tail -f msc_cifar10_<job_id>.out
```

This will:
1. Download CIFAR-10 dataset (first run only, ~170MB)
2. Store 100 templates per class (1000 total)
3. Evaluate on 500 test samples
4. Display accuracy and example predictions

### Using as a Module

```python
from msc_cifar10 import MapSeekingCircuit, CIFAR10Loader

# Load data
loader = CIFAR10Loader()
train_data, train_labels, test_data, test_labels = loader.load_data()

# Create MSC classifier
msc = MapSeekingCircuit(
    num_templates_per_class=100,  # Templates stored per class
    num_iterations=5,              # MSC refinement iterations
    temperature=0.1,               # Softmax temperature
    use_grayscale=True             # Use grayscale images
)

# Train (store templates)
msc.fit(train_data, train_labels)

# Evaluate
accuracy = msc.evaluate(test_data, test_labels, num_samples=1000)
print(f"Accuracy: {accuracy * 100:.2f}%")
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_templates_per_class` | 100 | Number of template images stored per class |
| `num_iterations` | 5 | Number of MSC iterations for refinement |
| `temperature` | 0.1 | Softmax temperature (lower = more selective) |
| `use_grayscale` | True | Convert images to grayscale |

## Expected Performance

This simple implementation achieves approximately **25-35% accuracy** on CIFAR-10 (random chance is 10%). While this is much lower than state-of-the-art methods, it demonstrates the core MSC algorithm without any deep learning.

## Key Differences from Neural Networks

| Feature | MSC (this implementation) | Convolutional Neural Networks |
|---------|---------------------------|-------------------------------|
| Learning | Stores examples directly | Learns features via backpropagation |
| Parameters | No learned parameters | Millions of learned weights |
| Training | Instant (just store templates) | Requires gradient descent |
| Similarity | Correlation-based | Learned feature matching |
| Invariance | Limited | Learns translation invariance |

## Improving Performance

The accuracy can be improved by:

1. **More templates**: Increase `num_templates_per_class` (trades speed for accuracy)
2. **Color information**: Set `use_grayscale=False`
3. **Transformation invariance**: Add shifted/rotated versions of templates
4. **Better features**: Use handcrafted features (HOG, SIFT) instead of raw pixels
5. **Prototype selection**: Use clustering to select representative templates

## File Structure

```
MSC_Simple/
├── msc_cifar10.py    # Main MSC implementation
├── run_msc.sh        # SLURM job submission script
├── README.md         # This file
└── data/             # CIFAR-10 data (created on first run)
    └── cifar-10-batches-py/
```

## References

- Arathorn, D. W. (2002). Map-Seeking Circuits in Visual Cognition: A Computational Mechanism for Biological and Machine Vision. Stanford University Press.
- CIFAR-10 Dataset: https://www.cs.toronto.edu/~kriz/cifar.html

## License

MIT License - Feel free to use and modify as needed.
