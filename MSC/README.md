# Map Seeking Circuits (MSC) for CIFAR-10

A PyTorch implementation of Map Seeking Circuits for image classification on the CIFAR-10 dataset.

## Overview

Map Seeking Circuits (MSC) is a computational model inspired by visual cortex processing. It uses transformation maps to recognize patterns by seeking correspondences between input images and stored templates through various transformations (translation, rotation, scaling, etc.).

## Architecture

The implementation consists of:

1. **Transformation Maps**: Learnable transformations including:
   - Translation maps
   - Rotation maps  
   - Scale maps
   - Affine transformation maps

2. **Map Voting Mechanism**: Aggregates evidence from multiple transformation hypotheses

3. **Feature Extraction**: Convolutional layers for extracting visual features

4. **Classification Head**: Final classification based on map activations

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --epochs 100 --batch-size 128 --lr 0.001
```

### Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth
```

### Demo

```bash
python demo.py --image path/to/image.png
```

## Project Structure

```
MSC/
├── README.md
├── requirements.txt
├── config.py           # Configuration and hyperparameters
├── models/
│   ├── __init__.py
│   ├── msc.py          # Main MSC model
│   ├── transforms.py   # Transformation map modules
│   └── voting.py       # Map voting mechanism
├── data/
│   ├── __init__.py
│   └── cifar10.py      # CIFAR-10 data loading
├── train.py            # Training script
├── evaluate.py         # Evaluation script
└── demo.py             # Demo script
```

## References

- Original MSC paper and concepts from visual cortex modeling
- CIFAR-10 dataset: https://www.cs.toronto.edu/~kriz/cifar.html

## License

MIT License
