"""
CIFAR-10 Dataset Loading and Preprocessing.

This module provides utilities for loading and preprocessing the CIFAR-10 dataset
for training Map Seeking Circuits models.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Tuple, Optional, Dict, List
import numpy as np
from PIL import Image


# CIFAR-10 statistics
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


class Cutout:
    """
    Cutout data augmentation.
    
    Randomly masks out square regions of input images.
    """
    
    def __init__(self, n_holes: int = 1, length: int = 16):
        """
        Args:
            n_holes: Number of patches to cut out
            length: Length (in pixels) of each square patch
        """
        self.n_holes = n_holes
        self.length = length
        
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply cutout to image tensor.
        
        Args:
            img: Tensor image of size (C, H, W)
            
        Returns:
            Tensor image with cutout applied
        """
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        
        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            
            mask[y1:y2, x1:x2] = 0.
            
        mask = torch.from_numpy(mask).expand_as(img)
        img = img * mask
        
        return img


class AutoAugmentCIFAR10:
    """
    AutoAugment policy for CIFAR-10.
    """
    
    def __init__(self):
        self.autoaugment = transforms.AutoAugment(
            policy=transforms.AutoAugmentPolicy.CIFAR10
        )
        
    def __call__(self, img):
        return self.autoaugment(img)


def get_cifar10_transforms(config, train: bool = True) -> transforms.Compose:
    """
    Get data transforms for CIFAR-10.
    
    Args:
        config: MSCConfig object
        train: Whether to get training transforms (with augmentation)
        
    Returns:
        Composed transforms
    """
    if train and config.use_augmentation:
        transform_list = [
            transforms.RandomCrop(32, padding=config.random_crop_padding),
            transforms.RandomHorizontalFlip(p=config.horizontal_flip_prob),
        ]
        
        # Optional: AutoAugment
        # transform_list.append(AutoAugmentCIFAR10())
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
        
        # Optional: Cutout
        # transform_list.append(Cutout(n_holes=1, length=16))
        
    else:
        transform_list = [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
        
    return transforms.Compose(transform_list)


class CIFAR10Dataset(Dataset):
    """
    Custom CIFAR-10 dataset wrapper with additional functionality.
    """
    
    def __init__(self, root: str = './data', train: bool = True,
                 transform: Optional[transforms.Compose] = None,
                 target_transform: Optional[callable] = None,
                 download: bool = True):
        """
        Args:
            root: Root directory for dataset
            train: If True, creates dataset from training set
            transform: Optional transform to apply to images
            target_transform: Optional transform to apply to labels
            download: If True, downloads the dataset if not present
        """
        self.dataset = torchvision.datasets.CIFAR10(
            root=root,
            train=train,
            transform=transform,
            target_transform=target_transform,
            download=download
        )
        
        self.classes = CIFAR10_CLASSES
        self.num_classes = len(self.classes)
        
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]
    
    def get_class_name(self, label: int) -> str:
        """Get class name from label index."""
        return self.classes[label]
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get distribution of classes in dataset."""
        distribution = {cls: 0 for cls in self.classes}
        for _, label in self.dataset:
            distribution[self.classes[label]] += 1
        return distribution


def get_cifar10_dataloaders(config, data_root: str = './data') -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get CIFAR-10 data loaders.
    
    Args:
        config: MSCConfig object
        data_root: Root directory for dataset
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Get transforms
    train_transform = get_cifar10_transforms(config, train=True)
    test_transform = get_cifar10_transforms(config, train=False)
    
    # Load datasets
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=True,
        transform=train_transform,
        download=True
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=False,
        transform=test_transform,
        download=True
    )
    
    # Create validation split from training data
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    # Use random split
    generator = torch.Generator().manual_seed(config.seed)
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size], generator=generator
    )
    
    # Create validation dataset with test transforms (no augmentation)
    val_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=True,
        transform=test_transform,
        download=True
    )
    val_subset_indices = val_subset.indices
    val_subset = torch.utils.data.Subset(val_dataset, val_subset_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    return train_loader, val_loader, test_loader


def get_sample_images(config, num_samples: int = 16) -> Tuple[torch.Tensor, List[str]]:
    """
    Get sample images from CIFAR-10 for visualization.
    
    Args:
        config: MSCConfig object
        num_samples: Number of samples to return
        
    Returns:
        Tuple of (images tensor, list of class names)
    """
    transform = transforms.ToTensor()
    
    dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=False,
        transform=transform,
        download=True
    )
    
    # Get one sample per class
    samples_per_class = num_samples // len(CIFAR10_CLASSES)
    class_counts = {i: 0 for i in range(len(CIFAR10_CLASSES))}
    
    images = []
    labels = []
    
    for img, label in dataset:
        if class_counts[label] < samples_per_class:
            images.append(img)
            labels.append(CIFAR10_CLASSES[label])
            class_counts[label] += 1
            
        if sum(class_counts.values()) >= num_samples:
            break
            
    images = torch.stack(images)
    
    return images, labels


def visualize_batch(images: torch.Tensor, labels: List[str], 
                   predictions: Optional[List[str]] = None,
                   save_path: Optional[str] = None):
    """
    Visualize a batch of images with labels and optional predictions.
    
    Args:
        images: Batch of images (N, C, H, W)
        labels: List of true label names
        predictions: Optional list of predicted label names
        save_path: Optional path to save visualization
    """
    import matplotlib.pyplot as plt
    
    # Denormalize images
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    
    # Convert to numpy
    images = images.permute(0, 2, 3, 1).numpy()
    
    # Plot
    n = len(images)
    cols = min(8, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(2*cols, 2.5*rows))
    axes = axes.flatten() if n > 1 else [axes]
    
    for i, (img, label) in enumerate(zip(images, labels)):
        axes[i].imshow(img)
        axes[i].axis('off')
        
        if predictions is not None:
            pred = predictions[i]
            color = 'green' if pred == label else 'red'
            title = f'True: {label}\nPred: {pred}'
        else:
            color = 'black'
            title = label
            
        axes[i].set_title(title, fontsize=8, color=color)
        
    # Hide empty subplots
    for i in range(n, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


class MixUp:
    """
    MixUp data augmentation.
    
    Combines pairs of examples and their labels.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: MixUp interpolation strength parameter
        """
        self.alpha = alpha
        
    def __call__(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp to a batch.
        
        Args:
            batch: Tuple of (images, labels)
            
        Returns:
            Tuple of (mixed_images, labels_a, labels_b, lambda)
        """
        images, labels = batch
        
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
            
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam


class CutMix:
    """
    CutMix data augmentation.
    
    Cuts and pastes patches between training images.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: CutMix interpolation strength parameter
        """
        self.alpha = alpha
        
    def rand_bbox(self, size: Tuple, lam: float) -> Tuple[int, int, int, int]:
        """Generate random bounding box."""
        W, H = size[2], size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2
        
    def __call__(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply CutMix to a batch.
        
        Args:
            batch: Tuple of (images, labels)
            
        Returns:
            Tuple of (mixed_images, labels_a, labels_b, lambda)
        """
        images, labels = batch
        
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
            
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        bbx1, bby1, bbx2, bby2 = self.rand_bbox(images.size(), lam)
        
        mixed_images = images.clone()
        mixed_images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda based on actual box area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
        
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam


def mixup_criterion(criterion, pred: torch.Tensor, labels_a: torch.Tensor,
                   labels_b: torch.Tensor, lam: float) -> torch.Tensor:
    """
    Compute MixUp/CutMix loss.
    
    Args:
        criterion: Loss function
        pred: Model predictions
        labels_a: Primary labels
        labels_b: Secondary labels
        lam: Interpolation factor
        
    Returns:
        Mixed loss
    """
    return lam * criterion(pred, labels_a) + (1 - lam) * criterion(pred, labels_b)
