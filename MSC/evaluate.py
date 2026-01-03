"""
Evaluation Script for Map Seeking Circuits on CIFAR-10.

This script provides comprehensive evaluation including:
- Test set accuracy
- Per-class accuracy
- Confusion matrix
- Visualization of results
- Feature map visualization
"""

import os
import argparse
import json
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

from config import MSCConfig, default_config
from models import create_msc_model
from data.cifar10 import (
    get_cifar10_dataloaders,
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    visualize_batch
)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate MSC on CIFAR-10')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--model-type', type=str, default='standard',
                       choices=['standard', 'hierarchical', 'lightweight'],
                       help='Type of MSC model')
    parser.add_argument('--data-root', type=str, default='./data',
                       help='Root directory for dataset')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for evaluation')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--no-cuda', action='store_true',
                       help='Disable CUDA')
    
    return parser.parse_args()


def load_model(checkpoint_path, config, model_type, device):
    """Load model from checkpoint."""
    model = create_msc_model(config, model_type=model_type)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model = model.to(device)
    model.eval()
    
    return model, checkpoint


def evaluate(model, dataloader, device):
    """
    Evaluate model on dataset.
    
    Returns:
        Dictionary containing predictions, targets, and probabilities
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Evaluating'):
            images = images.to(device)
            
            outputs = model(images)
            logits = outputs['logits']
            probs = F.softmax(logits, dim=1)
            
            _, preds = torch.max(logits, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    return {
        'predictions': np.array(all_preds),
        'targets': np.array(all_targets),
        'probabilities': np.array(all_probs)
    }


def compute_metrics(results):
    """Compute evaluation metrics."""
    predictions = results['predictions']
    targets = results['targets']
    
    # Overall accuracy
    accuracy = (predictions == targets).mean() * 100
    
    # Per-class accuracy
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    for pred, target in zip(predictions, targets):
        class_total[target] += 1
        if pred == target:
            class_correct[target] += 1
            
    per_class_accuracy = {
        CIFAR10_CLASSES[i]: class_correct[i] / class_total[i] * 100
        for i in range(len(CIFAR10_CLASSES))
    }
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    
    # Classification report
    report = classification_report(
        targets, predictions,
        target_names=CIFAR10_CLASSES,
        output_dict=True
    )
    
    return {
        'accuracy': accuracy,
        'per_class_accuracy': per_class_accuracy,
        'confusion_matrix': cm,
        'classification_report': report
    }


def plot_confusion_matrix(cm, class_names, save_path=None):
    """Plot confusion matrix."""
    plt.figure(figsize=(12, 10))
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Normalized)', fontsize=14)
    plt.colorbar()
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)
    
    # Add text annotations
    thresh = cm_normalized.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f'{cm[i, j]}\n({cm_normalized[i, j]:.2f})',
                    ha='center', va='center',
                    color='white' if cm_normalized[i, j] > thresh else 'black',
                    fontsize=8)
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_per_class_accuracy(per_class_accuracy, save_path=None):
    """Plot per-class accuracy bar chart."""
    plt.figure(figsize=(12, 6))
    
    classes = list(per_class_accuracy.keys())
    accuracies = list(per_class_accuracy.values())
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(classes)))
    
    bars = plt.bar(classes, accuracies, color=colors)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Accuracy on CIFAR-10', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.ylim(0, 105)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_predictions(model, dataloader, device, num_samples=16, save_path=None):
    """Visualize model predictions on sample images."""
    model.eval()
    
    images_list = []
    targets_list = []
    preds_list = []
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs['logits'], 1)
            
            images_list.extend(images.cpu())
            targets_list.extend(targets.numpy())
            preds_list.extend(preds.cpu().numpy())
            
            if len(images_list) >= num_samples:
                break
                
    images = torch.stack(images_list[:num_samples])
    targets = [CIFAR10_CLASSES[t] for t in targets_list[:num_samples]]
    predictions = [CIFAR10_CLASSES[p] for p in preds_list[:num_samples]]
    
    visualize_batch(images, targets, predictions, save_path)


def visualize_misclassified(model, dataloader, device, num_samples=16, save_path=None):
    """Visualize misclassified examples."""
    model.eval()
    
    misclassified_images = []
    misclassified_targets = []
    misclassified_preds = []
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs['logits'], 1)
            
            # Find misclassified
            mask = preds.cpu() != targets
            
            for img, target, pred in zip(images[mask].cpu(), 
                                         targets[mask].numpy(),
                                         preds[mask].cpu().numpy()):
                misclassified_images.append(img)
                misclassified_targets.append(target)
                misclassified_preds.append(pred)
                
                if len(misclassified_images) >= num_samples:
                    break
                    
            if len(misclassified_images) >= num_samples:
                break
                
    if len(misclassified_images) > 0:
        images = torch.stack(misclassified_images[:num_samples])
        targets = [CIFAR10_CLASSES[t] for t in misclassified_targets[:num_samples]]
        predictions = [CIFAR10_CLASSES[p] for p in misclassified_preds[:num_samples]]
        
        visualize_batch(images, targets, predictions, save_path)


def visualize_attention_maps(model, dataloader, device, save_dir):
    """Visualize attention/voting maps from MSC."""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    # Get one batch
    images, targets = next(iter(dataloader))
    images = images[:8].to(device)  # First 8 images
    
    with torch.no_grad():
        attention_data = model.get_attention_maps(images)
    
    voting_weights = attention_data['voting_weights'].cpu().numpy()
    importance_weights = attention_data['importance_weights'].cpu().numpy()
    
    # Plot importance weights
    plt.figure(figsize=(12, 4))
    plt.bar(range(len(importance_weights)), importance_weights)
    plt.xlabel('Map Index')
    plt.ylabel('Importance Weight')
    plt.title('Transformation Map Importance Weights')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'importance_weights.png'), dpi=150)
    plt.close()
    
    # Plot voting weights for first few samples
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for i in range(min(8, len(voting_weights))):
        axes[i].bar(range(voting_weights.shape[1]), voting_weights[i])
        axes[i].set_xlabel('Map Index')
        axes[i].set_ylabel('Voting Weight')
        axes[i].set_title(f'Sample {i+1}: {CIFAR10_CLASSES[targets[i]]}')
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'voting_weights.png'), dpi=150)
    plt.close()


def main():
    args = get_args()
    
    # Device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f'Using device: {device}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create config
    config = MSCConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load model
    print(f'Loading model from {args.checkpoint}...')
    model, checkpoint = load_model(args.checkpoint, config, args.model_type, device)
    
    if 'best_acc' in checkpoint:
        print(f'Checkpoint best validation accuracy: {checkpoint["best_acc"]:.2f}%')
    
    # Load data
    print('Loading CIFAR-10 test set...')
    _, _, test_loader = get_cifar10_dataloaders(config, data_root=args.data_root)
    print(f'Test samples: {len(test_loader.dataset)}')
    
    # Evaluate
    print('\nEvaluating model...')
    results = evaluate(model, test_loader, device)
    
    # Compute metrics
    metrics = compute_metrics(results)
    
    # Print results
    print('\n' + '=' * 70)
    print('EVALUATION RESULTS')
    print('=' * 70)
    print(f'\nOverall Accuracy: {metrics["accuracy"]:.2f}%')
    
    print('\nPer-Class Accuracy:')
    for class_name, acc in metrics['per_class_accuracy'].items():
        print(f'  {class_name:12s}: {acc:.2f}%')
        
    print('\nClassification Report:')
    for class_name in CIFAR10_CLASSES:
        report = metrics['classification_report'][class_name]
        print(f'  {class_name:12s}: Precision={report["precision"]:.3f}, '
              f'Recall={report["recall"]:.3f}, F1={report["f1-score"]:.3f}')
        
    # Save metrics to JSON
    metrics_to_save = {
        'accuracy': float(metrics['accuracy']),
        'per_class_accuracy': {k: float(v) for k, v in metrics['per_class_accuracy'].items()},
        'classification_report': {
            k: {kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else v
            for k, v in metrics['classification_report'].items()
        }
    }
    
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f'\nMetrics saved to {os.path.join(args.output_dir, "metrics.json")}')
    
    # Generate visualizations
    if args.visualize:
        print('\nGenerating visualizations...')
        
        # Confusion matrix
        plot_confusion_matrix(
            metrics['confusion_matrix'],
            CIFAR10_CLASSES,
            os.path.join(args.output_dir, 'confusion_matrix.png')
        )
        print('  Saved confusion matrix')
        
        # Per-class accuracy
        plot_per_class_accuracy(
            metrics['per_class_accuracy'],
            os.path.join(args.output_dir, 'per_class_accuracy.png')
        )
        print('  Saved per-class accuracy chart')
        
        # Sample predictions
        visualize_predictions(
            model, test_loader, device,
            num_samples=16,
            save_path=os.path.join(args.output_dir, 'sample_predictions.png')
        )
        print('  Saved sample predictions')
        
        # Misclassified examples
        visualize_misclassified(
            model, test_loader, device,
            num_samples=16,
            save_path=os.path.join(args.output_dir, 'misclassified.png')
        )
        print('  Saved misclassified examples')
        
        # Attention maps (if model supports it)
        if hasattr(model, 'get_attention_maps'):
            try:
                visualize_attention_maps(
                    model, test_loader, device,
                    os.path.join(args.output_dir, 'attention')
                )
                print('  Saved attention maps')
            except Exception as e:
                print(f'  Warning: Could not generate attention maps: {e}')
    
    print('\n' + '=' * 70)
    print(f'Evaluation complete! Results saved to {args.output_dir}')
    print('=' * 70)


if __name__ == '__main__':
    main()
