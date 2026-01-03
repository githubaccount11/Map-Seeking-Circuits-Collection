"""
Demo Script for Map Seeking Circuits on CIFAR-10.

This script provides interactive demo functionality including:
- Single image prediction
- Batch prediction with visualization
- Real-time webcam demo (if available)
- Interactive exploration of transformation maps
"""

import os
import argparse

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from config import MSCConfig, default_config
from models import create_msc_model
from data.cifar10 import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    get_sample_images
)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MSC Demo')
    
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--model-type', type=str, default='standard',
                       choices=['standard', 'hierarchical', 'lightweight'],
                       help='Type of MSC model')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to input image (if not provided, uses CIFAR-10 samples)')
    parser.add_argument('--output', type=str, default='demo_output',
                       help='Output directory for results')
    parser.add_argument('--no-cuda', action='store_true',
                       help='Disable CUDA')
    parser.add_argument('--interactive', action='store_true',
                       help='Run interactive demo')
    
    return parser.parse_args()


def load_model(checkpoint_path, config, model_type, device):
    """Load trained model."""
    model = create_msc_model(config, model_type=model_type)
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f'Loaded checkpoint from {checkpoint_path}')
    else:
        print(f'Warning: Checkpoint not found at {checkpoint_path}')
        print('Using randomly initialized model (for demo purposes)')
        
    model = model.to(device)
    model.eval()
    
    return model


def get_transform():
    """Get image preprocessing transform."""
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])


def predict_single_image(model, image_path, device):
    """
    Predict class for a single image.
    
    Args:
        model: Trained MSC model
        image_path: Path to image file
        device: Device to use
        
    Returns:
        Dictionary with prediction results
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_tensor, return_features=True)
        logits = outputs['logits']
        probs = F.softmax(logits, dim=1)
        
    # Get top predictions
    top_probs, top_indices = torch.topk(probs, 5)
    
    results = {
        'image_path': image_path,
        'original_size': original_size,
        'predictions': [
            {
                'class': CIFAR10_CLASSES[idx.item()],
                'probability': prob.item()
            }
            for idx, prob in zip(top_indices[0], top_probs[0])
        ],
        'top_class': CIFAR10_CLASSES[top_indices[0][0].item()],
        'top_prob': top_probs[0][0].item()
    }
    
    return results, input_tensor


def visualize_prediction(image_tensor, results, save_path=None):
    """Visualize prediction results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Denormalize image
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    image = image_tensor.cpu().squeeze() * std + mean
    image = torch.clamp(image, 0, 1)
    image = image.permute(1, 2, 0).numpy()
    
    # Show image
    axes[0].imshow(image)
    axes[0].set_title(f'Predicted: {results["top_class"]} ({results["top_prob"]*100:.1f}%)',
                     fontsize=14)
    axes[0].axis('off')
    
    # Show probability bar chart
    classes = [p['class'] for p in results['predictions']]
    probs = [p['probability'] * 100 for p in results['predictions']]
    
    colors = ['green' if i == 0 else 'steelblue' for i in range(len(classes))]
    bars = axes[1].barh(classes[::-1], probs[::-1], color=colors[::-1])
    axes[1].set_xlabel('Probability (%)')
    axes[1].set_title('Top 5 Predictions')
    axes[1].set_xlim(0, 100)
    
    # Add probability labels
    for bar, prob in zip(bars, probs[::-1]):
        axes[1].text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f'{prob:.1f}%', va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_transformation_maps(model, image_tensor, device, save_path=None):
    """Visualize how different transformation maps affect the image."""
    model.eval()
    
    # Get attention maps
    with torch.no_grad():
        attention_data = model.get_attention_maps(image_tensor.to(device))
        
    transformed_features = attention_data['transformed_features']
    importance_weights = attention_data['importance_weights']
    
    # Create visualization
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Original image
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    image = image_tensor.cpu().squeeze() * std + mean
    image = torch.clamp(image, 0, 1)
    image = image.permute(1, 2, 0).numpy()
    
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image', fontsize=12)
    axes[0, 0].axis('off')
    
    # Show feature maps from different transformations
    # Get first few feature channels from different transformation types
    num_to_show = min(11, transformed_features.shape[1])
    
    for i in range(1, 12):
        row = i // 4
        col = i % 4
        
        if i - 1 < num_to_show:
            # Get mean activation across channels
            feat = transformed_features[0, i-1].mean(dim=0).cpu().numpy()
            
            axes[row, col].imshow(feat, cmap='viridis')
            axes[row, col].set_title(f'Map {i}: w={importance_weights[i-1].item():.3f}',
                                    fontsize=10)
        axes[row, col].axis('off')
    
    plt.suptitle('Transformation Map Activations', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def demo_cifar10_samples(model, device, output_dir):
    """Run demo on CIFAR-10 samples."""
    print('\nRunning demo on CIFAR-10 samples...')
    os.makedirs(output_dir, exist_ok=True)
    
    # Get sample images
    config = default_config
    images, labels = get_sample_images(config, num_samples=10)
    
    # Normalize for model input
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    normalized_images = (images - mean) / std
    
    # Predict
    results_list = []
    
    with torch.no_grad():
        outputs = model(normalized_images.to(device))
        logits = outputs['logits']
        probs = F.softmax(logits, dim=1)
        _, preds = torch.max(logits, 1)
        
    # Visualize
    fig, axes = plt.subplots(2, 5, figsize=(15, 7))
    axes = axes.flatten()
    
    for i, (img, true_label, pred, prob) in enumerate(zip(images, labels, 
                                                           preds.cpu().numpy(),
                                                           probs.cpu().numpy())):
        axes[i].imshow(img.permute(1, 2, 0).numpy())
        
        pred_label = CIFAR10_CLASSES[pred]
        confidence = prob[pred] * 100
        
        color = 'green' if pred_label == true_label else 'red'
        title = f'True: {true_label}\nPred: {pred_label}\n{confidence:.1f}%'
        
        axes[i].set_title(title, fontsize=10, color=color)
        axes[i].axis('off')
        
        results_list.append({
            'true_label': true_label,
            'predicted_label': pred_label,
            'confidence': confidence,
            'correct': pred_label == true_label
        })
    
    plt.suptitle('MSC Predictions on CIFAR-10 Samples', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cifar10_samples.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Print results
    print('\nResults:')
    correct = sum(1 for r in results_list if r['correct'])
    print(f'Accuracy: {correct}/{len(results_list)} ({correct/len(results_list)*100:.1f}%)')
    
    for i, r in enumerate(results_list):
        status = '✓' if r['correct'] else '✗'
        print(f"  {i+1}. {status} True: {r['true_label']:10s} | Pred: {r['predicted_label']:10s} | Conf: {r['confidence']:.1f}%")
        
    print(f'\nResults saved to {output_dir}/')
    
    return results_list


def interactive_demo(model, device):
    """Run interactive demo."""
    print('\n' + '=' * 60)
    print('MSC Interactive Demo')
    print('=' * 60)
    print('\nCommands:')
    print('  <path>  - Predict class for image at path')
    print('  sample  - Run demo on CIFAR-10 samples')
    print('  quit    - Exit demo')
    print('')
    
    transform = get_transform()
    
    while True:
        try:
            user_input = input('Enter image path (or command): ').strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print('Goodbye!')
                break
                
            elif user_input.lower() == 'sample':
                demo_cifar10_samples(model, device, 'demo_output')
                
            elif os.path.exists(user_input):
                # Single image prediction
                print(f'\nProcessing {user_input}...')
                results, input_tensor = predict_single_image(model, user_input, device)
                
                print(f'\nTop predictions:')
                for i, pred in enumerate(results['predictions']):
                    print(f"  {i+1}. {pred['class']:12s} {pred['probability']*100:.1f}%")
                    
                visualize_prediction(input_tensor, results)
                
            else:
                print(f'File not found: {user_input}')
                
        except KeyboardInterrupt:
            print('\nGoodbye!')
            break
        except Exception as e:
            print(f'Error: {e}')


def main():
    args = get_args()
    
    # Device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f'Using device: {device}')
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Create config
    config = default_config
    
    # Load model
    print(f'Loading {args.model_type} MSC model...')
    model = load_model(args.checkpoint, config, args.model_type, device)
    
    # Run demo
    if args.interactive:
        interactive_demo(model, device)
        
    elif args.image:
        # Single image prediction
        if not os.path.exists(args.image):
            print(f'Error: Image not found at {args.image}')
            return
            
        print(f'\nProcessing {args.image}...')
        results, input_tensor = predict_single_image(model, args.image, device)
        
        print(f'\nTop predictions:')
        for i, pred in enumerate(results['predictions']):
            print(f"  {i+1}. {pred['class']:12s} {pred['probability']*100:.1f}%")
            
        # Save visualization
        vis_path = os.path.join(args.output, 'prediction.png')
        visualize_prediction(input_tensor, results, vis_path)
        print(f'\nVisualization saved to {vis_path}')
        
        # Visualize transformation maps
        if hasattr(model, 'get_attention_maps'):
            try:
                maps_path = os.path.join(args.output, 'transformation_maps.png')
                visualize_transformation_maps(model, input_tensor, device, maps_path)
                print(f'Transformation maps saved to {maps_path}')
            except Exception as e:
                print(f'Warning: Could not visualize transformation maps: {e}')
                
    else:
        # Demo on CIFAR-10 samples
        demo_cifar10_samples(model, device, args.output)


if __name__ == '__main__':
    main()
