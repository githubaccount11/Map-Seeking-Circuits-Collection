"""
Main Training and Evaluation Script for MSC on CIFAR-10
Supports multiple MSC variants and configurations.
"""

import numpy as np
import argparse
import time
import json
import os
from typing import Dict, Any

from data_loader import (
    load_cifar10,
    create_subset,
    stratified_split,
    CIFAR10_CLASSES,
    DataAugmenter
)

from msc_core import MapSeekingCircuit, HierarchicalMSC
from msc_enhanced import (
    OptimizedMSC,
    EnsembleMSC,
    AttentionMSC,
    MultiScaleMSC,
    AdaptiveMSC,
    BoostingMSC
)

from msc_improved import (
    ImprovedMSC,
    NearestPrototypeMSC
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Map Seeking Circuits (MSC) for CIFAR-10 Classification'
    )
    
    parser.add_argument('--model', type=str, default='optimized',
                       choices=['basic', 'optimized', 'ensemble', 'attention', 
                               'hierarchical', 'multiscale', 'adaptive', 'boosting',
                               'improved', 'nearest'],
                       help='MSC model variant to use')
    
    parser.add_argument('--prototypes', type=int, default=50,
                       help='Number of prototypes per class')
    
    parser.add_argument('--iterations', type=int, default=5,
                       help='Number of competition iterations')
    
    parser.add_argument('--competition-strength', type=float, default=2.0,
                       help='Competition strength parameter')
    
    parser.add_argument('--train-samples', type=int, default=5000,
                       help='Number of training samples per class (0 for all)')
    
    parser.add_argument('--test-samples', type=int, default=1000,
                       help='Number of test samples per class (0 for all)')
    
    parser.add_argument('--ensemble-members', type=int, default=5,
                       help='Number of ensemble members')
    
    parser.add_argument('--boosting-rounds', type=int, default=5,
                       help='Number of boosting rounds')
    
    parser.add_argument('--selection-method', type=str, default='diverse',
                       choices=['random', 'diverse', 'centroid'],
                       help='Prototype selection method')
    
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Directory for CIFAR-10 data')
    
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Directory for results')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    return parser.parse_args()


def create_model(args, image_shape=(32, 32, 3), num_classes=10):
    """Create MSC model based on arguments"""
    
    if args.model == 'basic':
        model = MapSeekingCircuit(
            image_shape, num_classes,
            num_iterations=args.iterations,
            competition_strength=args.competition_strength
        )
        model.prototype_bank.max_prototypes = args.prototypes
        
    elif args.model == 'optimized':
        model = OptimizedMSC(
            image_shape, num_classes,
            num_iterations=args.iterations,
            competition_strength=args.competition_strength
        )
        model.prototype_bank.max_prototypes = args.prototypes
        
    elif args.model == 'ensemble':
        model = EnsembleMSC(
            image_shape, num_classes,
            num_members=args.ensemble_members
        )
        for member in model.members:
            member.prototype_bank.max_prototypes = args.prototypes
            
    elif args.model == 'attention':
        model = AttentionMSC(
            image_shape, num_classes,
            num_iterations=args.iterations,
            competition_strength=args.competition_strength
        )
        model.prototype_bank.max_prototypes = args.prototypes
        
    elif args.model == 'hierarchical':
        model = HierarchicalMSC(image_shape, num_classes)
        model.coarse_msc.prototype_bank.max_prototypes = args.prototypes
        for fine_msc in model.fine_mscs.values():
            fine_msc.prototype_bank.max_prototypes = args.prototypes
            
    elif args.model == 'multiscale':
        model = MultiScaleMSC(image_shape, num_classes)
        for scale_msc in model.scale_mscs.values():
            scale_msc.prototype_bank.max_prototypes = args.prototypes
            
    elif args.model == 'adaptive':
        model = AdaptiveMSC(
            image_shape, num_classes,
            min_iterations=3,
            max_iterations=args.iterations * 2
        )
        model.prototype_bank.max_prototypes = args.prototypes
        
    elif args.model == 'boosting':
        model = BoostingMSC(
            image_shape, num_classes,
            num_rounds=args.boosting_rounds
        )
    
    elif args.model == 'improved':
        model = ImprovedMSC(
            image_shape, num_classes,
            num_iterations=args.iterations,
            competition_strength=args.competition_strength,
            temperature=0.5
        )
        model.max_prototypes_per_class = args.prototypes
    
    elif args.model == 'nearest':
        model = NearestPrototypeMSC(
            image_shape, num_classes,
            k=5
        )
        model.max_prototypes_per_class = args.prototypes
    
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return model


def train_and_evaluate(args) -> Dict[str, Any]:
    """Main training and evaluation function"""
    
    # Set random seed
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("Map Seeking Circuits (MSC) - CIFAR-10 Classification")
    print("=" * 60)
    print(f"\nModel: {args.model}")
    print(f"Prototypes per class: {args.prototypes}")
    print(f"Competition iterations: {args.iterations}")
    print(f"Competition strength: {args.competition_strength}")
    print(f"Selection method: {args.selection_method}")
    
    # Load data
    print("\n" + "-" * 40)
    print("Loading CIFAR-10 dataset...")
    train_images, train_labels, test_images, test_labels = load_cifar10(args.data_dir)
    
    # Create subset if specified
    if args.train_samples > 0:
        print(f"Creating training subset ({args.train_samples} samples per class)...")
        train_images, train_labels = create_subset(
            train_images, train_labels, 
            samples_per_class=args.train_samples
        )
    
    if args.test_samples > 0:
        print(f"Creating test subset ({args.test_samples} samples per class)...")
        test_images, test_labels = create_subset(
            test_images, test_labels,
            samples_per_class=args.test_samples
        )
    
    print(f"\nTraining set: {len(train_images)} images")
    print(f"Test set: {len(test_images)} images")
    
    # Create validation split
    train_images, train_labels, val_images, val_labels = stratified_split(
        train_images, train_labels, val_ratio=0.1
    )
    print(f"After split - Train: {len(train_images)}, Val: {len(val_images)}")
    
    # Create model
    print("\n" + "-" * 40)
    print("Creating model...")
    model = create_model(args)
    
    # Train
    print("\n" + "-" * 40)
    print("Training...")
    train_start = time.time()
    
    if args.model in ['basic', 'optimized', 'attention', 'adaptive']:
        model.train(train_images, train_labels, selection_method=args.selection_method)
    elif args.model == 'ensemble':
        model.train(train_images, train_labels)
        # Update weights using validation set
        print("\nUpdating ensemble weights...")
        model.update_weights(val_images[:500], val_labels[:500])
    elif args.model in ['hierarchical', 'multiscale', 'boosting', 'improved', 'nearest']:
        model.train(train_images, train_labels)
    
    train_time = time.time() - train_start
    print(f"\nTraining completed in {train_time:.2f} seconds")
    
    # Evaluate on validation set
    print("\n" + "-" * 40)
    print("Evaluating on validation set...")
    val_start = time.time()
    val_results = model.evaluate(val_images, val_labels)
    val_time = time.time() - val_start
    
    print(f"\nValidation Results:")
    print(f"  Accuracy: {val_results['accuracy']*100:.2f}%")
    print(f"  Correct: {val_results['correct']}/{val_results['total']}")
    print(f"  Time: {val_time:.2f}s")
    
    # Evaluate on test set
    print("\n" + "-" * 40)
    print("Evaluating on test set...")
    test_start = time.time()
    test_results = model.evaluate(test_images, test_labels)
    test_time = time.time() - test_start
    
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_results['accuracy']*100:.2f}%")
    print(f"  Correct: {test_results['correct']}/{test_results['total']}")
    print(f"  Time: {test_time:.2f}s")
    
    # Per-class accuracy if available
    if 'per_class_accuracy' in test_results:
        print("\nPer-class accuracy:")
        for i, (name, acc) in enumerate(zip(CIFAR10_CLASSES, test_results['per_class_accuracy'])):
            print(f"  {name}: {acc*100:.2f}%")
    
    # Compile results
    results = {
        'model': args.model,
        'config': {
            'prototypes': args.prototypes,
            'iterations': args.iterations,
            'competition_strength': args.competition_strength,
            'selection_method': args.selection_method,
            'train_samples': len(train_images),
            'val_samples': len(val_images),
            'test_samples': len(test_images)
        },
        'train_time': train_time,
        'validation': {
            'accuracy': val_results['accuracy'],
            'correct': val_results['correct'],
            'total': val_results['total'],
            'time': val_time
        },
        'test': {
            'accuracy': test_results['accuracy'],
            'correct': test_results['correct'],
            'total': test_results['total'],
            'time': test_time
        }
    }
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, f'results_{args.model}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return results


def run_comparison(args):
    """Run comparison of all model variants"""
    
    models = ['basic', 'optimized', 'attention', 'adaptive']
    
    if args.train_samples > 2000:  # Only run ensemble/boosting with enough data
        models.extend(['ensemble', 'boosting'])
    
    all_results = {}
    
    for model_name in models:
        print("\n" + "=" * 60)
        print(f"Running {model_name.upper()} model")
        print("=" * 60)
        
        args.model = model_name
        try:
            results = train_and_evaluate(args)
            all_results[model_name] = results
        except Exception as e:
            print(f"Error running {model_name}: {e}")
            all_results[model_name] = {'error': str(e)}
    
    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Model':<15} {'Val Acc':<12} {'Test Acc':<12} {'Train Time':<12}")
    print("-" * 51)
    
    for model_name, results in all_results.items():
        if 'error' in results:
            print(f"{model_name:<15} {'ERROR':<12} {'-':<12} {'-':<12}")
        else:
            val_acc = f"{results['validation']['accuracy']*100:.2f}%"
            test_acc = f"{results['test']['accuracy']*100:.2f}%"
            train_time = f"{results['train_time']:.1f}s"
            print(f"{model_name:<15} {val_acc:<12} {test_acc:<12} {train_time:<12}")
    
    # Save comparison results
    comparison_path = os.path.join(args.output_dir, 'comparison_results.json')
    with open(comparison_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nComparison results saved to {comparison_path}")
    
    return all_results


def quick_demo():
    """Quick demonstration with small dataset"""
    print("=" * 60)
    print("MSC Quick Demo")
    print("=" * 60)
    
    np.random.seed(42)
    
    # Load small subset
    print("\nLoading CIFAR-10 (small subset)...")
    train_images, train_labels, test_images, test_labels = load_cifar10()
    
    # Use very small subset for demo
    train_images, train_labels = create_subset(train_images, train_labels, samples_per_class=100)
    test_images, test_labels = create_subset(test_images, test_labels, samples_per_class=50)
    
    print(f"Demo dataset: {len(train_images)} train, {len(test_images)} test")
    
    # Test basic MSC
    print("\n--- Testing Basic MSC ---")
    msc = MapSeekingCircuit((32, 32, 3), 10, num_iterations=5)
    msc.prototype_bank.max_prototypes = 20
    msc.train(train_images, train_labels, selection_method='diverse')
    
    # Test on a few samples
    correct = 0
    for i in range(min(100, len(test_images))):
        pred, probs = msc.classify_single(test_images[i])
        if pred == test_labels[i]:
            correct += 1
    print(f"Basic MSC accuracy (100 samples): {correct}%")
    
    # Test optimized MSC
    print("\n--- Testing Optimized MSC ---")
    opt_msc = OptimizedMSC((32, 32, 3), 10, num_iterations=5)
    opt_msc.prototype_bank.max_prototypes = 20
    opt_msc.train(train_images, train_labels, selection_method='diverse')
    
    results = opt_msc.evaluate(test_images[:200], test_labels[:200])
    print(f"Optimized MSC accuracy: {results['accuracy']*100:.2f}%")
    print(f"Speed: {results['images_per_second']:.1f} images/second")
    
    print("\nDemo complete!")


if __name__ == "__main__":
    args = parse_args()
    
    if args.model == 'demo':
        quick_demo()
    elif args.model == 'compare':
        run_comparison(args)
    else:
        train_and_evaluate(args)
