"""
Training Script for Map Seeking Circuits on CIFAR-10.

This script handles the complete training pipeline including:
- Data loading
- Model initialization
- Training loop with validation
- Checkpointing and logging
"""

import os
import sys
import argparse
import time
import random
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from config import MSCConfig, default_config
from models import MSCClassifier, create_msc_model
from data.cifar10 import get_cifar10_dataloaders, CIFAR10_CLASSES


def print_flush(*args, **kwargs):
    """Print with immediate flush for SLURM compatibility."""
    print(*args, **kwargs)
    sys.stdout.flush()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train MSC on CIFAR-10')
    
    # Training settings
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'step', 'plateau'],
                       help='Learning rate scheduler')
    
    # Model settings
    parser.add_argument('--model-type', type=str, default='standard',
                       choices=['standard', 'hierarchical', 'lightweight'],
                       help='Type of MSC model')
    
    # Data settings
    parser.add_argument('--data-root', type=str, default='./data',
                       help='Root directory for dataset')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Checkpoint settings
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help='Directory for saving checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Logging settings
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory for tensorboard logs')
    parser.add_argument('--log-interval', type=int, default=100,
                       help='Logging interval (batches)')
    
    # Other settings
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--no-cuda', action='store_true',
                       help='Disable CUDA')
    
    return parser.parse_args()


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Compute top-k accuracy."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
            
        return res


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, 
                writer, log_interval):
    """Train for one epoch."""
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    num_batches = len(train_loader)
    
    for batch_idx, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        logits = outputs['logits']
        
        # Compute loss
        loss = criterion(logits, targets)
        
        # Add auxiliary loss if available
        if 'aux_logits' in outputs:
            aux_loss = criterion(outputs['aux_logits'], targets)
            loss = loss + 0.4 * aux_loss
            
        if 'msc_logits' in outputs:
            msc_loss = criterion(outputs['msc_logits'], targets)
            loss = loss + 0.3 * msc_loss
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        optimizer.step()
        
        # Compute accuracy
        acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
        
        # Update meters
        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))
        top5.update(acc5.item(), images.size(0))
        
        # Log progress (SLURM-friendly - print periodically instead of progress bar)
        if batch_idx % log_interval == 0:
            print_flush(f'  Batch {batch_idx}/{num_batches}: Loss={losses.avg:.4f}, Acc@1={top1.avg:.2f}%')
        
        # Log to tensorboard
        global_step = epoch * len(train_loader) + batch_idx
        if batch_idx % log_interval == 0:
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            writer.add_scalar('Train/Acc@1', acc1.item(), global_step)
            writer.add_scalar('Train/Acc@5', acc5.item(), global_step)
            
    return losses.avg, top1.avg, top5.avg


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    num_batches = len(val_loader)
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(val_loader):
            images, targets = images.to(device), targets.to(device)
            
            outputs = model(images)
            logits = outputs['logits']
            
            loss = criterion(logits, targets)
            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))
            
    return losses.avg, top1.avg, top5.avg


def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth'):
    """Save checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(state, best_path)
        print(f'  Saved best model to {best_path}')


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Load checkpoint."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
    return checkpoint.get('epoch', 0), checkpoint.get('best_acc', 0)


def main():
    args = get_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print_flush(f'Using device: {device}')
    
    # Create config
    config = MSCConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler=args.scheduler,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        log_interval=args.log_interval,
        seed=args.seed,
        device=str(device)
    )
    
    # Create data loaders
    print_flush('Loading CIFAR-10 dataset...')
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(
        config, data_root=args.data_root
    )
    print_flush(f'Train samples: {len(train_loader.dataset)}')
    print_flush(f'Validation samples: {len(val_loader.dataset)}')
    print_flush(f'Test samples: {len(test_loader.dataset)}')
    
    # Create model
    print_flush(f'Creating {args.model_type} MSC model...')
    model = create_msc_model(config, model_type=args.model_type)
    model = model.to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print_flush(f'Total parameters: {num_params:,}')
    print_flush(f'Trainable parameters: {num_trainable:,}')
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    if args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    elif args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, 
                                       patience=10, verbose=True)
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0
    
    if args.resume:
        print_flush(f'Resuming from checkpoint: {args.resume}')
        start_epoch, best_acc = load_checkpoint(
            args.resume, model, optimizer, scheduler
        )
        print_flush(f'  Resumed at epoch {start_epoch} with best acc {best_acc:.2f}%')
    
    # Tensorboard writer
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.log_dir, f'{args.model_type}_{timestamp}')
    writer = SummaryWriter(log_path)
    print_flush(f'Tensorboard logs: {log_path}')
    
    # Training loop
    print_flush('\nStarting training...')
    print_flush('=' * 70)
    sys.stdout.flush()
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = time.time()
        
        # Train
        train_loss, train_acc1, train_acc5 = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            writer, args.log_interval
        )
        
        # Validate
        val_loss, val_acc1, val_acc5 = validate(
            model, val_loader, criterion, device
        )
        
        epoch_time = time.time() - epoch_start_time
        
        # Update scheduler
        if args.scheduler == 'plateau':
            scheduler.step(val_acc1)
        else:
            scheduler.step()
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log to tensorboard
        writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
        writer.add_scalar('Epoch/Train_Acc@1', train_acc1, epoch)
        writer.add_scalar('Epoch/Val_Loss', val_loss, epoch)
        writer.add_scalar('Epoch/Val_Acc@1', val_acc1, epoch)
        writer.add_scalar('Epoch/Val_Acc@5', val_acc5, epoch)
        writer.add_scalar('Epoch/LR', current_lr, epoch)
        
        # Print epoch summary
        print_flush(f'\nEpoch {epoch+1}/{args.epochs} (Time: {epoch_time:.1f}s):')
        print_flush(f'  Train Loss: {train_loss:.4f}, Acc@1: {train_acc1:.2f}%, Acc@5: {train_acc5:.2f}%')
        print_flush(f'  Val Loss: {val_loss:.4f}, Acc@1: {val_acc1:.2f}%, Acc@5: {val_acc5:.2f}%')
        print_flush(f'  Learning Rate: {current_lr:.6f}')
        
        # Check if best model
        is_best = val_acc1 > best_acc
        if is_best:
            best_acc = val_acc1
            print_flush(f'  New best accuracy: {best_acc:.2f}%')
        
        # Save checkpoint
        save_checkpoint({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': best_acc,
            'config': config,
        }, is_best, args.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        
        print_flush('-' * 70)
    
    # Final evaluation on test set
    print_flush('\nFinal evaluation on test set...')
    test_loss, test_acc1, test_acc5 = validate(
        model, test_loader, criterion, device
    )
    print_flush(f'Test Loss: {test_loss:.4f}')
    print_flush(f'Test Acc@1: {test_acc1:.2f}%')
    print_flush(f'Test Acc@5: {test_acc5:.2f}%')
    
    # Log final test results
    writer.add_scalar('Test/Loss', test_loss, args.epochs)
    writer.add_scalar('Test/Acc@1', test_acc1, args.epochs)
    writer.add_scalar('Test/Acc@5', test_acc5, args.epochs)
    
    writer.close()
    
    print_flush('\n' + '=' * 70)
    print_flush('Training completed!')
    print_flush(f'Best validation accuracy: {best_acc:.2f}%')
    print_flush(f'Test accuracy: {test_acc1:.2f}%')
    print_flush(f'Checkpoints saved to: {args.checkpoint_dir}')
    print_flush(f'Logs saved to: {log_path}')


if __name__ == '__main__':
    main()
