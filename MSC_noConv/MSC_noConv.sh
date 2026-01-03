#!/bin/bash
#SBATCH --job-name=msc_cifar10
#SBATCH --account=lordamdal
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=msc_cifar10_%j.out
#SBATCH --error=msc_cifar10_%j.err

# Set environment variables
export WORLD_SIZE=$SLURM_NTASKS
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Force unbuffered Python output for better logging
export PYTHONUNBUFFERED=1

# Activate virtual environment
source venv/bin/activate
cd "$SLURM_SUBMIT_DIR/MSC_noConv/"

echo "=================================================="
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "GPU info:"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=================================================="

# Common parameters
PROTOTYPES=100
ITERATIONS=10
COMP_STRENGTH=3.0
TRAIN_SAMPLES=5000
TEST_SAMPLES=1000
DATA_DIR="./data"
OUTPUT_DIR="./results"
SEED=42

# Create results directory
mkdir -p $OUTPUT_DIR

echo ""
echo "=========================================="
echo "Running IMPROVED MSC Models on CIFAR-10"
echo "(Using HOG + Color Histograms + Spatial features)"
echo "=========================================="
echo ""

# 1. Improved MSC (Best - uses HOG, color, spatial features)
echo "=========================================="
echo "1/3: Running IMPROVED MSC"
echo "(HOG + Color Histogram + Spatial Grid features)"
echo "=========================================="
python3 train.py \
    --model improved \
    --prototypes $PROTOTYPES \
    --iterations $ITERATIONS \
    --competition-strength $COMP_STRENGTH \
    --train-samples $TRAIN_SAMPLES \
    --test-samples $TEST_SAMPLES \
    --data-dir $DATA_DIR \
    --output-dir $OUTPUT_DIR \
    --seed $SEED

# 2. Nearest Prototype (k-NN baseline with good features)
echo ""
echo "=========================================="
echo "2/3: Running NEAREST PROTOTYPE MSC"
echo "(k-NN with HOG + Color Histogram features)"
echo "=========================================="
python3 train.py \
    --model nearest \
    --prototypes $PROTOTYPES \
    --train-samples $TRAIN_SAMPLES \
    --test-samples $TEST_SAMPLES \
    --data-dir $DATA_DIR \
    --output-dir $OUTPUT_DIR \
    --seed $SEED

# 3. Optimized MSC (original for comparison)
echo ""
echo "=========================================="
echo "3/3: Running OPTIMIZED MSC (baseline)"
echo "(Random projection features - for comparison)"
echo "=========================================="
python3 train.py \
    --model optimized \
    --prototypes $PROTOTYPES \
    --iterations 5 \
    --competition-strength 2.0 \
    --train-samples $TRAIN_SAMPLES \
    --test-samples $TEST_SAMPLES \
    --selection-method diverse \
    --data-dir $DATA_DIR \
    --output-dir $OUTPUT_DIR \
    --seed $SEED

echo ""
echo "=================================================="
echo "ALL MODELS COMPLETED"
echo "=================================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""

# Print summary of results
echo "=========================================="
echo "RESULTS SUMMARY"
echo "=========================================="
python3 -c "
import json
import os

models = ['improved', 'nearest', 'optimized']
output_dir = '$OUTPUT_DIR'

print(f\"{'Model':<15} {'Val Acc':<12} {'Test Acc':<12} {'Train Time':<12} {'Eval Speed':<15}\")
print('-' * 66)

for model in models:
    path = f'{output_dir}/results_{model}.json'
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        val_acc = f\"{r['validation']['accuracy']*100:.2f}%\"
        test_acc = f\"{r['test']['accuracy']*100:.2f}%\"
        train_time = f\"{r['train_time']:.1f}s\"
        if 'images_per_second' in r['test']:
            speed = f\"{r['test']['images_per_second']:.1f} img/s\"
        else:
            speed = 'N/A'
        print(f\"{model:<15} {val_acc:<12} {test_acc:<12} {train_time:<12} {speed:<15}\")
        
        # Print per-class accuracy if available
        if 'per_class_accuracy' in r['test']:
            print(f\"  Per-class: {[f'{a*100:.1f}%' for a in r['test']['per_class_accuracy']]}\")
    else:
        print(f\"{model:<15} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<15}\")
    print()
"

echo ""
echo "=================================================="
echo "Job finished at: $(date)"
echo "=================================================="
