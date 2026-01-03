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
cd "$SLURM_SUBMIT_DIR/MSC/"

echo "=================================================="
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "GPU info:"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=================================================="

# Run MSC CIFAR-10 training
# Using lightweight model for faster training
python3 train.py \
    --epochs 100 \
    --batch-size 128 \
    --lr 0.001 \
    --model-type lightweight \
    --num-workers 4 \
    --log-interval 50

echo "=================================================="
echo "Job finished at: $(date)"
echo "=================================================="
