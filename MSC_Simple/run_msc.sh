#!/bin/bash
#SBATCH --job-name=msc_cifar10
#SBATCH --account=lordamdal
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=msc_cifar10_%j.out
#SBATCH --error=msc_cifar10_%j.err

# Note: No GPU required for this simple MSC implementation (NumPy-based)
# Uncomment the following line if you want to use GPU node for other tasks
# #SBATCH --gres=gpu:l40s:1

# Set environment variables
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Force unbuffered Python output for better logging
export PYTHONUNBUFFERED=1

# Activate virtual environment
source venv/bin/activate
cd "$SLURM_SUBMIT_DIR"

echo "=================================================="
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "=================================================="

# Check if numpy is installed
python3 -c "import numpy; print(f'NumPy version: {numpy.__version__}')"

echo "=================================================="
echo "Starting Map Seeking Circuits (MSC) on CIFAR-10"
echo "=================================================="

# Run MSC CIFAR-10 classification
python3 msc_cifar10.py

echo "=================================================="
echo "Job finished at: $(date)"
echo "=================================================="
