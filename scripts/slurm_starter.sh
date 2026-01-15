#!/bin/bash
#SBATCH --job-name=parameter_optimization
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=10:10:00

#set -euo pipefail
#set -x

#export PYTHONUNBUFFERED=1

module purge
#module load python
module load GCC

# Use node-local storage
python3 -m venv .venv
source .venv/bin/activate

#pip3 install --upgrade pip setuptools wheel

# Fail immediately if this breaks
pip3 install -r requirements.txt

srun python -u scripts/main.py