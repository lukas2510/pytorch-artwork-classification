#!/bin/bash
# One training run on one GPU of MareNostrum 5: sbatch train.sbatch --run-id S1 --model standard ...
# experiments.sh submits it and adds the queue, time limit, job name and log; the arguments go to train.py.
#SBATCH --account=nct_397
#SBATCH --qos=acc_training
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
# One GPU is a quarter of a node; 20 cores are its share (4 GPUs per node, BSC documentation).
#SBATCH --cpus-per-task=20

# No "module purge": it broke the activation of the environment on the cluster.
module load miniforge
source activate deepLearning

# The job starts in the directory sbatch was called from (~/project1), where train.py writes results/<run id>/.
# Unbuffered, so that the epoch lines reach the job log while the run is going.
export PYTHONUNBUFFERED=1
python train.py "$@"
