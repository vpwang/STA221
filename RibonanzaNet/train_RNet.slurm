#!/bin/bash -l
#SBATCH --account=publicgrp
#SBATCH --partition=high
#SBATCH --job-name=rnet_train
#SBATCH --output=rnet_train_%A.out
#SBATCH --error=rnet_train_%A.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=32:00:00
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=krswang@ucdavis.edu

module load conda
conda activate torch
python run.py --config configs/pairwise.yaml