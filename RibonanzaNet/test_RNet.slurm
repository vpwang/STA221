#!/bin/bash -l
#SBATCH --account=publicgrp
#SBATCH --partition=high
#SBATCH --job-name=rnet_test
#SBATCH --output=rnet_test_%A.out
#SBATCH --error=rnet_test_%A.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=krswang@ucdavis.edu

module load conda
conda activate torch
python inference.py --config configs/pairwise_test.yaml