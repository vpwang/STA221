# STA221 Final Project

This repository contains the final project for **STA221**.  
The project explores RNA structure and reactivity prediction using deep learning models, including **RibonanzaNet** and a **1D U-Net**–based architecture.

---

## Data Download

The training dataset (`train_data.csv`) is provided by the official Kaggle competition:

**Stanford Ribonanza RNA Folding**  
https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/data

Please download the data manually and place it in the appropriate directory before running the code.

---

## RibonanzaNet

For the implementation of RibonanzaNet, **Linux is recommended**.

### Environment Setup

Create the conda environment using the provided configuration file:

```bash
conda env create -f env.yml
```

Activate the environment:

```bash
conda activate torch
```

---

### Training

To train RibonanzaNet, run:

```bash
python run.py --config configs/pairwise.yaml
```

---

### Inference

To perform inference using a trained RibonanzaNet model, run:

```bash
python inference.py --config configs/pairwise_test.yaml
```

---

## U-Net

For the U-Net implementation, **Google Colab is recommended**.  
Using Colab’s default environment ensures compatibility and simplifies dependency management.

---

## Acknowledgements

This project builds upon open-source contributions from the RNA structure prediction community.  
Special thanks to the developers of **RibonanzaNet** and **PyTorch-UNet** for making their code publicly available.

---

## Third-Party Licenses and Dependencies

This project incorporates code from the following third-party repositories.  
In compliance with their respective licenses, the original license notices are retained in all substantial portions of the software.

| Library Name | Source | License |
|-------------|--------|---------|
| **RibonanzaNet** | https://github.com/Shujun-He/RibonanzaNet | MIT |
| **PyTorch-UNet** | https://github.com/milesial/Pytorch-UNet | GPL-3.0 |